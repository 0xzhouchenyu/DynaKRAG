"""DynaKRAG inference loop (Algorithm 1) and counterfactual training-label builders."""

from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass, field
from typing import Any, Sequence

from dynakrag.controller import AdvantageScorer, ContinuationGate, compute_action_advantage
from dynakrag.features import (
    CONTINUATION_FEATURE_NAMES,
    action_feature_names,
    expected_continuation_cost,
    extract_action_features,
    extract_continuation_features,
)
from dynakrag.llm import LLMClient
from dynakrag.metrics import f1_score, support_recall
from dynakrag.prompts import (
    build_compression_prompt,
    build_final_answer_prompt,
    build_gap_query_prompt,
    build_rewrite_query_prompt,
    build_sufficiency_prompt,
    clean_answer,
    extract_json_object,
    parse_compressed_evidence,
)
from dynakrag.retrieval import Retriever
from dynakrag.state import (
    ACQUISITION_ACTIONS,
    LOOP_ACTIONS,
    TERMINAL_ACTION,
    ActionOutcome,
    EvidenceState,
    detect_bridge_entities,
    filter_budget,
    merge_unseen_docs,
    valid_actions,
)


@dataclass
class RunnerConfig:
    """Configuration for Algorithm 1 inference and ablations."""

    action_set: tuple[str, ...] = LOOP_ACTIONS
    max_steps: int = 4
    step_top_k: int = 3
    final_context_k: int = 12
    dense_pool_top_k: int = 10
    max_retrieval_calls: int | None = None
    action_selection: str = "learned"  # "learned" or "uniform_valid"
    fixed_horizon: bool = False
    compression_enabled: bool = True
    compression_style: str = "answer_focused"
    compression_max_snippets: int = 8
    compression_max_tokens: int = 256
    control_max_tokens: int = 192
    answer_max_tokens: int = 48
    answer_prompt_style: str = "strict_multihop"
    temperature: float = 0.0
    retrieval_call_cost: float = 128.0
    control_llm_cost: float = 128.0
    seed: int = 13


@dataclass
class TrajectoryResult:
    """Complete output of running DynaKRAG on a single question."""

    example_id: str
    question: str
    prediction: str
    actions: list[str]
    steps: list[dict[str, Any]] = field(default_factory=list)
    selected_docs: list[dict[str, Any]] = field(default_factory=list)
    compressed_docs: list[dict[str, Any]] = field(default_factory=list)
    retrieval_calls: int = 0
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    final_prompt_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


def _first_unseen(
    candidates: Sequence[dict[str, Any]],
    seen_ids: set[str],
    limit: int,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    local_seen = set(seen_ids)
    for doc in candidates:
        doc_id = str(doc.get("doc_id") or "")
        if doc_id and doc_id in local_seen:
            continue
        selected.append(dict(doc))
        if doc_id:
            local_seen.add(doc_id)
        if len(selected) >= limit:
            break
    return selected


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value or "").strip().lower() in {"true", "1", "yes"}


class DynaKRAGRunner:
    """Executes Algorithm 1 (DynaKRAG Inference) and counterfactual label construction."""

    def __init__(
        self,
        *,
        retriever: Retriever,
        llm: LLMClient,
        advantage_scorer: AdvantageScorer | None = None,
        continuation_gate: ContinuationGate | None = None,
        config: RunnerConfig | None = None,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.advantage_scorer = advantage_scorer
        self.continuation_gate = continuation_gate
        self.config = config or RunnerConfig()

    def action_cost(self, action: str) -> float:
        if action in {"retrieve_more", "bridge_entity_expand"}:
            return self.config.retrieval_call_cost
        if action == "sufficiency_check":
            return self.config.control_llm_cost
        if action in {"gap_query", "rewrite_query"}:
            return self.config.control_llm_cost + self.config.retrieval_call_cost
        return 0.0

    def execute_action(
        self,
        state: EvidenceState,
        action: str,
        frontier_docs: Sequence[dict[str, Any]],
    ) -> ActionOutcome:
        """Execute a single atomic evidence operation on ``state``."""
        cfg = self.config
        if action == "stop_answer":
            return ActionOutcome(action="stop_answer")

        if action == "retrieve_more":
            slice_docs = frontier_docs[state.frontier_cursor :]
            unseen = _first_unseen(slice_docs, state.seen_doc_ids(), cfg.step_top_k)
            advance = min(len(slice_docs), max(cfg.step_top_k, len(unseen)))
            return ActionOutcome(
                action="retrieve_more",
                docs=unseen,
                query=state.question,
                frontier_advance=advance,
                retrieval_calls=1,
            )

        if action == "sufficiency_check":
            prompt = build_sufficiency_prompt(state.question, state.docs)
            resp = self.llm.complete(
                prompt, max_new_tokens=cfg.control_max_tokens, temperature=cfg.temperature
            )
            parsed = extract_json_object(resp.text)
            sufficient = _as_bool(parsed.get("sufficient"))
            gap = "" if sufficient else str(parsed.get("gap") or "").strip()
            next_query = "" if sufficient else str(parsed.get("next_query") or "").strip()
            return ActionOutcome(
                action="sufficiency_check",
                query=next_query,
                gap=gap,
                sufficient=sufficient,
                llm_calls=1,
                prompt_tokens=resp.prompt_tokens,
                completion_tokens=resp.completion_tokens,
                raw=resp.text,
            )

        if action == "gap_query":
            prompt = build_gap_query_prompt(state.question, state.docs, state.gap)
            resp = self.llm.complete(
                prompt, max_new_tokens=cfg.control_max_tokens, temperature=cfg.temperature
            )
            parsed = extract_json_object(resp.text)
            query = str(parsed.get("next_query") or state.gap or state.question).strip()
            pool = self.retriever.dense_search(query, top_k=cfg.dense_pool_top_k)
            unseen = _first_unseen(pool, state.seen_doc_ids(), cfg.step_top_k)
            return ActionOutcome(
                action="gap_query",
                docs=unseen,
                query=query,
                gap=str(parsed.get("gap") or state.gap),
                retrieval_calls=1,
                llm_calls=1,
                prompt_tokens=resp.prompt_tokens,
                completion_tokens=resp.completion_tokens,
                raw=resp.text,
            )

        if action == "rewrite_query":
            prompt = build_rewrite_query_prompt(state.question, state.docs)
            resp = self.llm.complete(
                prompt, max_new_tokens=cfg.control_max_tokens, temperature=cfg.temperature
            )
            parsed = extract_json_object(resp.text)
            query = str(parsed.get("search_query") or state.question).strip()
            pool = self.retriever.dense_search(query, top_k=cfg.dense_pool_top_k)
            unseen = _first_unseen(pool, state.seen_doc_ids(), cfg.step_top_k)
            return ActionOutcome(
                action="rewrite_query",
                docs=unseen,
                query=query,
                retrieval_calls=1,
                llm_calls=1,
                prompt_tokens=resp.prompt_tokens,
                completion_tokens=resp.completion_tokens,
                raw=resp.text,
            )

        if action == "bridge_entity_expand":
            entities = detect_bridge_entities(state)
            query = f"{state.question} {' '.join(entities[:3])}".strip() if entities else state.question
            pool = self.retriever.dense_search(query, top_k=cfg.dense_pool_top_k)
            unseen = _first_unseen(pool, state.seen_doc_ids(), cfg.step_top_k)
            return ActionOutcome(
                action="bridge_entity_expand",
                docs=unseen,
                query=query,
                retrieval_calls=1,
            )

        raise ValueError(f"Unsupported loop action: {action!r}")

    def apply_outcome(self, state: EvidenceState, outcome: ActionOutcome) -> None:
        """Apply an executed ``ActionOutcome`` in place to update ``state``."""
        state.actions.append(outcome.action)
        state.retrieval_calls += outcome.retrieval_calls
        state.llm_calls += outcome.llm_calls
        state.prompt_tokens += outcome.prompt_tokens
        state.completion_tokens += outcome.completion_tokens
        if outcome.query:
            state.last_query = outcome.query
        if outcome.frontier_advance > 0:
            state.frontier_cursor += outcome.frontier_advance

        if outcome.action == "sufficiency_check":
            state.sufficiency_checked = True
            state.sufficient = bool(outcome.sufficient)
            state.gap = "" if state.sufficient else outcome.gap
        elif outcome.action in ACQUISITION_ACTIONS:
            state.docs = merge_unseen_docs(
                state.docs, outcome.docs, limit=self.config.final_context_k
            )
            # New evidence invalidates prior sufficiency status and clears consumed gap.
            state.sufficiency_checked = False
            state.sufficient = False
            if outcome.action == "gap_query":
                state.gap = ""

    def _select_uniform_valid(self, state: EvidenceState, step: int, pool: Sequence[str]) -> str:
        key = f"{self.config.seed}|{state.example_id}|{step}|{','.join(state.actions)}|{','.join(pool)}"
        digest = hashlib.sha256(key.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:8], byteorder="big") % len(pool)
        return pool[idx]

    def _select_action(
        self,
        state: EvidenceState,
        step: int,
        candidates: Sequence[str],
        frontier_docs: Sequence[dict[str, Any]],
    ) -> tuple[str, dict[str, float]]:
        if len(candidates) == 1:
            return candidates[0], {candidates[0]: 0.0}

        if self.config.action_selection == "uniform_valid" or self.advantage_scorer is None:
            chosen = self._select_uniform_valid(state, step, candidates)
            return chosen, {name: 0.0 for name in candidates}

        scores: dict[str, float] = {}
        for name in candidates:
            if name == "stop_answer":
                scores[name] = 0.0
            else:
                feats = extract_action_features(
                    state,
                    frontier_docs,
                    name,
                    action_set=self.advantage_scorer.action_set,
                    action_cost=self.action_cost(name),
                )
                scores[name] = self.advantage_scorer.score(feats)
        chosen = max(candidates, key=lambda name: (scores[name], -self.action_cost(name)))
        return chosen, scores

    def _apply_continuation_gate(
        self,
        state: EvidenceState,
        step: int,
        candidates: list[str],
    ) -> list[str]:
        nonterminal = [a for a in candidates if a != "stop_answer"]
        if not nonterminal or "stop_answer" not in candidates:
            return candidates

        if self.config.fixed_horizon:
            return nonterminal

        if self.continuation_gate is None:
            return candidates

        feats = extract_continuation_features(
            state,
            step=step,
            retrieval_cost=self.config.retrieval_call_cost,
            control_cost=self.config.control_llm_cost,
        )
        decision = self.continuation_gate.decide(feats)
        return nonterminal if decision.should_continue else ["stop_answer"]

    def compress_evidence(self, state: EvidenceState) -> list[dict[str, Any]]:
        """Optional terminal evidence compression (Algorithm 1, lines 22--24)."""
        if not state.docs:
            return []
        prompt = build_compression_prompt(
            state.question,
            state.docs,
            style=self.config.compression_style,
            max_snippets=self.config.compression_max_snippets,
        )
        resp = self.llm.complete(
            prompt,
            max_new_tokens=self.config.compression_max_tokens,
            temperature=self.config.temperature,
        )
        state.llm_calls += 1
        state.prompt_tokens += resp.prompt_tokens
        state.completion_tokens += resp.completion_tokens
        state.actions.append(TERMINAL_ACTION)
        state.compressed = True
        return parse_compressed_evidence(
            resp.text, state.docs, max_snippets=self.config.compression_max_snippets
        )

    def generate_answer(
        self,
        question: str,
        evidence_docs: Sequence[dict[str, Any]],
    ) -> tuple[str, int, int]:
        """Generate the short final answer from the final evidence context."""
        prompt = build_final_answer_prompt(
            question, evidence_docs, style=self.config.answer_prompt_style
        )
        resp = self.llm.complete(
            prompt,
            max_new_tokens=self.config.answer_max_tokens,
            temperature=self.config.temperature,
        )
        return clean_answer(resp.text), resp.prompt_tokens, resp.completion_tokens

    def run(self, example_id: str, question: str) -> TrajectoryResult:
        """Run Algorithm 1 on a single question using observable state features only."""
        cfg = self.config
        state = EvidenceState(question=question, example_id=example_id)
        frontier_docs = self.retriever.initial_frontier(example_id, question, top_k=100)
        steps: list[dict[str, Any]] = []

        for step in range(cfg.max_steps):
            has_frontier = state.frontier_cursor < len(frontier_docs)
            legal = valid_actions(
                state,
                cfg.action_set,
                has_frontier_remaining=has_frontier,
            )
            legal = filter_budget(
                legal, state, max_retrieval_calls=cfg.max_retrieval_calls
            )
            if not any(a != "stop_answer" for a in legal):
                break

            gated = self._apply_continuation_gate(state, step, legal)
            chosen, scores = self._select_action(state, step, gated, frontier_docs)
            pre_docs = [dict(doc) for doc in state.docs]
            pre_state = {
                "frontier_cursor": state.frontier_cursor,
                "last_query": state.last_query,
                "gap": state.gap,
                "sufficient": state.sufficient,
                "sufficiency_checked": state.sufficiency_checked,
                "actions": list(state.actions),
                "retrieval_calls": state.retrieval_calls,
                "llm_calls": state.llm_calls,
                "prompt_tokens": state.prompt_tokens,
                "completion_tokens": state.completion_tokens,
            }
            if chosen == "stop_answer":
                steps.append(
                    {
                        "id": example_id,
                        "step": step,
                        "action": "stop_answer",
                        "pre_state_docs": pre_docs,
                        "pre_state": pre_state,
                        "valid_actions": legal,
                        "scores": scores,
                    }
                )
                state.actions.append("stop_answer")
                break

            outcome = self.execute_action(state, chosen, frontier_docs)
            self.apply_outcome(state, outcome)
            steps.append(
                {
                    "id": example_id,
                    "step": step,
                    "action": chosen,
                    "pre_state_docs": pre_docs,
                    "pre_state": pre_state,
                    "valid_actions": legal,
                    "scores": scores,
                    "retrieved_doc_ids": [d.get("doc_id") for d in outcome.docs],
                    "query": outcome.query,
                    "gap": outcome.gap,
                    "sufficient": outcome.sufficient,
                }
            )
            if state.sufficient:
                break

        evidence_for_answer = list(state.docs)
        compressed_docs: list[dict[str, Any]] = []
        if cfg.compression_enabled and state.docs:
            compressed_docs = self.compress_evidence(state)
            evidence_for_answer = compressed_docs

        prediction, final_prompt_toks, final_comp_toks = self.generate_answer(
            question, evidence_for_answer
        )
        state.llm_calls += 1
        state.prompt_tokens += final_prompt_toks
        state.completion_tokens += final_comp_toks

        return TrajectoryResult(
            example_id=example_id,
            question=question,
            prediction=prediction,
            actions=list(state.actions),
            steps=steps,
            selected_docs=list(state.docs),
            compressed_docs=compressed_docs,
            retrieval_calls=state.retrieval_calls,
            llm_calls=state.llm_calls,
            prompt_tokens=state.prompt_tokens,
            completion_tokens=state.completion_tokens,
            final_prompt_tokens=final_prompt_toks,
        )

    def build_counterfactual_advantage_labels(
        self,
        *,
        example_id: str,
        question: str,
        supporting_titles: Sequence[str],
        prefix_states: Sequence[tuple[int, EvidenceState]],
        lambda_opportunity: float = 0.0,
        beta_cost: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Construct train-time counterfactual action advantages (Equations 1--3).

        Gold supporting titles are used exclusively here during offline training
        label construction and never enter feature vectors or inference.
        """
        frontier_docs = self.retriever.initial_frontier(example_id, question, top_k=100)
        feat_names = action_feature_names(self.config.action_set)
        rows: list[dict[str, Any]] = []

        for step, state in prefix_states:
            legal = valid_actions(
                state,
                self.config.action_set,
                has_frontier_remaining=state.frontier_cursor < len(frontier_docs),
            )
            legal = filter_budget(
                legal, state, max_retrieval_calls=self.config.max_retrieval_calls
            )
            u_cur = support_recall(state.docs, supporting_titles)

            for action in legal:
                cost = self.action_cost(action)
                if action == "stop_answer":
                    adv = 0.0
                    u_next = u_cur
                else:
                    cloned = copy.deepcopy(state)
                    outcome = self.execute_action(cloned, action, frontier_docs)
                    self.apply_outcome(cloned, outcome)
                    if action == "sufficiency_check":
                        if outcome.sufficient:
                            delayed_gain = 0.0
                        else:
                            follow_up = self.execute_action(cloned, "gap_query", frontier_docs)
                            self.apply_outcome(cloned, follow_up)
                            delayed_gain = support_recall(cloned.docs, supporting_titles) - u_cur
                        u_next = support_recall(cloned.docs, supporting_titles)
                        adv = compute_action_advantage(
                            action="sufficiency_check",
                            current_support=u_cur,
                            next_support=u_next,
                            delayed_gap_gain=delayed_gain,
                            sufficiency_positive=bool(outcome.sufficient),
                            lambda_opportunity=lambda_opportunity,
                            beta_cost=beta_cost,
                            exec_cost=cost,
                        )
                    else:
                        u_next = support_recall(cloned.docs, supporting_titles)
                        adv = compute_action_advantage(
                            action=action,
                            current_support=u_cur,
                            next_support=u_next,
                            lambda_opportunity=lambda_opportunity,
                            beta_cost=beta_cost,
                            exec_cost=cost,
                        )

                feats = extract_action_features(
                    state,
                    frontier_docs,
                    action,
                    action_set=self.config.action_set,
                    action_cost=cost,
                )
                rows.append(
                    {
                        "id": example_id,
                        "step": step,
                        "action": action,
                        "current_support": u_cur,
                        "next_support": u_next,
                        "advantage": adv,
                        "action_set": list(self.config.action_set),
                        "feature_names": feat_names,
                        "features": feats,
                    }
                )
        return rows

    def build_continuation_labels(
        self,
        *,
        example_id: str,
        question: str,
        gold_answer: str,
        final_prediction: str,
        prefix_states: Sequence[tuple[int, EvidenceState, str]],
        ready_f1_threshold: float = 0.8,
        min_continue_f1_gain: float = 0.05,
        bad_stop_f1_threshold: float = 0.5,
    ) -> list[dict[str, Any]]:
        """Construct train-time prefix-to-final continuation labels."""
        final_f1 = f1_score(final_prediction, gold_answer)
        rows: list[dict[str, Any]] = []

        for step, state, action in prefix_states:
            if not state.docs or state.sufficient:
                continue
            prefix_pred, _, _ = self.generate_answer(question, state.docs)
            prefix_f1 = f1_score(prefix_pred, gold_answer)
            gain = max(0.0, final_f1 - prefix_f1)
            should_continue = float(
                prefix_f1 < ready_f1_threshold and gain >= min_continue_f1_gain
            )
            bad_stop = float(prefix_f1 < bad_stop_f1_threshold and final_f1 >= bad_stop_f1_threshold)
            cost_proxy = expected_continuation_cost(
                prior_gap=state.gap,
                has_docs=bool(state.docs),
                retrieval_cost=self.config.retrieval_call_cost,
                control_cost=self.config.control_llm_cost,
            )
            feats = extract_continuation_features(
                state,
                step=step,
                retrieval_cost=self.config.retrieval_call_cost,
                control_cost=self.config.control_llm_cost,
            )
            rows.append(
                {
                    "id": example_id,
                    "step": step,
                    "action": action,
                    "prefix_f1": prefix_f1,
                    "final_f1": final_f1,
                    "answer_gain": gain,
                    "continuation_label": float(should_continue > 0.0 or bad_stop > 0.0),
                    "bad_stop": bad_stop,
                    "continuation_expected_cost": cost_proxy,
                    "feature_names": list(CONTINUATION_FEATURE_NAMES),
                    "features": feats,
                }
            )
        return rows
