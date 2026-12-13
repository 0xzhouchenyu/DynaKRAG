"""CPU-only unit and end-to-end tests for DynaKRAG."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from dynakrag import (
    ACQUISITION_ACTIONS,
    LOOP_ACTIONS,
    ActionOutcome,
    AdvantageScorer,
    ContinuationGate,
    DynaKRAGRunner,
    EvidenceState,
    filter_budget,
    valid_actions,
)
from dynakrag.cli import run_stage
from dynakrag.controller import compute_action_advantage
from dynakrag.engine import RunnerConfig
from dynakrag.features import (
    CONTINUATION_FEATURE_NAMES,
    action_feature_names,
    extract_action_features,
    extract_continuation_features,
)
from dynakrag.llm import LLMResponse, OpenAICompatibleLLM
from dynakrag.metrics import (
    exact_match_score,
    f1_score,
    holm_bonferroni,
    paired_bootstrap_pvalue,
    support_recall,
)
from dynakrag.prompts import parse_compressed_evidence
from dynakrag.retrieval import InMemoryRetriever, reciprocal_rank_fusion


class _DeterministicStubLLM:
    """Test-only LLM stub that reads only the prompt text (never gold labels)."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 192,
        temperature: float = 0.0,
    ) -> LLMResponse:
        self.calls.append(
            {"prompt": prompt, "max_new_tokens": max_new_tokens, "temperature": temperature}
        )
        prompt_tokens = max(1, len(prompt.split()))

        if "atomic sufficiency_check" in prompt:
            if "Bologna" in prompt and "Alice Vance" in prompt:
                text = json.dumps({"sufficient": True, "gap": "", "next_query": ""})
            else:
                text = json.dumps(
                    {
                        "sufficient": False,
                        "gap": "birthplace of Alice Vance",
                        "next_query": "Alice Vance birthplace",
                    }
                )
            return LLMResponse(text=text, prompt_tokens=prompt_tokens, completion_tokens=16)

        if "atomic gap_query" in prompt:
            text = json.dumps(
                {
                    "gap": "birthplace of Alice Vance",
                    "next_query": "Alice Vance born Bologna",
                }
            )
            return LLMResponse(text=text, prompt_tokens=prompt_tokens, completion_tokens=14)

        if "atomic rewrite_query" in prompt:
            text = json.dumps(
                {
                    "search_query": "Alice Vance biography birthplace",
                    "reason": "Follow the director bridge entity.",
                }
            )
            return LLMResponse(text=text, prompt_tokens=prompt_tokens, completion_tokens=14)

        if "terminal evidence compression" in prompt:
            snippets = []
            if "Solaris Echo" in prompt:
                snippets.append(
                    {
                        "title": "Solaris Echo",
                        "snippet": "Solaris Echo is a 2019 film directed by Alice Vance.",
                    }
                )
            if "Bologna" in prompt:
                snippets.append(
                    {
                        "title": "Alice Vance",
                        "snippet": "Alice Vance was born in Bologna, Italy.",
                    }
                )
            text = json.dumps({"evidence": snippets})
            return LLMResponse(text=text, prompt_tokens=prompt_tokens, completion_tokens=28)

        # Final answer call: derive strictly from evidence present in the prompt.
        answer = "Bologna" if "Bologna" in prompt else "Unknown"
        return LLMResponse(text=answer, prompt_tokens=prompt_tokens, completion_tokens=4)


def _sample_corpus() -> list[dict[str, Any]]:
    return [
        {
            "doc_id": "d1",
            "title": "Solaris Echo",
            "text": "Solaris Echo is a 2019 sci-fi film directed by Alice Vance. " * 12,
        },
        {
            "doc_id": "d2",
            "title": "Alice Vance",
            "text": "Alice Vance is a filmmaker born in Bologna, Italy in 1981. " * 12,
        },
        {
            "doc_id": "d3",
            "title": "Venice Film Festival",
            "text": "The Venice Film Festival is held annually in Venice, Italy.",
        },
        {
            "doc_id": "d4",
            "title": "Cinema of Italy",
            "text": "Italian cinema has a long history spanning Rome and Milan.",
        },
    ]


def test_valid_actions_prerequisites_and_sufficiency_lock() -> None:
    q = "Where was the director of Solaris Echo born?"
    empty = EvidenceState(question=q, example_id="q1")
    assert valid_actions(empty, LOOP_ACTIONS, has_frontier_remaining=True) == ["retrieve_more"]
    assert valid_actions(empty, LOOP_ACTIONS, has_frontier_remaining=False) == []

    with_doc = EvidenceState(
        question=q,
        example_id="q1",
        docs=[_sample_corpus()[0]],
    )
    legal = valid_actions(with_doc, LOOP_ACTIONS, has_frontier_remaining=True)
    assert "retrieve_more" in legal
    assert "sufficiency_check" in legal
    assert "bridge_entity_expand" in legal
    assert "rewrite_query" in legal
    assert "stop_answer" in legal
    assert "gap_query" not in legal  # No gap recorded yet.

    # After a negative sufficiency check, gap_query unlocks and duplicate check is blocked.
    with_doc.sufficiency_checked = True
    with_doc.gap = "birthplace of Alice Vance"
    legal_after_check = valid_actions(with_doc, LOOP_ACTIONS, has_frontier_remaining=True)
    assert "gap_query" in legal_after_check
    assert "sufficiency_check" not in legal_after_check

    # Positive sufficiency collapses legal set to stop_answer.
    with_doc.sufficient = True
    assert valid_actions(with_doc, LOOP_ACTIONS, has_frontier_remaining=True) == ["stop_answer"]


def test_filter_budget_blocks_acquisition_at_cap() -> None:
    state = EvidenceState(
        question="Where was the director of Solaris Echo born?",
        docs=[_sample_corpus()[0]],
        retrieval_calls=2,
    )
    legal = valid_actions(state, LOOP_ACTIONS, has_frontier_remaining=True)
    capped = filter_budget(legal, state, max_retrieval_calls=2)
    assert not (set(capped) & set(ACQUISITION_ACTIONS))
    assert "stop_answer" in capped
    assert "sufficiency_check" in capped


def test_inference_strictly_observable_no_gold_leakage() -> None:
    forbidden = {"gold", "gold_answer", "answer", "supporting_titles", "support_recall"}

    # EvidenceState has no gold fields.
    state_fields = {f.name for f in EvidenceState.__dataclass_fields__.values()}
    assert state_fields.isdisjoint(forbidden)

    # Inference entrypoints and LLM client accept no gold arguments.
    for fn in (
        DynaKRAGRunner.run,
        DynaKRAGRunner.execute_action,
        DynaKRAGRunner.generate_answer,
        OpenAICompatibleLLM.complete,
        extract_action_features,
        extract_continuation_features,
    ):
        params = set(inspect.signature(fn).parameters.keys())
        assert params.isdisjoint(forbidden), f"Unexpected gold parameter on {fn}: {params & forbidden}"

    # Observable feature names contain zero gold/support identifiers.
    all_feat_names = list(action_feature_names(LOOP_ACTIONS)) + list(CONTINUATION_FEATURE_NAMES)
    for name in all_feat_names:
        lowered = name.lower()
        assert "gold" not in lowered
        assert "support_recall" not in lowered


def test_counterfactual_advantage_equations_1_to_3() -> None:
    assert compute_action_advantage(action="stop_answer", current_support=0.5, next_support=0.5) == 0.0

    # Ordinary acquisition (Eqs. 1 & 3), lambda=beta=0 -> Delta support recall.
    assert compute_action_advantage(
        action="retrieve_more",
        current_support=0.5,
        next_support=1.0,
        lambda_opportunity=0.0,
        beta_cost=0.0,
        exec_cost=128.0,
    ) == pytest.approx(0.5)

    # Nonzero lambda and beta.
    assert compute_action_advantage(
        action="gap_query",
        current_support=0.5,
        next_support=1.0,
        lambda_opportunity=0.2,
        beta_cost=0.001,
        exec_cost=256.0,
    ) == pytest.approx(1.0 - 1.2 * 0.5 - 0.256)

    # Sufficiency check (Eq. 2): negative judgment uses delayed gap gain; positive uses 0.
    assert compute_action_advantage(
        action="sufficiency_check",
        current_support=0.5,
        next_support=1.0,
        delayed_gap_gain=0.5,
        sufficiency_positive=False,
        lambda_opportunity=0.1,
        beta_cost=0.0,
        exec_cost=128.0,
    ) == pytest.approx(0.45)

    assert compute_action_advantage(
        action="sufficiency_check",
        current_support=1.0,
        next_support=1.0,
        delayed_gap_gain=0.0,
        sufficiency_positive=True,
        lambda_opportunity=0.1,
        beta_cost=0.0,
        exec_cost=128.0,
    ) == pytest.approx(-0.1)


def test_delayed_sufficiency_counterfactual_builder() -> None:
    corpus = _sample_corpus()
    retriever = InMemoryRetriever(
        corpus,
        precomputed_frontiers={"q1": [corpus[0], corpus[2], corpus[3], corpus[1]]},
    )
    llm = _DeterministicStubLLM()
    runner = DynaKRAGRunner(
        retriever=retriever,
        llm=llm,
        config=RunnerConfig(step_top_k=1, dense_pool_top_k=4),
    )

    prefix = EvidenceState(
        question="Where was the director of Solaris Echo born?",
        example_id="q1",
        docs=[corpus[0]],
        frontier_cursor=1,
    )
    rows = runner.build_counterfactual_advantage_labels(
        example_id="q1",
        question=prefix.question,
        supporting_titles=["Solaris Echo", "Alice Vance"],
        prefix_states=[(1, prefix)],
    )
    by_action = {row["action"]: row for row in rows}
    assert "sufficiency_check" in by_action
    # Negative sufficiency_check followed by gap_query retrieves Alice Vance -> +0.5 support gain.
    assert by_action["sufficiency_check"]["current_support"] == pytest.approx(0.5)
    assert by_action["sufficiency_check"]["next_support"] == pytest.approx(1.0)
    assert by_action["sufficiency_check"]["advantage"] == pytest.approx(0.5)
    assert by_action["stop_answer"]["advantage"] == pytest.approx(0.0)
    # Original prefix must remain unmutated.
    assert len(prefix.docs) == 1
    assert not prefix.sufficiency_checked


def test_advantage_scorer_and_continuation_gate_fit_save_load(tmp_path: Path) -> None:
    adv_rows = []
    cont_rows = []
    n_action_feats = len(action_feature_names(LOOP_ACTIONS))
    n_cont_feats = len(CONTINUATION_FEATURE_NAMES)

    for q_idx in range(20):
        qid = f"q_{q_idx}"
        for action_idx, action in enumerate(LOOP_ACTIONS):
            feats = [0.0] * n_action_feats
            feats[3] = float(q_idx % 4)  # state_doc_count
            feats[n_action_feats - len(LOOP_ACTIONS) + action_idx] = 1.0
            adv = 0.6 if action == "gap_query" else (0.0 if action == "stop_answer" else 0.2)
            adv_rows.append(
                {
                    "id": qid,
                    "action": action,
                    "advantage": adv,
                    "action_set": list(LOOP_ACTIONS),
                    "feature_names": action_feature_names(LOOP_ACTIONS),
                    "features": feats,
                }
            )

        need_more = float(q_idx % 2 == 0)
        c_feats = [0.0] * n_cont_feats
        c_feats[10] = 1.0 if need_more else 6.0  # pre_doc_count
        c_feats[24] = need_more  # prior_has_gap
        cont_rows.append(
            {
                "id": qid,
                "action": "gap_query" if need_more else "stop_answer",
                "continuation_label": need_more,
                "answer_gain": 0.7 if need_more else 0.0,
                "bad_stop": need_more,
                "feature_names": list(CONTINUATION_FEATURE_NAMES),
                "features": c_feats,
            }
        )

    scorer = AdvantageScorer.fit(
        adv_rows, n_estimators=20, min_samples_leaf=2, calibration_fraction=0.2, seed=13
    )
    assert scorer.summary["n_fit_rows"] == 16 * len(LOOP_ACTIONS)
    assert scorer.summary["n_cal_rows"] == 4 * len(LOOP_ACTIONS)

    adv_path = tmp_path / "adv.pkl"
    scorer.save(adv_path)
    loaded_scorer = AdvantageScorer.load(adv_path)
    assert loaded_scorer.regressor.n_jobs == 1
    assert loaded_scorer.score(adv_rows[0]["features"]) == pytest.approx(
        scorer.score(adv_rows[0]["features"])
    )

    gate = ContinuationGate.fit(
        cont_rows, n_estimators=20, min_samples_leaf=2, calibration_fraction=0.2, seed=13
    )
    assert set(gate.thresholds.keys()) >= {"tau_p", "tau_b", "tau_C"}
    gate_path = tmp_path / "gate.pkl"
    gate.save(gate_path)
    loaded_gate = ContinuationGate.load(gate_path)
    dec_need = loaded_gate.decide(cont_rows[0]["features"])
    dec_ready = loaded_gate.decide(cont_rows[1]["features"])
    assert dec_need.p_continue > dec_ready.p_continue


def test_algorithm1_raw_full_and_ablations() -> None:
    corpus = _sample_corpus()
    question = "Where was the director of Solaris Echo born?"
    retriever = InMemoryRetriever(
        corpus,
        precomputed_frontiers={"q1": [corpus[0], corpus[2], corpus[1], corpus[3]]},
    )

    # Full run with terminal compression (answer_focused)
    full_runner = DynaKRAGRunner(
        retriever=retriever,
        llm=_DeterministicStubLLM(),
        config=RunnerConfig(
            max_steps=4,
            step_top_k=1,
            fixed_horizon=True,
            compression_enabled=True,
            compression_style="answer_focused",
            seed=13,
        ),
    )
    full_traj = full_runner.run("q1", question)
    assert "compress_answer_evidence" in full_traj.actions
    assert full_traj.compressed_docs
    assert exact_match_score(full_traj.prediction, "Bologna") == 1.0
    assert full_traj.final_prompt_tokens < full_traj.total_tokens

    # Raw run (no terminal compression)
    raw_runner = DynaKRAGRunner(
        retriever=retriever,
        llm=_DeterministicStubLLM(),
        config=RunnerConfig(
            max_steps=4,
            step_top_k=1,
            fixed_horizon=True,
            compression_enabled=False,
            seed=13,
        ),
    )
    raw_traj = raw_runner.run("q1", question)
    assert "compress_answer_evidence" not in raw_traj.actions
    assert not raw_traj.compressed_docs
    assert full_traj.final_prompt_tokens < raw_traj.final_prompt_tokens

    # Fact-table compression style (MuSiQue)
    musique_runner = DynaKRAGRunner(
        retriever=retriever,
        llm=_DeterministicStubLLM(),
        config=RunnerConfig(
            max_steps=4,
            step_top_k=1,
            fixed_horizon=True,
            compression_enabled=True,
            compression_style="answer_focused_fact_table",
            compression_max_snippets=12,
            compression_max_tokens=384,
            seed=13,
        ),
    )
    musique_traj = musique_runner.run("q1", question)
    assert exact_match_score(musique_traj.prediction, "Bologna") == 1.0

    # Uniform-valid determinism with fixed seed
    u1 = DynaKRAGRunner(
        retriever=retriever,
        llm=_DeterministicStubLLM(),
        config=RunnerConfig(action_selection="uniform_valid", seed=13),
    ).run("q1", question)
    u2 = DynaKRAGRunner(
        retriever=retriever,
        llm=_DeterministicStubLLM(),
        config=RunnerConfig(action_selection="uniform_valid", seed=13),
    ).run("q1", question)
    assert u1.actions == u2.actions


def test_metrics_rrf_and_compression_fallback() -> None:
    assert exact_match_score("The Bologna!", "bologna") == 1.0
    assert f1_score("Bologna Italy", "Bologna") == pytest.approx(2.0 / 3.0)
    assert support_recall(_sample_corpus()[:1], ["Solaris Echo", "Alice Vance"]) == pytest.approx(0.5)

    p_sig = paired_bootstrap_pvalue([1.0] * 50, [0.0] * 50, n_resamples=2000, seed=13)
    p_same = paired_bootstrap_pvalue([0.5] * 20, [0.5] * 20, n_resamples=2000, seed=13)
    assert p_sig < 0.01
    assert p_same == 1.0
    assert holm_bonferroni([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])

    fused = reciprocal_rank_fusion(
        [
            [{"doc_id": "d1", "title": "A"}, {"doc_id": "d2", "title": "B"}],
            [{"doc_id": "d2", "title": "B"}, {"doc_id": "d3", "title": "C"}],
        ],
        rrf_k=60,
        top_k=3,
    )
    assert fused[0]["doc_id"] == "d2"

    # Malformed compressor JSON falls back cleanly to original docs.
    fallback = parse_compressed_evidence("not valid json", _sample_corpus()[:2])
    assert [d["doc_id"] for d in fallback] == ["d1", "d2"]


def test_cli_four_stage_pipeline_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    corpus_path = tmp_path / "corpus.jsonl"
    train_path = tmp_path / "train.jsonl"
    eval_path = tmp_path / "eval.jsonl"
    out_dir = tmp_path / "out"

    with corpus_path.open("w", encoding="utf-8") as handle:
        for doc in _sample_corpus():
            handle.write(json.dumps(doc) + "\n")

    train_rows = [
        {
            "id": f"train_{i}",
            "question": "Where was the director of Solaris Echo born?",
            "answer": "Bologna",
            "supporting_titles": ["Solaris Echo", "Alice Vance"],
        }
        for i in range(6)
    ]
    with train_path.open("w", encoding="utf-8") as handle:
        for row in train_rows:
            handle.write(json.dumps(row) + "\n")

    with eval_path.open("w", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "id": "eval_0",
                    "question": "Where was the director of Solaris Echo born?",
                    "answer": "Bologna",
                    "supporting_titles": ["Solaris Echo", "Alice Vance"],
                }
            )
            + "\n"
        )

    cfg = {
        "seed": 13,
        "output_dir": str(out_dir),
        "data": {"train_jsonl": str(train_path), "eval_jsonl": str(eval_path)},
        "retrieval": {"corpus_jsonl": str(corpus_path)},
        "generation": {"temperature": 0.0},
        "controller": {
            "max_steps": 3,
            "step_top_k": 1,
            "final_context_k": 4,
            "compression": {"enabled": True, "prompt_style": "answer_focused", "max_snippets": 4},
        },
        "training": {
            "n_estimators": 10,
            "min_samples_leaf": 1,
            "calibration_fraction": 0.2,
            "advantage_labels_jsonl": str(out_dir / "adv_labels.jsonl"),
            "continuation_labels_jsonl": str(out_dir / "cont_labels.jsonl"),
        },
        "models": {
            "advantage_path": str(out_dir / "adv.pkl"),
            "continuation_path": str(out_dir / "cont.pkl"),
        },
    }
    monkeypatch.setattr("dynakrag.cli._build_llm", lambda _cfg: _DeterministicStubLLM())

    for stage in ("build_labels", "train_advantage", "train_continuation", "infer"):
        run_stage(cfg, stage)

    assert (out_dir / "adv.pkl").exists()
    assert (out_dir / "cont.pkl").exists()
    preds = [
        json.loads(line)
        for line in (out_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(preds) == 1
    assert preds[0]["em"] == 1.0
    assert preds[0]["f1"] == 1.0


@pytest.mark.parametrize("cfg_name", ["hotpotqa.yaml", "2wiki.yaml", "musique.yaml"])
def test_release_yaml_configs_load_cleanly(cfg_name: str) -> None:
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / cfg_name
    loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert loaded["seed"] == 13
    assert loaded["controller"]["max_steps"] == 4
    assert loaded["controller"]["step_top_k"] == 3
    assert loaded["controller"]["final_context_k"] == 12
    assert loaded["training"]["n_estimators"] == 300
    assert loaded["training"]["min_samples_leaf"] == 8
    assert loaded["training"]["lambda_opportunity"] == 0.0
    assert loaded["training"]["beta_cost"] == 0.0
    if cfg_name == "musique.yaml":
        assert loaded["controller"]["compression"]["prompt_style"] == "answer_focused_fact_table"
        assert loaded["controller"]["compression"]["max_snippets"] == 12
    else:
        assert loaded["controller"]["compression"]["prompt_style"] == "answer_focused"
        assert loaded["controller"]["compression"]["max_snippets"] == 8
