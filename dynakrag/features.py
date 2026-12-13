"""Observable inference-time feature extraction for advantage and continuation models.

Every feature computed here depends exclusively on observable evidence-state
quantities (question surface statistics, retrieved document scores/titles,
frontier scores, diagnostic status, and action history). No gold answers or
supporting-fact annotations are ever accessed.
"""

from __future__ import annotations

import re
from typing import Any, Sequence

from dynakrag.state import (
    EvidenceState,
    LOOP_ACTIONS,
    detect_bridge_entities,
    normalize_title,
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "by", "for", "from", "in",
        "is", "of", "on", "or", "the", "to", "was", "were", "what",
        "when", "where", "which", "who", "whom", "with",
    }
)

ACTION_BASE_FEATURE_NAMES: tuple[str, ...] = (
    "question_word_len",
    "question_content_len",
    "question_digits",
    "state_doc_count",
    "frontier_cursor",
    "state_unique_titles",
    "state_max_score",
    "state_mean_score",
    "frontier_max_score_next5",
    "frontier_mean_score_next5",
    "question_doc_token_coverage",
    "question_title_token_coverage",
    "action_cost",
    "bridge_entity_count",
)

CONTINUATION_FEATURE_NAMES: tuple[str, ...] = (
    "question_word_len",
    "question_content_len",
    "question_digits",
    "question_type_who",
    "question_type_what",
    "question_type_when",
    "question_type_where",
    "question_type_which",
    "question_type_compare",
    "question_type_how",
    "pre_doc_count",
    "pre_unique_titles",
    "pre_total_chars",
    "pre_chars_per_doc",
    "question_title_overlap",
    "trace_step",
    "prior_action_count",
    "prior_retrieve_more_count",
    "prior_sufficiency_check_count",
    "prior_gap_query_count",
    "prior_rewrite_query_count",
    "prior_bridge_entity_expand_count",
    "prior_stop_answer_count",
    "prior_sufficient",
    "prior_has_gap",
    "prior_gap_word_len",
    "state_continuation_expected_cost",
)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _content_tokens(text: str) -> list[str]:
    return [tok for tok in _TOKEN_RE.findall(str(text or "").lower()) if tok not in _STOPWORDS]


def _set_overlap(left: set[str], right: set[str]) -> float:
    if not left:
        return 0.0
    return len(left & right) / len(left)


def _question_type_flags(question: str) -> dict[str, bool]:
    text = str(question or "").strip().lower()
    tokens = set(_content_tokens(text))
    return {
        "who": text.startswith("who") or "who" in tokens,
        "what": text.startswith("what") or "what" in tokens,
        "when": text.startswith("when") or "when" in tokens,
        "where": text.startswith("where") or "where" in tokens,
        "which": text.startswith("which") or "which" in tokens,
        "is_compare": text.startswith("is ") or text.startswith("are ") or " or " in text,
        "how": text.startswith("how") or "how" in tokens,
    }


def action_feature_names(action_set: Sequence[str] = LOOP_ACTIONS) -> list[str]:
    """Return the ordered feature names for the action-advantage regressor."""
    return list(ACTION_BASE_FEATURE_NAMES) + [f"action::{name}" for name in action_set]


def extract_action_features(
    state: EvidenceState,
    frontier_docs: Sequence[dict[str, Any]],
    action: str,
    *,
    action_set: Sequence[str] = LOOP_ACTIONS,
    action_cost: float = 0.0,
) -> list[float]:
    """Extract observable state-action features for advantage scoring."""
    question = str(state.question)
    q_tokens = _content_tokens(question)
    q_token_set = set(q_tokens)

    state_scores = [_safe_float(doc.get("score")) for doc in state.docs]
    next5 = frontier_docs[state.frontier_cursor : state.frontier_cursor + 5]
    remaining_scores = [_safe_float(doc.get("score")) for doc in next5]

    title_tokens: set[str] = set()
    doc_tokens: set[str] = set()
    for doc in state.docs:
        title_tokens.update(_content_tokens(str(doc.get("title") or "")))
        doc_tokens.update(_content_tokens(str(doc.get("text") or "")))

    features: list[float] = [
        float(len(question.split())),
        float(len(q_tokens)),
        float(sum(ch.isdigit() for ch in question)),
        float(len(state.docs)),
        float(state.frontier_cursor),
        float(len(state.seen_titles())),
        float(max(state_scores) if state_scores else 0.0),
        float(sum(state_scores) / len(state_scores) if state_scores else 0.0),
        float(max(remaining_scores) if remaining_scores else 0.0),
        float(sum(remaining_scores) / len(remaining_scores) if remaining_scores else 0.0),
        float(_set_overlap(q_token_set, doc_tokens)),
        float(_set_overlap(q_token_set, title_tokens)),
        float(action_cost),
        float(len(detect_bridge_entities(state))),
    ]
    features.extend(1.0 if action == candidate else 0.0 for candidate in action_set)
    return features


def expected_continuation_cost(
    *,
    prior_gap: str,
    has_docs: bool,
    retrieval_cost: float = 128.0,
    control_cost: float = 128.0,
) -> float:
    """Deterministic expected-cost proxy computed solely from pre-decision state."""
    if prior_gap.strip():
        return float(control_cost + retrieval_cost)
    if has_docs:
        return float(control_cost)
    return float(retrieval_cost)


def extract_continuation_features(
    state: EvidenceState,
    *,
    step: int,
    retrieval_cost: float = 128.0,
    control_cost: float = 128.0,
) -> list[float]:
    """Extract observable state features for the learned continuation gate."""
    question = str(state.question)
    q_tokens = _content_tokens(question)
    q_type = _question_type_flags(question)

    titles = [str(doc.get("title") or "") for doc in state.docs]
    title_tokens: set[str] = set()
    for title in titles:
        title_tokens.update(_content_tokens(title))

    doc_count = float(len(state.docs))
    total_chars = float(
        sum(len(str(doc.get("title") or "")) + len(str(doc.get("text") or "")) for doc in state.docs)
    )
    chars_per_doc = total_chars / max(doc_count, 1.0)
    cost_proxy = expected_continuation_cost(
        prior_gap=state.gap,
        has_docs=bool(state.docs),
        retrieval_cost=retrieval_cost,
        control_cost=control_cost,
    )

    return [
        float(len(question.split())),
        float(len(q_tokens)),
        float(sum(ch.isdigit() for ch in question)),
        float(q_type["who"]),
        float(q_type["what"]),
        float(q_type["when"]),
        float(q_type["where"]),
        float(q_type["which"]),
        float(q_type["is_compare"]),
        float(q_type["how"]),
        doc_count,
        float(len({normalize_title(t) for t in titles if t})),
        total_chars,
        chars_per_doc,
        float(_set_overlap(set(q_tokens), title_tokens)),
        float(step),
        float(len(state.actions)),
        float(state.actions.count("retrieve_more")),
        float(state.actions.count("sufficiency_check")),
        float(state.actions.count("gap_query")),
        float(state.actions.count("rewrite_query")),
        float(state.actions.count("bridge_entity_expand")),
        float(state.actions.count("stop_answer")),
        float(state.sufficient),
        float(bool(state.gap.strip())),
        float(len(_content_tokens(state.gap))),
        cost_proxy,
    ]
