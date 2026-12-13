"""Shared evidence state and deterministic action-validity layer (Algorithm 1)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Sequence

# Six loop actions + one terminal compression action = seven atomic operations.
LOOP_ACTIONS: tuple[str, ...] = (
    "retrieve_more",
    "sufficiency_check",
    "gap_query",
    "bridge_entity_expand",
    "rewrite_query",
    "stop_answer",
)

ACQUISITION_ACTIONS: frozenset[str] = frozenset(
    {
        "retrieve_more",
        "gap_query",
        "rewrite_query",
        "bridge_entity_expand",
    }
)

TERMINAL_ACTION: str = "compress_answer_evidence"

ALL_ATOMIC_ACTIONS: tuple[str, ...] = LOOP_ACTIONS + (TERMINAL_ACTION,)

_ENTITY_RE = re.compile(r"\b[A-Z][A-Za-z0-9&.'-]*(?:\s+[A-Z][A-Za-z0-9&.'-]*){0,4}")


def normalize_title(title: str) -> str:
    """Normalize a document title for deduplication and matching."""
    return " ".join(str(title or "").strip().lower().split())


@dataclass
class EvidenceState:
    """Observable multi-hop evidence state maintained across control steps.

    Intentionally stores only inference-time observable fields (question,
    retrieved documents, frontier cursor, diagnostic feedback, action history,
    and accumulated execution cost). Gold answers and supporting-fact labels
    are never stored on the state.
    """

    question: str
    example_id: str = ""
    docs: list[dict[str, Any]] = field(default_factory=list)
    frontier_cursor: int = 0
    last_query: str = ""
    gap: str = ""
    sufficient: bool = False
    sufficiency_checked: bool = False
    actions: list[str] = field(default_factory=list)
    retrieval_calls: int = 0
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    compressed: bool = False

    def __post_init__(self) -> None:
        if not self.last_query:
            self.last_query = self.question

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def seen_doc_ids(self) -> set[str]:
        return {str(doc.get("doc_id") or "") for doc in self.docs if doc.get("doc_id")}

    def seen_titles(self) -> set[str]:
        return {
            normalize_title(str(doc.get("title") or ""))
            for doc in self.docs
            if doc.get("title")
        }


@dataclass
class ActionOutcome:
    """Result returned by executing one atomic evidence operation."""

    action: str
    docs: list[dict[str, Any]] = field(default_factory=list)
    query: str = ""
    gap: str = ""
    sufficient: bool | None = None
    frontier_advance: int = 0
    retrieval_calls: int = 0
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    raw: str = ""


def detect_bridge_entities(state: EvidenceState, *, max_entities: int = 8) -> list[str]:
    """Extract capitalized bridge-entity candidates from currently retrieved documents."""
    candidates: list[str] = []
    seen: set[str] = set()
    for doc in state.docs:
        for snippet in (str(doc.get("title") or ""), str(doc.get("text") or "")[:240]):
            for match in _ENTITY_RE.findall(snippet):
                entity = match.strip()
                key = entity.lower()
                if len(entity) < 3 or key in seen:
                    continue
                seen.add(key)
                candidates.append(entity)
                if len(candidates) >= max_entities:
                    return candidates
    return candidates


def merge_unseen_docs(
    existing: Sequence[dict[str, Any]],
    incoming: Sequence[dict[str, Any]],
    *,
    limit: int = 12,
) -> list[dict[str, Any]]:
    """Append unseen documents to the evidence state up to ``limit``."""
    merged = [dict(doc) for doc in existing]
    seen_ids = {str(doc.get("doc_id") or "") for doc in merged if doc.get("doc_id")}
    seen_titles = {
        normalize_title(str(doc.get("title") or ""))
        for doc in merged
        if doc.get("title")
    }
    for doc in incoming:
        if len(merged) >= limit:
            break
        doc_id = str(doc.get("doc_id") or "")
        title_key = normalize_title(str(doc.get("title") or ""))
        if doc_id and doc_id in seen_ids:
            continue
        if not doc_id and title_key and title_key in seen_titles:
            continue
        merged.append(dict(doc))
        if doc_id:
            seen_ids.add(doc_id)
        if title_key:
            seen_titles.add(title_key)
    return merged


def valid_actions(
    state: EvidenceState,
    action_set: Sequence[str] = LOOP_ACTIONS,
    *,
    has_frontier_remaining: bool = True,
) -> list[str]:
    """Construct the deterministic executable action set A(s_t).

    Prerequisites mirror Section "Unified Evidence-Action Framework":
    - ``retrieve_more`` requires remaining documents on the initial frontier.
    - ``rewrite_query`` and ``sufficiency_check`` require retrieved evidence
      (and ``sufficiency_check`` is not repeated before new evidence arrives).
    - ``gap_query`` requires an identified missing-information gap.
    - ``bridge_entity_expand`` requires at least one detected bridge candidate.
    - ``stop_answer`` requires retrieved evidence (or immediate termination if
      sufficiency has already been confirmed).
    - ``compress_answer_evidence`` is terminal-only and excluded from the loop.
    """
    if state.sufficient:
        return ["stop_answer"] if "stop_answer" in action_set else []

    executable: list[str] = []
    for action in action_set:
        if action == TERMINAL_ACTION:
            continue
        if action == "retrieve_more":
            if has_frontier_remaining:
                executable.append(action)
        elif action == "sufficiency_check":
            if state.docs and not state.sufficiency_checked:
                executable.append(action)
        elif action == "gap_query":
            if state.gap.strip():
                executable.append(action)
        elif action == "bridge_entity_expand":
            if state.docs and detect_bridge_entities(state):
                executable.append(action)
        elif action == "rewrite_query":
            if state.docs:
                executable.append(action)
        elif action == "stop_answer":
            if state.docs:
                executable.append(action)
    return executable


def filter_budget(
    actions: Sequence[str],
    state: EvidenceState,
    *,
    max_retrieval_calls: int | None = None,
) -> list[str]:
    """Filter retrieval operations when an explicit retrieval-call cap is active."""
    if max_retrieval_calls is None:
        return list(actions)
    if state.retrieval_calls < max_retrieval_calls:
        return list(actions)
    filtered = [action for action in actions if action not in ACQUISITION_ACTIONS]
    return filtered if filtered else ["stop_answer"]
