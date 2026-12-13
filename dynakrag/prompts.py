"""Prompts and structured output parsers for DynaKRAG atomic operations."""

from __future__ import annotations

import json
import re
from typing import Any, Sequence


def format_evidence_block(docs: Sequence[dict[str, Any]], *, max_chars_per_doc: int = 600) -> str:
    """Format retrieved passages into numbered evidence lines."""
    if not docs:
        return "No external evidence is provided."
    lines: list[str] = []
    for idx, doc in enumerate(docs, start=1):
        title = str(doc.get("title") or f"Document {idx}").strip()
        text = str(doc.get("text") or "").strip()
        if max_chars_per_doc > 0:
            text = text[:max_chars_per_doc]
        lines.append(f"[{idx}] {title}: {text}")
    return "\n".join(lines)


def build_sufficiency_prompt(question: str, docs: Sequence[dict[str, Any]]) -> str:
    """Prompt for ``sufficiency_check``."""
    return (
        "You are DynaKRAG performing an atomic sufficiency_check action.\n"
        "Judge whether the current evidence is enough to answer the question.\n"
        "Return JSON with keys sufficient, gap, next_query. If sufficient is true, next_query may be empty.\n\n"
        f"Question: {question}\n\nEvidence:\n{format_evidence_block(docs)}"
    )


def build_gap_query_prompt(question: str, docs: Sequence[dict[str, Any]], gap: str) -> str:
    """Prompt for ``gap_query``."""
    return (
        "You are DynaKRAG performing an atomic gap_query action.\n"
        "Turn the missing evidence gap into one retrieval query.\n"
        "Return JSON with keys gap and next_query.\n\n"
        f"Question: {question}\n\nGap: {gap or 'unknown'}\n\n"
        f"Evidence:\n{format_evidence_block(docs)}"
    )


def build_rewrite_query_prompt(question: str, docs: Sequence[dict[str, Any]]) -> str:
    """Prompt for ``rewrite_query``."""
    return (
        "You are DynaKRAG performing an atomic rewrite_query action.\n"
        "Generate one concise next-hop retrieval query from the question and current evidence.\n"
        "Return JSON with keys search_query and reason.\n\n"
        f"Question: {question}\n\nEvidence:\n{format_evidence_block(docs)}"
    )


def build_compression_prompt(
    question: str,
    docs: Sequence[dict[str, Any]],
    *,
    style: str = "answer_focused",
    max_snippets: int = 8,
) -> str:
    """Prompt for terminal ``compress_answer_evidence``."""
    evidence = format_evidence_block(docs, max_chars_per_doc=0)
    if style == "answer_focused":
        return (
            "You are DynaKRAG performing terminal evidence compression before answer generation.\n"
            "Keep only evidence snippets needed to answer the multi-hop question, including bridge entities, "
            "comparisons, dates, titles, and constraints.\n"
            "Do not answer the question. Do not invent facts. Drop distractor evidence.\n"
            f"Return JSON with key evidence: a list of at most {max_snippets} objects, "
            "each with keys title and snippet.\n\n"
            f"Question: {question}\n\nEvidence:\n{evidence}"
        )
    if style == "answer_focused_fact_table":
        return (
            "You are DynaKRAG performing terminal evidence compression before answer generation.\n"
            "Convert the source documents into compact atomic facts for answering the multi-hop question.\n"
            "Return separate evidence objects for distinct source documents or compared entities whenever "
            "each contributes an answer-critical fact.\n"
            "Each snippet must be a terse fact table in plain text: include entity names, attributes, dates, "
            "counts, aliases, titles, relation direction, and negation exactly as supported.\n"
            "Do not answer the question, do not infer beyond the sources, and do not drop a source that "
            "contains a necessary competing entity or bridge.\n"
            f"Return JSON with key evidence: a list of at most {max_snippets} objects, "
            "each with keys title and snippet.\n\n"
            f"Question: {question}\n\nEvidence:\n{evidence}"
        )
    raise ValueError(f"Unsupported compression prompt style: {style!r}")


def build_final_answer_prompt(
    question: str,
    docs: Sequence[dict[str, Any]],
    *,
    style: str = "strict_multihop",
) -> str:
    """Prompt for final short-form multi-hop answer generation."""
    evidence = format_evidence_block(docs, max_chars_per_doc=0)
    if style == "strict_multihop":
        return (
            "You are answering a multi-hop question from evidence.\n"
            "Use the evidence to identify the exact entity, date, number, title, or yes/no answer.\n"
            "Do not explain. Do not include citations. Return only the shortest correct final answer.\n\n"
            f"Question: {question}\n\n"
            f"Evidence:\n{evidence}\n\n"
            "Short answer:"
        )
    if style == "default":
        return (
            "Answer the question using the provided evidence when it is useful. "
            "Return only the short final answer.\n\n"
            f"Question: {question}\n\n"
            f"Evidence:\n{evidence}\n\n"
            "Final answer:"
        )
    raise ValueError(f"Unsupported final answer prompt style: {style!r}")


def extract_json_object(raw: str) -> dict[str, Any]:
    """Robustly parse the first JSON object from an LLM completion."""
    text = str(raw or "").strip()
    if not text:
        return {}
    # Strip optional markdown code fences.
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1)
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def parse_compressed_evidence(
    raw: str,
    source_docs: Sequence[dict[str, Any]],
    *,
    max_snippets: int = 8,
) -> list[dict[str, Any]]:
    """Parse compressed evidence snippets from JSON output, falling back to ``source_docs``."""
    payload = extract_json_object(raw)
    entries = payload.get("evidence") or payload.get("snippets") or []
    if not isinstance(entries, list):
        return [dict(doc) for doc in source_docs]

    title_to_id = {
        str(doc.get("title") or "").strip().lower(): str(doc.get("doc_id") or "")
        for doc in source_docs
    }
    compressed: list[dict[str, Any]] = []
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            continue
        snippet = str(entry.get("snippet") or entry.get("text") or "").strip()
        if not snippet:
            continue
        title = str(entry.get("title") or f"Snippet {idx + 1}").strip()
        doc_id = title_to_id.get(title.lower(), f"compressed_{idx}")
        compressed.append({"doc_id": doc_id, "title": title, "text": snippet})
        if len(compressed) >= max_snippets:
            break
    return compressed if compressed else [dict(doc) for doc in source_docs]


def clean_answer(raw: str) -> str:
    """Extract a clean single-line short answer from model output."""
    text = str(raw or "").strip()
    if not text:
        return ""
    first_line = text.splitlines()[0].strip()
    for prefix in ("Short answer:", "Final answer:", "Answer:"):
        if first_line.lower().startswith(prefix.lower()):
            first_line = first_line[len(prefix) :].strip()
    return first_line.strip().strip('"').strip("'")
