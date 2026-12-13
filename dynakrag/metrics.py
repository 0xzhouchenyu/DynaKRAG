"""Evaluation metrics and paired bootstrap significance testing with Holm correction."""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Any, Sequence

import numpy as np

from dynakrag.state import normalize_title

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")
_PUNCTUATION = set(string.punctuation)


def normalize_answer(text: str) -> str:
    """Standard SQuAD/HotpotQA answer normalization."""
    lowered = str(text or "").lower()
    no_punc = "".join(ch for ch in lowered if ch not in _PUNCTUATION)
    no_articles = _ARTICLES_RE.sub(" ", no_punc)
    return " ".join(no_articles.split())


def exact_match_score(prediction: str, gold: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(gold))


def f1_score(prediction: str, gold: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2.0 * precision * recall / (precision + recall)


def support_recall(
    selected_docs: Sequence[dict[str, Any]],
    support_titles: Sequence[str],
) -> float:
    """Recall of gold supporting document titles (used only for supervision and evaluation)."""
    gold = {normalize_title(title) for title in support_titles if str(title).strip()}
    if not gold:
        return 1.0
    selected = {normalize_title(str(doc.get("title") or "")) for doc in selected_docs}
    return len(gold & selected) / len(gold)


def evaluate_prediction(
    prediction: str,
    gold_answer: str,
    selected_docs: Sequence[dict[str, Any]],
    support_titles: Sequence[str] = (),
) -> dict[str, float]:
    """Compute EM, token-level F1, and supporting-evidence recall for one example."""
    return {
        "em": exact_match_score(prediction, gold_answer),
        "f1": f1_score(prediction, gold_answer),
        "support_recall": support_recall(selected_docs, support_titles),
    }


def paired_bootstrap_pvalue(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    *,
    n_resamples: int = 10_000,
    seed: int = 13,
) -> float:
    """Two-sided paired bootstrap p-value testing whether mean(A) != mean(B)."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("scores_a and scores_b must be non-empty arrays of equal length")
    diff = a - b
    observed = float(np.mean(diff))
    if observed == 0.0:
        return 1.0
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, diff.size, size=(n_resamples, diff.size))
    boot_means = diff[indices].mean(axis=1)
    if observed > 0.0:
        tail = float(np.mean(boot_means <= 0.0))
    else:
        tail = float(np.mean(boot_means >= 0.0))
    return min(1.0, 2.0 * tail)


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Apply Holm-Bonferroni step-down correction to a family of p-values."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda pair: pair[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        corrected = min(1.0, p_val * (m - rank))
        running_max = max(running_max, corrected)
        adjusted[orig_idx] = running_max
    return adjusted
