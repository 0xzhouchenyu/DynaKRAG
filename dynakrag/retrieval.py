"""Hybrid BM25 + BGE-large-en-v1.5 FAISS retrieval interface with RRF frontier fusion."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(str(text or "").lower())


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[dict[str, Any]]],
    *,
    rrf_k: int = 60,
    top_k: int = 100,
) -> list[dict[str, Any]]:
    """Fuse ranked document lists (e.g., BM25 + dense BGE) by Reciprocal Rank Fusion."""
    scores: dict[str, float] = {}
    docs_by_id: dict[str, dict[str, Any]] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            doc_id = str(doc.get("doc_id") or "")
            if not doc_id:
                continue
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
            if doc_id not in docs_by_id:
                docs_by_id[doc_id] = dict(doc)

    ordered_ids = sorted(scores.keys(), key=lambda d: scores[d], reverse=True)[:top_k]
    fused: list[dict[str, Any]] = []
    for rank, doc_id in enumerate(ordered_ids, start=1):
        entry = dict(docs_by_id[doc_id])
        entry["score"] = float(scores[doc_id])
        entry["rank"] = rank
        fused.append(entry)
    return fused


class Retriever(Protocol):
    """Minimal retrieval interface consumed by DynaKRAG."""

    def initial_frontier(self, example_id: str, question: str, *, top_k: int = 100) -> list[dict[str, Any]]:
        """Return the RRF-fused initial retrieval frontier for a question."""
        ...

    def dense_search(self, query: str, *, top_k: int = 10) -> list[dict[str, Any]]:
        """Search the dense index for targeted acquisition actions."""
        ...


class InMemoryRetriever:
    """Lightweight BM25 / lexical-overlap retriever over an in-memory document list."""

    def __init__(
        self,
        corpus: Sequence[dict[str, Any]],
        *,
        precomputed_frontiers: dict[str, list[dict[str, Any]]] | None = None,
    ) -> None:
        self.corpus = [dict(doc) for doc in corpus]
        self.precomputed_frontiers = precomputed_frontiers or {}
        self._tokenized = [
            _tokenize(f"{doc.get('title', '')} {doc.get('text', '')}") for doc in self.corpus
        ]
        try:
            from rank_bm25 import BM25Okapi

            self._bm25 = BM25Okapi(self._tokenized) if self._tokenized else None
        except ImportError:
            self._bm25 = None

    def _score_query(self, query: str, *, top_k: int) -> list[dict[str, Any]]:
        if not self.corpus:
            return []
        q_tokens = _tokenize(query)
        if self._bm25 is not None:
            raw_scores = [float(s) for s in self._bm25.get_scores(q_tokens)]
        else:
            q_set = set(q_tokens)
            raw_scores = [
                len(q_set & set(toks)) / math.sqrt(max(len(toks), 1))
                for toks in self._tokenized
            ]
        order = sorted(range(len(self.corpus)), key=lambda i: raw_scores[i], reverse=True)[:top_k]
        results: list[dict[str, Any]] = []
        for rank, idx in enumerate(order, start=1):
            doc = dict(self.corpus[idx])
            doc["score"] = float(raw_scores[idx])
            doc["rank"] = rank
            results.append(doc)
        return results

    def initial_frontier(self, example_id: str, question: str, *, top_k: int = 100) -> list[dict[str, Any]]:
        if example_id in self.precomputed_frontiers:
            return [dict(doc) for doc in self.precomputed_frontiers[example_id][:top_k]]
        return self._score_query(question, top_k=top_k)

    def dense_search(self, query: str, *, top_k: int = 10) -> list[dict[str, Any]]:
        return self._score_query(query, top_k=top_k)


class HybridFAISSRetriever:
    """Production retriever: precomputed RRF initial frontier + BGE-large-en-v1.5 FAISS search.

    Matches Section "Implementation details":
    - ``retrieve_more`` advances the RRF-fused BM25 + dense frontier.
    - ``gap_query``, ``rewrite_query``, and ``bridge_entity_expand`` search the
      BGE-large-en-v1.5 FAISS index and return unseen documents in score order.
    """

    def __init__(
        self,
        *,
        corpus_jsonl: str | Path,
        faiss_index_path: str | Path,
        bge_model_name: str = "BAAI/bge-large-en-v1.5",
        rrf_results_jsonl: str | Path | None = None,
        query_prefix: str = "Represent this sentence for searching relevant passages: ",
        device: str = "cuda:0",
    ) -> None:
        import faiss
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.corpus: list[dict[str, Any]] = []
        self.corpus_by_id: dict[str, dict[str, Any]] = {}
        with Path(corpus_jsonl).open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    doc = json.loads(line)
                    self.corpus.append(doc)
                    self.corpus_by_id[str(doc["doc_id"])] = doc

        self.index = faiss.read_index(str(faiss_index_path))
        self.query_prefix = query_prefix
        self.device = device if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(bge_model_name)
        self.encoder = AutoModel.from_pretrained(bge_model_name).to(self.device)
        self.encoder.eval()

        self.frontiers: dict[str, list[dict[str, Any]]] = {}
        if rrf_results_jsonl is not None and Path(rrf_results_jsonl).exists():
            with Path(rrf_results_jsonl).open("r", encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    docs = []
                    for entry in row.get("results", []):
                        doc_id = str(entry.get("doc_id") or "")
                        base = self.corpus_by_id.get(doc_id, entry)
                        merged = dict(base)
                        merged["score"] = float(entry.get("score", 0.0))
                        docs.append(merged)
                    self.frontiers[str(row["id"])] = docs

    def _encode_query(self, query: str) -> np.ndarray:
        import torch

        text = f"{self.query_prefix}{query}" if self.query_prefix else query
        encoded = self.tokenizer([text], padding=True, truncation=True, max_length=512, return_tensors="pt")
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        with torch.no_grad():
            outputs = self.encoder(**encoded)
            cls_emb = outputs.last_hidden_state[:, 0]
            cls_emb = torch.nn.functional.normalize(cls_emb, p=2, dim=-1)
        return cls_emb.cpu().numpy().astype(np.float32)

    def initial_frontier(self, example_id: str, question: str, *, top_k: int = 100) -> list[dict[str, Any]]:
        if example_id in self.frontiers:
            return [dict(doc) for doc in self.frontiers[example_id][:top_k]]
        return self.dense_search(question, top_k=top_k)

    def dense_search(self, query: str, *, top_k: int = 10) -> list[dict[str, Any]]:
        vec = self._encode_query(query)
        scores, indices = self.index.search(vec, int(top_k))
        results: list[dict[str, Any]] = []
        for rank, (idx, score) in enumerate(zip(indices[0], scores[0]), start=1):
            if idx < 0 or idx >= len(self.corpus):
                continue
            doc = dict(self.corpus[int(idx)])
            doc["score"] = float(score)
            doc["rank"] = rank
            results.append(doc)
        return results
