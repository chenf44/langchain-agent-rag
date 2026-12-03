"""Optional reranking of retrieval candidates.

Reranking re-orders the candidate pool a retriever produced. Two strategies are
provided:

- ``coverage``: a lightweight, dependency-free rescoring that rewards candidates
  containing more of the query's terms (weighted by rarity). It helps same-language
  precision but is neutral for cross-lingual matches (zero term overlap), so it
  never reorders a purely semantic cross-lingual result downward.
- ``cross_encoder``: a real cross-encoder (e.g. BAAI/bge-reranker-v2-m3) that
  jointly encodes (query, passage). This is the option that improves cross-lingual
  ranking. It needs the optional ``sentence-transformers`` extra and downloads a
  model on first use.

Reranking only reorders already-authorized candidates; it cannot widen the
document scope or introduce new chunks.
"""

from __future__ import annotations

import re
import threading
from typing import Protocol

from app.config import Settings
from app.tokenize import tokenize

_WORD_RE = re.compile(r"[a-z0-9_]+|[\u3400-\u9fff]+")


class Reranker(Protocol):
    def rerank(self, query: str, candidates: list[dict], top_k: int) -> list[dict]: ...


def _normalize(values: list[float]) -> list[float]:
    if not values:
        return []
    lo, hi = min(values), max(values)
    if hi - lo < 1e-12:
        return [1.0] * len(values)
    return [(value - lo) / (hi - lo) for value in values]


class NoReranker:
    def rerank(self, query: str, candidates: list[dict], top_k: int) -> list[dict]:
        return candidates[:top_k]


class CoverageReranker:
    """Reweight by query-term coverage while preserving semantic-only order."""

    def __init__(self, score_weight: float = 0.4, coverage_weight: float = 0.6):
        self.score_weight = score_weight
        self.coverage_weight = coverage_weight

    def rerank(self, query: str, candidates: list[dict], top_k: int) -> list[dict]:
        if not candidates:
            return []
        query_terms = set(tokenize(query))
        scores = _normalize([float(item.get("score") or 0.0) for item in candidates])
        rescored = []
        for item, base in zip(candidates, scores, strict=True):
            text_terms = set(tokenize(item.get("text", "")))
            covered = len(query_terms & text_terms) / len(query_terms) if query_terms else 0.0
            combined = self.score_weight * base + self.coverage_weight * covered
            rescored.append((combined, item))
        # Stable: ties keep the retriever's original order.
        rescored.sort(key=lambda pair: -pair[0])
        return [item for _, item in rescored[:top_k]]


class CrossEncoderReranker:
    """Joint query-passage rescoring; handles cross-lingual matching."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:  # pragma: no cover - depends on optional extra
                raise RuntimeError(
                    "cross_encoder 重排需要安装可选依赖：pip install sentence-transformers"
                ) from exc
            with self._lock:
                if self._model is None:
                    self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(self, query: str, candidates: list[dict], top_k: int) -> list[dict]:
        if not candidates:
            return []
        model = self._load()
        pairs = [(query, item.get("text", "")) for item in candidates]
        scores = model.predict(pairs)
        order = sorted(range(len(candidates)), key=lambda i: -float(scores[i]))
        return [candidates[i] for i in order[:top_k]]


def create_reranker(settings: Settings) -> Reranker:
    provider = settings.rerank_provider
    if provider == "cross_encoder":
        return CrossEncoderReranker(settings.rerank_model)
    if provider == "coverage":
        return CoverageReranker()
    return NoReranker()
