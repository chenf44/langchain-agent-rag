"""Optional reranking of retrieval candidates.

Reranking re-orders the candidate pool a retriever produced. Two strategies are
provided:

- ``coverage``: a lightweight, dependency-free rescoring that rewards candidates
  containing more of the query's distinct terms (every term counts the same). Term
  overlap says nothing about a passage written in another script, so each candidate
  is classed as Chinese or not and each of the two groups is re-sorted inside the
  ranks it already held. Every rank keeps a passage of the same script: a passage
  only changes places with passages of its own script, and within each script the
  order is exactly what plain coverage rescoring gives. That is all this reranker
  promises. It does not judge cross-lingual relevance, and in hybrid mode the RRF
  fusion in the retriever still lifts passages that share words with the query
  before reranking starts; that part is still open.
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


# The script of a passage is read from its prose: fenced code, inline code spans and URLs
# are Latin whatever language the passage is written in.
_NON_PROSE_RE = re.compile(r"```.*?(?:```|\Z)|`[^`\n]*`|https?://[!-~]+", re.DOTALL)

# A passage counts as Chinese once a fifth of the distinct terms in its prose are Han.
# Chinese text routinely embeds Latin identifiers and product names, English text rarely
# embeds Han, hence a threshold well below one half.
_HAN_SHARE = 0.2


def _han_share(terms: set[str]) -> float | None:
    """Share of Han terms among the terms that carry a script; None when no term does."""
    han = latin = 0
    for term in terms:
        if term[0] >= "\u3400":
            han += 1
        elif any(char.isalpha() for char in term):
            latin += 1
    return han / (han + latin) if han + latin else None


def _is_han(text: str, terms: set[str]) -> bool:
    """Whether a passage is written in Chinese; ``terms`` is ``set(tokenize(text))``.

    A passage that is nothing but code or links is judged on its full text, and one
    with no Han or Latin term at all (digits, empty) is not Chinese.
    """
    prose, stripped = _NON_PROSE_RE.subn(" ", text)
    share = _han_share(set(tokenize(prose))) if stripped else None
    if share is None:
        share = _han_share(terms)
    return share is not None and share >= _HAN_SHARE


class CoverageReranker:
    """Reweight by query-term coverage, comparing only passages written in the same script.

    Scores are normalized and combined with coverage over the whole pool, as plain
    coverage rescoring does; only the sort is per script. Chinese passages are re-sorted
    inside the ranks Chinese passages already held, and all other passages inside theirs.
    So every rank keeps a passage of the same script, a passage only changes places with
    passages of its own script, and within each script the order is exactly the plain
    coverage order. Which script holds which rank is the retriever's decision.
    """

    def __init__(self, score_weight: float = 0.4, coverage_weight: float = 0.6):
        self.score_weight = score_weight
        self.coverage_weight = coverage_weight

    def rerank(self, query: str, candidates: list[dict], top_k: int) -> list[dict]:
        if not candidates:
            return []
        query_terms = set(tokenize(query))
        scores = _normalize([float(item.get("score") or 0.0) for item in candidates])
        combined: list[float] = []
        ranks: dict[bool, list[int]] = {}
        for rank, (item, base) in enumerate(zip(candidates, scores, strict=True)):
            text = item.get("text") or ""
            text_terms = set(tokenize(text))
            covered = len(query_terms & text_terms) / len(query_terms) if query_terms else 0.0
            combined.append(self.score_weight * base + self.coverage_weight * covered)
            ranks.setdefault(_is_han(text, text_terms), []).append(rank)
        result = list(candidates)
        for held in ranks.values():
            # Stable: ties keep the retriever's original order. The winners fill the
            # ranks their own script already held.
            winners = sorted(held, key=lambda rank: -combined[rank])
            for rank, winner in zip(held, winners, strict=True):
                result[rank] = candidates[winner]
        return result[:top_k]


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
