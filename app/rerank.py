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

Cross-encoder inference is the one heavy step, so it has its own budget: a single
dedicated worker thread (never the pool behind ``asyncio.to_thread``, which the rest
of the app shares), a bounded number of waiting requests, a deadline, and bounded
batch and sequence sizes. A rerank that cannot finish raises ``RerankError``; it never
falls back to the un-reranked order. A running inference cannot be killed: after a
timeout or a cancellation the thread stops at the next batch boundary, and only then
is its seat free again.
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Protocol, TypeVar

from app.config import Settings
from app.tokenize import tokenize

logger = logging.getLogger("zhiyu")
T = TypeVar("T")

_WORD_RE = re.compile(r"[a-z0-9_]+|[\u3400-\u9fff]+")


class RerankError(RuntimeError):
    """Reranking could not complete. Callers fail; they do not fall back to another order."""


class RerankBusy(RerankError):
    """The worker and every waiting seat are taken by jobs that have not ended."""


class RerankTimeout(RerankError):
    """No result within the deadline; the job may still be queued or finishing a batch."""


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


class RerankGate:
    """One worker thread and a bounded number of waiting seats for blocking rerank work.

    The thread belongs to this gate, so a slow or stuck job cannot occupy the pool behind
    ``asyncio.to_thread``. There is exactly one thread because a single model object is not
    known to be safe to share between threads. A seat (running or waiting) is handed back
    only by the worker thread, once the job has really ended or was skipped because its
    caller had already left. A caller that times out or is cancelled therefore never makes
    room for more work than the thread can do. Nothing here is bound to an event loop.
    """

    def __init__(self, waiting: int):
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="zhiyu-rerank")
        self.capacity = 1 + waiting
        self._pending = 0
        self._lock = threading.Lock()

    @property
    def pending(self) -> int:
        """Jobs admitted and not yet ended on the worker thread (running + waiting)."""
        with self._lock:
            return self._pending

    def _leave(self) -> None:
        with self._lock:
            self._pending -= 1

    async def run(self, work: Callable[[Callable[[], bool]], T], timeout: float) -> T:
        """Run ``work(should_stop)`` on the worker thread and wait at most ``timeout`` seconds.

        The deadline starts now, so it covers the wait for the thread as well as the work.
        """
        with self._lock:
            admitted = self._pending < self.capacity
            if admitted:
                self._pending += 1
        if not admitted:
            # The seats cover every search the chat limits admit, so this means
            # abandoned jobs are piled up behind a worker that does not come back.
            logger.warning(
                "rerank refused: all %d seats are held by unfinished jobs; if this "
                "persists the rerank worker is stuck and the service must be restarted",
                self.capacity,
            )
            raise RerankBusy(
                "重排排队已满：此前超时或取消的重排仍占用推理线程；"
                "请稍后重试，持续出现时需要重启服务"
            )
        started = threading.Event()
        abandoned = threading.Event()

        def job() -> T | None:
            try:
                if abandoned.is_set():
                    return None  # the caller left while this was waiting for the thread
                started.set()
                return work(abandoned.is_set)
            finally:
                self._leave()

        try:
            future = self._executor.submit(job)
        except BaseException:
            self._leave()
            raise
        waiter = asyncio.wrap_future(future)
        # An abandoned job's outcome is nobody's to read; keep asyncio from logging it.
        waiter.add_done_callback(lambda done: done.cancelled() or done.exception())
        try:
            # wait() leaves the future alone on timeout and on cancellation (wait_for would
            # cancel it), so the job always reaches its `finally` and no seat is freed early.
            finished, _ = await asyncio.wait({waiter}, timeout=timeout)
        except BaseException:
            abandoned.set()  # the request was cancelled or timed out further up
            raise
        if not finished:
            abandoned.set()
            running = started.is_set()
            # The thread cannot be killed; it stops at its next batch and then frees the seat.
            logger.warning(
                "rerank timed out after %.0fs (%s); %d seat(s) still held. If 429 or 504 "
                "persists, the rerank worker is stuck and the service must be restarted",
                timeout,
                "load or inference still running" if running else "still waiting for the worker",
                self.pending,
            )
            if running:
                raise RerankTimeout(
                    "重排超时；首次使用需要加载模型，请稍后重试，"
                    "或调小 RERANK_TOP_N、调大 RERANK_TIMEOUT"
                )
            raise RerankTimeout(
                "重排超时：前一个重排尚未结束，本次请求一直在排队；"
                "请稍后重试，持续出现时需要重启服务"
            )
        return waiter.result()


class CrossEncoderReranker:
    """Joint query-passage rescoring; handles cross-lingual matching.

    ``arerank`` is what the app calls: it runs ``rerank`` behind this instance's gate.
    ``rerank`` itself is blocking and unbounded.
    """

    def __init__(
        self,
        model_name: str,
        *,
        max_waiting: int = 32,
        timeout: float = 90.0,
        batch_size: int = 8,
        max_length: int = 1024,
    ):
        self.model_name = model_name
        self.timeout = timeout
        self.batch_size = batch_size
        self.max_length = max_length
        self._model = None
        self._lock = threading.Lock()
        self._gate = RerankGate(max_waiting)

    def _load(self):
        model = self._model
        if model is not None:
            return model
        # One loader at a time. A failed import or load leaves nothing behind, so the next
        # request simply tries again.
        with self._lock:
            if self._model is None:
                try:
                    from sentence_transformers import CrossEncoder
                except ImportError as exc:
                    raise RerankError(
                        "cross_encoder 重排需要安装可选依赖：pip install sentence-transformers"
                    ) from exc
                try:
                    # The tokenizer truncates each pair to max_length tokens.
                    self._model = CrossEncoder(self.model_name, max_length=self.max_length)
                except Exception as exc:
                    # Loader messages can contain paths, URLs or tokens: log the type only.
                    logger.warning("rerank model load failed: %s", type(exc).__name__)
                    raise RerankError(
                        "重排模型加载失败；请检查 RERANK_MODEL、本地模型缓存和网络后重试"
                    ) from exc
            return self._model

    def rerank(
        self,
        query: str,
        candidates: list[dict],
        top_k: int,
        *,
        should_stop: Callable[[], bool] | None = None,
    ) -> list[dict]:
        if not candidates:
            return []
        model = self._load()
        texts = [item.get("text") or "" for item in candidates]
        # Longest first: a batch pads to similar lengths, and the costliest batch runs first.
        order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
        scores = [0.0] * len(texts)
        for start in range(0, len(order), self.batch_size):
            if should_stop is not None and should_stop():
                # Inference cannot be interrupted, but it need not start another batch.
                raise RerankError("重排已取消")
            batch = order[start : start + self.batch_size]
            try:
                raw = model.predict(
                    [(query, texts[i]) for i in batch],
                    batch_size=self.batch_size,
                    show_progress_bar=False,
                )
            except Exception as exc:
                logger.warning("rerank inference failed: %s", type(exc).__name__)
                raise RerankError(
                    "重排模型推理失败；请检查 RERANK_MAX_LENGTH、RERANK_BATCH_SIZE 和可用内存后重试"
                ) from exc
            try:
                values = [float(value) for value in raw]
            except (TypeError, ValueError):
                values = []  # not one number per pair
            # A NaN would sort arbitrarily: that is a silent downgrade, so it is an error.
            if len(values) != len(batch) or not all(math.isfinite(value) for value in values):
                raise RerankError(
                    "重排模型返回的分数数量或数值无效；请确认 RERANK_MODEL 是输出单个相关性分数的重排模型"
                )
            for i, value in zip(batch, values, strict=True):
                scores[i] = value
        # Stable: ties keep the retriever's original order.
        ranking = sorted(range(len(candidates)), key=lambda i: -scores[i])
        return [candidates[i] for i in ranking[:top_k]]

    async def arerank(self, query: str, candidates: list[dict], top_k: int) -> list[dict]:
        """Rerank on the dedicated worker; raises RerankBusy or RerankTimeout, never falls back."""
        if not candidates:
            return []
        return await self._gate.run(
            lambda stopped: self.rerank(query, candidates, top_k, should_stop=stopped),
            self.timeout,
        )


def create_reranker(settings: Settings) -> Reranker:
    provider = settings.rerank_provider
    if provider == "cross_encoder":
        return CrossEncoderReranker(
            settings.rerank_model,
            # Every search the chat limits can admit at once gets a seat, so a healthy
            # gate never refuses a request the chat semaphore let in.
            max_waiting=settings.max_concurrent_chats * settings.max_tool_calls,
            timeout=settings.rerank_timeout,
            batch_size=settings.rerank_batch_size,
            max_length=settings.rerank_max_length,
        )
    if provider == "coverage":
        return CoverageReranker()
    return NoReranker()
