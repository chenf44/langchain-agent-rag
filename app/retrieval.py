"""Chinese-friendly BM25, real LangChain embeddings, and reciprocal rank fusion.

The dense store uses exact cosine ranking, not an approximate index. This is a
transparent small-data baseline; replace the adapter for large deployments.
"""

import asyncio
import math
from collections import Counter

import numpy as np
from langchain_core.embeddings import Embeddings

from app.config import Settings
from app.rerank import create_reranker
from app.store import KnowledgeStore
from app.tokenize import tokenize


class RetrievalError(RuntimeError):
    """A retriever could not serve the request; never silently downgrade it."""


def bm25_rank(query: str, chunks: list[dict]) -> list[tuple[dict, float]]:
    queries = set(tokenize(query))
    if not queries or not chunks:
        return []
    counters = [
        Counter(tokenize(f"{chunk['title']} {chunk['name']} {chunk['text']}")) for chunk in chunks
    ]
    lengths = [sum(counter.values()) for counter in counters]
    avg_length = sum(lengths) / len(lengths) or 1.0
    document_frequency = Counter(
        token for counter in counters for token in queries if token in counter
    )
    ranked = []
    for chunk, counter, length in zip(chunks, counters, lengths, strict=True):
        score = 0.0
        for token in queries:
            frequency = counter[token]
            if not frequency:
                continue
            idf = math.log(
                1
                + (len(chunks) - document_frequency[token] + 0.5)
                / (document_frequency[token] + 0.5)
            )
            denominator = frequency + 1.5 * (1 - 0.75 + 0.75 * length / avg_length)
            score += idf * frequency * 2.5 / denominator
        if score > 0:
            ranked.append((chunk, score))
    return sorted(ranked, key=lambda pair: (-pair[1], pair[0]["id"]))


def create_embeddings(settings: Settings) -> Embeddings:
    if settings.embedding_provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            model=settings.embedding_model,
            api_key=settings.embedding_api_key,
            base_url=settings.embedding_base_url,
            check_embedding_ctx_length=False,
            request_timeout=settings.model_timeout,
            max_retries=1,
        )
    if settings.embedding_provider == "ollama":
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(
            model=settings.ollama_embedding_model,
            base_url=settings.ollama_base_url,
            client_kwargs={"timeout": settings.model_timeout},
        )
    raise RetrievalError("尚未配置 Embedding；请使用 BM25，或在本地配置独立的 Embedding 服务")


def valid_vector(vector: list[float], dimensions: int | None = None) -> bool:
    try:
        array = np.asarray(vector, dtype=float)
        return bool(
            array.ndim == 1
            and len(array) > 0
            and (dimensions is None or len(array) == dimensions)
            and np.all(np.isfinite(array))
            and np.linalg.norm(array) > 0
        )
    except (TypeError, ValueError):
        return False


class Retriever:
    def __init__(
        self, store: KnowledgeStore, settings: Settings, embeddings: Embeddings | None = None
    ):
        self.store = store
        self.settings = settings
        self.embeddings = embeddings
        self.reranker = create_reranker(settings)
        self._vector_lock = asyncio.Lock()
        self._lexical_lock = asyncio.Lock()

    async def _dense_rank(self, query: str, chunks: list[dict]) -> list[tuple[dict, float]]:
        if not chunks:
            return []
        if self.embeddings is None:
            self.embeddings = create_embeddings(self.settings)
        # Serialization prevents duplicate paid embedding calls during parallel searches.
        async with self._vector_lock:
            vector = await self.embeddings.aembed_query(query)
            if not valid_vector(vector):
                raise RetrievalError("Embedding 服务返回了无效的查询向量")
            dimensions = len(vector)
            cached = self.store.cached_vectors(self.settings.embedding_fingerprint)
            missing = [
                chunk
                for chunk in chunks
                if not valid_vector(cached.get(chunk["id"], []), dimensions)
            ]
            for start in range(0, len(missing), 32):
                batch = missing[start : start + 32]
                values = await self.embeddings.aembed_documents([chunk["text"] for chunk in batch])
                if len(values) != len(batch) or not all(
                    valid_vector(value, dimensions) for value in values
                ):
                    raise RetrievalError("Embedding 服务返回的向量数量或维度不一致")
                entries = {chunk["id"]: value for chunk, value in zip(batch, values, strict=True)}
                self.store.cache_vectors(self.settings.embedding_fingerprint, entries)
                cached.update(entries)
            query_array = np.asarray(vector, dtype=float)
            matrix = np.asarray([cached[chunk["id"]] for chunk in chunks], dtype=float)
            scores = (matrix @ query_array) / (
                np.linalg.norm(matrix, axis=1) * np.linalg.norm(query_array)
            )
            return sorted(
                [
                    (chunk, float(score))
                    for chunk, score in zip(chunks, scores, strict=True)
                    if score >= self.settings.vector_min_score
                ],
                key=lambda pair: (-pair[1], pair[0]["id"]),
            )

    async def _lexical_rank(self, query: str, chunks: list[dict]) -> list[tuple[dict, float]]:
        # Keep the event loop responsive; retain the slot until the CPU worker really exits,
        # even when an HTTP request times out (cancelling a to_thread does not kill its thread).
        await self._lexical_lock.acquire()
        task = asyncio.create_task(asyncio.to_thread(bm25_rank, query, chunks))

        def completed(finished):
            self._lexical_lock.release()
            if not finished.cancelled():
                finished.exception()  # Retrieve exceptions if the waiting request was cancelled.

        task.add_done_callback(completed)
        return await asyncio.shield(task)

    async def search(
        self,
        query: str,
        *,
        mode: str = "bm25",
        top_k: int = 4,
        document_ids: list[str] | None = None,
    ) -> list[dict]:
        if mode not in self.settings.retrieval_modes:
            raise RetrievalError("所选检索方式尚未配置；请先设置 Embedding 或选择 BM25")
        chunks = await asyncio.to_thread(self.store.chunks, document_ids)
        if not chunks:
            return []
        if mode == "bm25":
            ranked = await self._lexical_rank(query, chunks)
        elif mode == "vector":
            ranked = await self._dense_rank(query, chunks)
        else:
            lexical = (await self._lexical_rank(query, chunks))[:40]
            dense = (await self._dense_rank(query, chunks))[:40]
            fusion: dict[str, float] = {}
            by_id = {}
            # Weighted reciprocal rank fusion. Semantic embeddings capture meaning,
            # including cross-lingual and synonym matches, so they get more weight;
            # lexical BM25 contributes exact-term hits. A smaller RRF constant makes
            # top ranks more discriminative than the flat k=60 default. This keeps a
            # dedicated cross-lingual match from being drowned out by many mid-rank
            # lexical matches, while BM25-only exact terms still surface.
            for listing, weight in ((lexical, 1.0), (dense, 2.0)):
                for rank, (chunk, _) in enumerate(listing, start=1):
                    fusion[chunk["id"]] = fusion.get(chunk["id"], 0) + weight / (20 + rank)
                    by_id[chunk["id"]] = chunk
            ranked = sorted(
                [(by_id[key], score) for key, score in fusion.items()],
                key=lambda pair: (-pair[1], pair[0]["id"]),
            )
        candidates = [{**chunk, "score": round(score, 6)} for chunk, score in ranked]
        if not candidates:
            return []
        pool = candidates[: max(top_k, self.settings.rerank_top_n)]
        return await asyncio.to_thread(self.reranker.rerank, query, pool, top_k)
