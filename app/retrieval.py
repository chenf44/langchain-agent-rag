"""Chinese-friendly BM25, real LangChain embeddings, and reciprocal rank fusion.

BM25 term counts are computed once at import time and stored with each chunk. Each
process keeps an in-memory snapshot of all chunks and their term counts, rebuilt only
when the store's index version changes (any upload, deletion or re-index, from any
process). Dense vectors are cached in memory as unit-length rows, so a warm query
neither re-tokenizes the library nor re-reads vectors from SQLite.

The dense ranking is still exact cosine over every candidate, not an approximate index;
swap this adapter for a vector database when the library outgrows a single machine.
"""

import asyncio
import math
import threading
from collections import Counter
from dataclasses import dataclass

import numpy as np
from langchain_core.embeddings import Embeddings

from app.config import Settings
from app.ingest import search_text
from app.rerank import RerankBusy, RerankError, RerankTimeout, create_reranker
from app.store import KnowledgeStore
from app.tokenize import chunk_terms, tokenize

# (chunk, term counts, total term count)
Entry = tuple[dict, dict[str, int], int]


class RetrievalError(RuntimeError):
    """A retriever could not serve the request; never silently downgrade it."""

    status_code = 502  # what the API answers with


class RetrievalBusy(RetrievalError):
    """A bounded stage has no free seat."""

    status_code = 429


class RetrievalTimeout(RetrievalError):
    """A bounded stage missed its deadline."""

    status_code = 504


def _bm25(query: str, entries: list[Entry]) -> list[tuple[dict, float]]:
    queries = set(tokenize(query))
    if not queries or not entries:
        return []
    avg_length = sum(length for _, _, length in entries) / len(entries) or 1.0
    document_frequency = Counter(
        token for _, counts, _ in entries for token in queries if token in counts
    )
    total = len(entries)
    ranked = []
    for chunk, counts, length in entries:
        score = 0.0
        for token in queries:
            frequency = counts.get(token, 0)
            if not frequency:
                continue
            idf = math.log(
                1 + (total - document_frequency[token] + 0.5) / (document_frequency[token] + 0.5)
            )
            denominator = frequency + 1.5 * (1 - 0.75 + 0.75 * length / avg_length)
            score += idf * frequency * 2.5 / denominator
        if score > 0:
            ranked.append((chunk, score))
    return sorted(ranked, key=lambda pair: (-pair[1], pair[0]["id"]))


def bm25_rank(query: str, chunks: list[dict]) -> list[tuple[dict, float]]:
    """Rank chunks by tokenizing them now. Reference implementation for tests and tools."""
    entries = []
    for chunk in chunks:
        counts = chunk_terms(
            chunk["title"], chunk["name"], search_text(chunk.get("section", ""), chunk["text"])
        )
        entries.append((chunk, counts, sum(counts.values())))
    return _bm25(query, entries)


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


def _unit(vector: list[float]) -> np.ndarray:
    array = np.asarray(vector, dtype=np.float32)
    return array / np.linalg.norm(array)


@dataclass(frozen=True)
class _Snapshot:
    version: int
    entries: list[Entry]


class Retriever:
    def __init__(
        self, store: KnowledgeStore, settings: Settings, embeddings: Embeddings | None = None
    ):
        self.store = store
        self.settings = settings
        self.embeddings = embeddings
        self.reranker = create_reranker(settings)
        self._snapshot: _Snapshot | None = None
        self._snapshot_lock = threading.Lock()
        # Unit-length float32 vectors for this process's embedding fingerprint.
        self._vectors: dict[str, np.ndarray] = {}
        self._dimensions: int | None = None
        self._matrix: tuple[int, np.ndarray] | None = None  # (index version, rows of entries)
        self._pruned_version: int | None = None
        # Held only while computing missing document vectors, never for ordinary queries.
        self._embed_lock = asyncio.Lock()

    def _current(self) -> _Snapshot:
        version = self.store.index_version()
        snapshot = self._snapshot
        if snapshot is not None and snapshot.version == version:
            return snapshot
        with self._snapshot_lock:  # concurrent searches wait for one rebuild, not one each
            snapshot = self._snapshot
            if snapshot is not None and snapshot.version == version:
                return snapshot
            # Label with the version read *before* loading: a write in between only causes
            # one extra rebuild later, never a stale snapshot under a newer version.
            entries = [
                (chunk, terms, sum(terms.values())) for chunk, terms in self.store.indexed_chunks()
            ]
            self._snapshot = _Snapshot(version, entries)
            return self._snapshot

    async def _latest(self) -> _Snapshot:
        snapshot = await asyncio.to_thread(self._current)
        # Vector caches are only touched on the event loop thread, so no locking is needed.
        if snapshot is self._snapshot and self._pruned_version != snapshot.version:
            live = {chunk["id"] for chunk, _, _ in snapshot.entries}
            self._vectors = {key: value for key, value in self._vectors.items() if key in live}
            self._pruned_version = snapshot.version
        return snapshot

    @staticmethod
    def _scoped(
        snapshot: _Snapshot, document_ids: list[str] | None
    ) -> tuple[list[Entry], list[int] | None]:
        if not document_ids:
            return snapshot.entries, None
        wanted = set(document_ids)
        indices = [
            position
            for position, (chunk, _, _) in enumerate(snapshot.entries)
            if chunk["document_id"] in wanted
        ]
        return [snapshot.entries[position] for position in indices], indices

    def _remember(self, chunk_id: str, vector: list[float]) -> None:
        unit = _unit(vector)
        self._vectors[chunk_id] = unit
        self._dimensions = len(unit)

    async def ensure_vectors(self, chunks: list[dict], dimensions: int | None = None) -> None:
        """Make sure every chunk has a cached vector, embedding only the missing ones."""
        if all(chunk["id"] in self._vectors for chunk in chunks):
            return
        if self.embeddings is None:
            self.embeddings = create_embeddings(self.settings)
        # Serialized so parallel searches never pay twice to embed the same chunks.
        async with self._embed_lock:
            missing = [chunk for chunk in chunks if chunk["id"] not in self._vectors]
            if not missing:
                return
            fingerprint = self.settings.embedding_fingerprint
            dimensions = dimensions or self._dimensions
            stored = await asyncio.to_thread(
                self.store.cached_vectors, fingerprint, [chunk["id"] for chunk in missing]
            )
            for key, value in stored.items():
                if valid_vector(value, dimensions):
                    self._remember(key, value)
                    dimensions = self._dimensions
            missing = [chunk for chunk in missing if chunk["id"] not in self._vectors]
            for start in range(0, len(missing), 32):
                batch = missing[start : start + 32]
                # Embed the heading path with the text, as BM25 does; citations show text only.
                values = await self.embeddings.aembed_documents(
                    [search_text(chunk.get("section", ""), chunk["text"]) for chunk in batch]
                )
                expected = dimensions or (len(values[0]) if values else None)
                if len(values) != len(batch) or not all(
                    valid_vector(value, expected) for value in values
                ):
                    raise RetrievalError("Embedding 服务返回的向量数量或维度不一致")
                entries = {chunk["id"]: value for chunk, value in zip(batch, values, strict=True)}
                await asyncio.to_thread(self.store.cache_vectors, fingerprint, entries)
                for key, value in entries.items():
                    self._remember(key, value)
                dimensions = expected

    async def embed_document(self, document_id: str) -> None:
        """Pre-compute vectors for a freshly imported document so its first search is fast."""
        snapshot = await self._latest()
        entries, _ = self._scoped(snapshot, [document_id])
        await self.ensure_vectors([chunk for chunk, _, _ in entries])

    def _rows(
        self, snapshot: _Snapshot, chunks: list[dict], indices: list[int] | None
    ) -> tuple[list[dict], np.ndarray]:
        """Unit vectors for `chunks`, from the cached matrix when it matches this snapshot.

        Returns the chunks actually scored: one deleted while this search awaited the
        embedding service has no vector any more and is simply left out.
        """
        matrix = self._matrix
        if matrix is None or matrix[0] != snapshot.version:
            matrix = None
            ids = [chunk["id"] for chunk, _, _ in snapshot.entries]
            if snapshot is self._snapshot and ids and all(key in self._vectors for key in ids):
                full = np.vstack([self._vectors[key] for key in ids])
                # Point the per-chunk cache at the matrix rows so vectors are stored once.
                self._vectors.update({key: full[row] for row, key in enumerate(ids)})
                self._matrix = matrix = (snapshot.version, full)
        if matrix is not None:
            return chunks, (matrix[1] if indices is None else matrix[1][indices])
        present = [chunk for chunk in chunks if chunk["id"] in self._vectors]
        if not present:
            return [], np.empty((0, self._dimensions or 1), dtype=np.float32)
        return present, np.vstack([self._vectors[chunk["id"]] for chunk in present])

    async def _dense_rank(
        self, query: str, snapshot: _Snapshot, entries: list[Entry], indices: list[int] | None
    ) -> list[tuple[dict, float]]:
        if not entries:
            return []
        if self.embeddings is None:
            self.embeddings = create_embeddings(self.settings)
        vector = await self.embeddings.aembed_query(query)
        if not valid_vector(vector):
            raise RetrievalError("Embedding 服务返回了无效的查询向量")
        if self._dimensions not in (None, len(vector)):
            # Cached vectors no longer match the model's output; re-read or re-embed them.
            self._vectors, self._dimensions, self._matrix = {}, None, None
        await self.ensure_vectors([chunk for chunk, _, _ in entries], len(vector))
        chunks, rows = self._rows(snapshot, [chunk for chunk, _, _ in entries], indices)
        scores = rows @ _unit(vector)
        return sorted(
            [
                (chunk, float(score))
                for chunk, score in zip(chunks, scores, strict=True)
                if score >= self.settings.vector_min_score
            ],
            key=lambda pair: (-pair[1], pair[0]["id"]),
        )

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
        snapshot = await self._latest()
        entries, indices = self._scoped(snapshot, document_ids)
        if not entries:
            return []
        if mode == "bm25":
            ranked = await asyncio.to_thread(_bm25, query, entries)
        elif mode == "vector":
            ranked = await self._dense_rank(query, snapshot, entries, indices)
        else:
            lexical = (await asyncio.to_thread(_bm25, query, entries))[:40]
            dense = (await self._dense_rank(query, snapshot, entries, indices))[:40]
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
        return await self._rerank(query, pool, top_k)

    async def _rerank(self, query: str, pool: list[dict], top_k: int) -> list[dict]:
        # A failed, saturated or late rerank fails the search. Returning the un-reranked
        # order instead would be exactly the silent downgrade RetrievalError rules out.
        bounded = getattr(self.reranker, "arerank", None)
        try:
            if bounded is not None:
                return await bounded(query, pool, top_k)
            # none / coverage are short and pure Python; a plain thread hop is enough.
            return await asyncio.to_thread(self.reranker.rerank, query, pool, top_k)
        except RerankBusy as exc:
            raise RetrievalBusy(str(exc)) from exc
        except RerankTimeout as exc:
            raise RetrievalTimeout(str(exc)) from exc
        except RerankError as exc:
            raise RetrievalError(str(exc)) from exc
