"""Chinese-friendly BM25, real LangChain embeddings, and reciprocal rank fusion.

BM25 term counts are computed once at import time and stored with each chunk. Each
process keeps an in-memory snapshot of all chunks and their term counts, rebuilt only
when the store's index version changes (any upload, deletion or re-index, from any
process). Dense vectors are cached in memory as unit-length rows, so a warm query
neither re-tokenizes the library nor re-reads vectors from SQLite.

Vectors are kept per embedding fingerprint (provider, endpoint, model), in SQLite and in
memory alike. Besides the server's own embedder a request may bring an EmbeddingChoice,
a visitor's key for a model of the fixed allowlist; the allowlist bounds how many such
indexes can exist next to the server's (two today).

The dense ranking is still exact cosine over every candidate, not an approximate index;
swap this adapter for a vector database when the library outgrows a single machine.
"""

import asyncio
import math
import threading
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings

from app.answer_models import visitor_failure_kind
from app.config import Settings
from app.embedding_models import EmbeddingChoice, embedding_failure
from app.ingest import search_text
from app.rerank import RerankBusy, RerankError, RerankTimeout, create_reranker
from app.store import KnowledgeStore
from app.tokenize import chunk_terms, tokenize

if TYPE_CHECKING:
    from app.schemas import VisitorEmbedding

# Chunks sent to the embedding service per call; each finished batch is stored at once.
EMBED_BATCH = 32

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


class EmbeddingUnavailable(RetrievalError):
    """Vector or hybrid retrieval was asked for and no embedder serves this request."""

    status_code = 400


class VisitorEmbeddingRefused(RetrievalError):
    """This instance does not let visitors bring an embedding key."""

    status_code = 403


class VisitorEmbeddingError(RetrievalError):
    """Embedding with a visitor's key failed; carries only a fixed, key-free message."""

    def __init__(self, kind: str, choice: EmbeddingChoice, done: int = 0, total: int = 0):
        self.kind = kind
        self.status_code, message = embedding_failure(kind, choice, done, total)
        super().__init__(message)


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


def resolve_embedding(
    settings: Settings, visitor: "VisitorEmbedding | None", mode: str
) -> EmbeddingChoice | None:
    """The embedder for one request, decided once from what the request carries.

    Returns None for the server's own embedder (or none at all with bm25). The result is
    the `embedding` argument of Retriever.search for every search of that request.
    """
    if visitor is not None and not settings.visitor_embeddings_allowed:
        raise VisitorEmbeddingRefused(
            "此实例未开启“用我的 API Key 生成向量”；请把「向量模型」改为“不使用”或“服务器向量模型”"
        )
    if mode == "bm25":
        return None
    if visitor is None:
        if mode not in settings.retrieval_modes:
            raise EmbeddingUnavailable(
                "当前不能使用该检索方式；请改用关键词检索，或先在「向量模型」中选择一个向量模型"
            )
        return None
    return EmbeddingChoice.for_request(settings, visitor.provider, visitor.model, visitor.api_key)


def build_visitor_embeddings(settings: Settings, choice: EmbeddingChoice) -> Embeddings:
    """An embedder for one request with the visitor's key; the object is never cached.

    Endpoint and key are passed explicitly, so OPENAI_BASE_URL, OPENAI_API_KEY or the
    server's own EMBEDDING_BASE_URL can never replace them. No dimensions or other
    options: the model's defaults are part of the cache identity.
    """
    return OpenAIEmbeddings(
        model=choice.model,
        api_key=choice.api_key,
        base_url=choice.base_url,
        check_embedding_ctx_length=False,
        request_timeout=settings.model_timeout,
        max_retries=1,
    )


def create_embeddings(settings: Settings) -> Embeddings:
    if settings.embedding_provider == "openai":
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
    raise RetrievalError(
        "服务器尚未配置向量模型；请改用关键词检索，或在「向量模型」中选择一个向量模型"
    )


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


@dataclass
class _VectorIndex:
    """Unit-length float32 vectors of one embedding fingerprint."""

    fingerprint: str
    vectors: dict[str, np.ndarray] = field(default_factory=dict)
    dimensions: int | None = None
    matrix: tuple[int, np.ndarray] | None = None  # (index version, rows of entries)
    # Held only while computing missing document vectors, never for ordinary queries.
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def remember(self, chunk_id: str, vector: list[float]) -> None:
        unit = _unit(vector)
        self.vectors[chunk_id] = unit
        self.dimensions = len(unit)

    def reset(self) -> None:
        self.vectors, self.dimensions, self.matrix = {}, None, None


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
        # One index per fingerprint: the server's embedder plus each allowlisted visitor
        # model that has been used. Each holds at most chunks x dimensions float32 values.
        self._indexes: dict[str, _VectorIndex] = {}
        self._pruned_version: int | None = None

    def _index(self, embedding: EmbeddingChoice | None = None) -> _VectorIndex:
        fingerprint = (
            self.settings.embedding_fingerprint if embedding is None else embedding.fingerprint
        )
        index = self._indexes.get(fingerprint)
        if index is None:
            index = self._indexes[fingerprint] = _VectorIndex(fingerprint)
        return index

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
            for index in self._indexes.values():
                index.vectors = {key: value for key, value in index.vectors.items() if key in live}
            self._pruned_version = snapshot.version
        return snapshot

    @staticmethod
    def _scoped(
        snapshot: _Snapshot, document_ids: list[str] | None
    ) -> tuple[list[Entry], list[int] | None]:
        if document_ids is None:  # an empty list is an empty scope, not the whole library
            return snapshot.entries, None
        wanted = set(document_ids)
        indices = [
            position
            for position, (chunk, _, _) in enumerate(snapshot.entries)
            if chunk["document_id"] in wanted
        ]
        return [snapshot.entries[position] for position in indices], indices

    async def ensure_vectors(self, chunks: list[dict], dimensions: int | None = None) -> None:
        """Give every chunk a vector of the server's embedder, embedding only the missing ones."""
        index = self._index()
        if all(chunk["id"] in index.vectors for chunk in chunks):
            return
        if self.embeddings is None:
            self.embeddings = create_embeddings(self.settings)
        await self._fill(index, self.embeddings, chunks, dimensions)

    async def _fill(
        self, index: _VectorIndex, embedder: Embeddings, chunks: list[dict], dimensions: int | None
    ) -> None:
        if all(chunk["id"] in index.vectors for chunk in chunks):
            return
        # Serialized per fingerprint so parallel searches never pay twice to embed the
        # same chunks; another model's index is not held up.
        async with index.lock:
            missing = [chunk for chunk in chunks if chunk["id"] not in index.vectors]
            if not missing:
                return
            dimensions = dimensions or index.dimensions
            stored = await asyncio.to_thread(
                self.store.cached_vectors, index.fingerprint, [chunk["id"] for chunk in missing]
            )
            for key, value in stored.items():
                if valid_vector(value, dimensions):
                    index.remember(key, value)
                    dimensions = index.dimensions
            missing = [chunk for chunk in missing if chunk["id"] not in index.vectors]
            for start in range(0, len(missing), EMBED_BATCH):
                batch = missing[start : start + EMBED_BATCH]
                # Embed the heading path with the text, as BM25 does; citations show text only.
                values = await embedder.aembed_documents(
                    [search_text(chunk.get("section", ""), chunk["text"]) for chunk in batch]
                )
                expected = dimensions or (len(values[0]) if values else None)
                if len(values) != len(batch) or not all(
                    valid_vector(value, expected) for value in values
                ):
                    raise RetrievalError("向量模型服务返回的向量数量或维度不一致")
                entries = {chunk["id"]: value for chunk, value in zip(batch, values, strict=True)}
                # Stored batch by batch: a later failure or timeout keeps what is done.
                await asyncio.to_thread(self.store.cache_vectors, index.fingerprint, entries)
                for key, value in entries.items():
                    index.remember(key, value)
                dimensions = expected

    async def embed_document(self, document_id: str) -> None:
        """Pre-compute vectors for a freshly imported document so its first search is fast.

        Always with the server's embedder: a visitor's key is never used outside the
        request that carried it.
        """
        snapshot = await self._latest()
        entries, _ = self._scoped(snapshot, [document_id])
        await self.ensure_vectors([chunk for chunk, _, _ in entries])

    def _rows(
        self,
        index: _VectorIndex,
        snapshot: _Snapshot,
        chunks: list[dict],
        indices: list[int] | None,
    ) -> tuple[list[dict], np.ndarray]:
        """Unit vectors for `chunks`, from the cached matrix when it matches this snapshot.

        Returns the chunks actually scored: one deleted while this search awaited the
        embedding service has no vector any more and is simply left out.
        """
        matrix = index.matrix
        if matrix is None or matrix[0] != snapshot.version:
            matrix = None
            ids = [chunk["id"] for chunk, _, _ in snapshot.entries]
            if snapshot is self._snapshot and ids and all(key in index.vectors for key in ids):
                full = np.vstack([index.vectors[key] for key in ids])
                # Point the per-chunk cache at the matrix rows so vectors are stored once.
                index.vectors.update({key: full[row] for row, key in enumerate(ids)})
                index.matrix = matrix = (snapshot.version, full)
        if matrix is not None:
            return chunks, (matrix[1] if indices is None else matrix[1][indices])
        present = [chunk for chunk in chunks if chunk["id"] in index.vectors]
        if not present:
            return [], np.empty((0, index.dimensions or 1), dtype=np.float32)
        return present, np.vstack([index.vectors[chunk["id"]] for chunk in present])

    @staticmethod
    async def _query_vector(index: _VectorIndex, embedder: Embeddings, query: str) -> list[float]:
        vector = await embedder.aembed_query(query)
        if not valid_vector(vector):
            raise RetrievalError("向量模型服务返回了无效的查询向量")
        if index.dimensions not in (None, len(vector)):
            # Cached vectors no longer match the model's output; re-read or re-embed them.
            index.reset()
        return vector

    async def _embed_for_visitor(
        self, choice: EmbeddingChoice, index: _VectorIndex, query: str, chunks: list[dict]
    ) -> list[float]:
        """The query vector, after embedding what the scope still lacks with the visitor's key.

        Missing document vectors are computed only until the request's embedding deadline;
        the query itself is one short call and is not held to it.
        """
        embedder = build_visitor_embeddings(self.settings, choice)
        budget = asyncio.timeout(choice.remaining())
        try:
            vector = await self._query_vector(index, embedder, query)
            if any(chunk["id"] not in index.vectors for chunk in chunks):
                async with budget:
                    await self._fill(index, embedder, chunks, len(vector))
            return vector
        except RetrievalError:
            raise
        except Exception as exc:
            # Provider errors can quote the key back; keep only the failure class.
            kind = "budget" if budget.expired() else visitor_failure_kind(exc)
        done = sum(1 for chunk in chunks if chunk["id"] in index.vectors)
        # Raised outside the handler so the provider's exception is not even chained.
        raise VisitorEmbeddingError(kind, choice, done, len(chunks))

    async def _dense_rank(
        self,
        query: str,
        snapshot: _Snapshot,
        entries: list[Entry],
        indices: list[int] | None,
        embedding: EmbeddingChoice | None,
    ) -> list[tuple[dict, float]]:
        if not entries:
            return []
        index = self._index(embedding)
        chunks = [chunk for chunk, _, _ in entries]
        if embedding is not None:
            vector = await self._embed_for_visitor(embedding, index, query, chunks)
        else:
            if self.embeddings is None:
                self.embeddings = create_embeddings(self.settings)
            vector = await self._query_vector(index, self.embeddings, query)
            await self.ensure_vectors(chunks, len(vector))
        chunks, rows = self._rows(index, snapshot, chunks, indices)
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
        embedding: EmbeddingChoice | None = None,
    ) -> list[dict]:
        """Rank chunks for `query`.

        `embedding` is the request's embedder as returned by resolve_embedding: None for
        the server's own, or a visitor's choice. It only matters for vector and hybrid.
        """
        if mode not in ("bm25", "vector", "hybrid") or (
            embedding is None and mode not in self.settings.retrieval_modes
        ):
            raise EmbeddingUnavailable(
                "所选检索方式需要向量模型；请先选择向量模型，或改用关键词检索"
            )
        snapshot = await self._latest()
        entries, indices = self._scoped(snapshot, document_ids)
        if not entries:
            return []
        if mode == "bm25":
            ranked = await asyncio.to_thread(_bm25, query, entries)
        elif mode == "vector":
            ranked = await self._dense_rank(query, snapshot, entries, indices, embedding)
        else:
            lexical = (await asyncio.to_thread(_bm25, query, entries))[:40]
            dense = (await self._dense_rank(query, snapshot, entries, indices, embedding))[:40]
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
