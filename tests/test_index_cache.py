"""The in-memory search index: same rankings as before, rebuilt only when chunks change."""

import asyncio
import time

import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings

from app.ingest import parse_document
from app.main import create_app, seed_samples
from app.reindex import reindex_document
from app.retrieval import Retriever, bm25_rank
from app.store import KnowledgeStore


class KeywordEmbeddings(Embeddings):
    """Three axes: fruit, finance, everything else. Counts calls; can be made slow."""

    def __init__(self, query_delay: float = 0.0):
        self.document_count = 0
        self.query_count = 0
        self.query_delay = query_delay

    def _vector(self, text):
        return [
            1.0 if ("苹果" in text or "水果" in text) else 0.05,
            1.0 if ("报销" in text or "审批" in text) else 0.05,
            0.3,
        ]

    def embed_documents(self, texts):
        self.document_count += len(texts)
        return [self._vector(text) for text in texts]

    def embed_query(self, text):
        return self._vector(text)

    async def aembed_query(self, text):
        self.query_count += 1
        await asyncio.sleep(self.query_delay)
        return self._vector(text)


def add(store, settings, name, text):
    return store.add_document(parse_document(name, text.encode(), settings))[0]


@pytest.fixture
def library(settings):
    store = KnowledgeStore(settings.data_dir)
    seed_samples(store, settings)
    add(
        store,
        settings,
        "finance.md",
        "# 报销制度\n\n报销超过五千元需要财务经理审批。差旅报销按标准执行。",
    )
    add(store, settings, "fruit.md", "# 水果\n\n苹果和香蕉都是常见水果。")
    return store


@pytest.fixture
def vector_settings(settings):
    return settings.model_copy(update={"embedding_provider": "ollama", "rerank_provider": "none"})


QUERIES = [
    "RAG 如何让回答更可靠",
    "报销审批",
    "混合检索 BM25",
    "Agent 工具调用",
    "完全无关的问题 xyz",
]


@pytest.mark.parametrize("query", QUERIES)
def test_bm25_ranking_matches_the_per_query_reference(library, settings, query):
    no_rerank = settings.model_copy(update={"rerank_provider": "none", "rerank_top_n": 50})
    retriever = Retriever(library, no_rerank)
    expected = bm25_rank(query, library.chunks())
    result = asyncio.run(retriever.search(query, top_k=50))
    assert [item["id"] for item in result] == [chunk["id"] for chunk, _ in expected][:50]
    assert [item["score"] for item in result] == [round(score, 6) for _, score in expected][:50]


def test_scoped_bm25_matches_reference_over_the_same_scope(library, settings):
    no_rerank = settings.model_copy(update={"rerank_provider": "none", "rerank_top_n": 50})
    scope = [doc["id"] for doc in library.list_documents()[:3]]
    expected = bm25_rank("RAG 检索", library.chunks(scope))
    result = asyncio.run(
        Retriever(library, no_rerank).search("RAG 检索", top_k=50, document_ids=scope)
    )
    assert [item["id"] for item in result] == [chunk["id"] for chunk, _ in expected][:50]
    assert {item["document_id"] for item in result} <= set(scope)


def test_term_counts_are_stored_at_import(library):
    with library.connect() as conn:
        missing = conn.execute("SELECT COUNT(*) FROM chunks WHERE terms IS NULL").fetchone()[0]
    assert missing == 0


def test_warm_searches_do_not_reload_chunks(library, settings, monkeypatch):
    calls = []
    original = library.indexed_chunks
    monkeypatch.setattr(library, "indexed_chunks", lambda: calls.append(1) or original())
    retriever = Retriever(library, settings)

    async def run():
        for _ in range(3):
            await retriever.search("报销审批")
        assert len(calls) == 1
        add(library, settings, "new.md", "# 新制度\n\n团建预算由行政部门统一审批。")
        result = await retriever.search("团建预算")
        assert len(calls) == 2
        assert result[0]["name"] == "new.md"

    asyncio.run(run())


def test_index_follows_deletes_reindex_and_other_processes(library, settings):
    retriever = Retriever(library, settings)
    fruit = next(doc for doc in library.list_documents() if doc["name"] == "fruit.md")

    async def run():
        assert (await retriever.search("香蕉"))[0]["document_id"] == fruit["id"]
        library.delete_document(fruit["id"])
        assert await retriever.search("香蕉") == []

        # A second store object stands in for the CLI or another worker process.
        other = KnowledgeStore(settings.data_dir)
        added = add(other, settings, "policy.md", "# 考勤\n\n弹性工作制的核心时段为十点到四点。")
        assert (await retriever.search("弹性工作制"))[0]["document_id"] == added["id"]

        reindex_document(other, settings, added["id"], force=True)
        result = await retriever.search("弹性工作制")
        assert result[0]["document_id"] == added["id"]
        assert result[0]["id"] in {chunk["id"] for chunk in library.chunks([added["id"]])}

    asyncio.run(run())


def test_chunks_from_before_the_upgrade_are_backfilled_once(library, settings):
    with library.connect() as conn:
        conn.execute("UPDATE chunks SET terms=NULL")
    version = library.index_version()
    result = asyncio.run(Retriever(library, settings).search("报销审批"))
    assert result[0]["name"] == "finance.md"
    with library.connect() as conn:
        assert conn.execute("SELECT COUNT(*) FROM chunks WHERE terms IS NULL").fetchone()[0] == 0
    assert library.index_version() == version  # same content, no needless rebuilds elsewhere


def test_tokenizer_change_invalidates_stored_terms(library, settings):
    with library.connect() as conn:
        conn.execute("UPDATE meta SET value='0' WHERE key='terms_version'")
    version = library.index_version()
    reopened = KnowledgeStore(settings.data_dir)
    with reopened.connect() as conn:
        assert (
            conn.execute("SELECT COUNT(*) FROM chunks WHERE terms IS NOT NULL").fetchone()[0] == 0
        )
    assert reopened.index_version() == version + 1


def test_warm_vector_searches_use_memory_not_sqlite(library, vector_settings, monkeypatch):
    embeddings = KeywordEmbeddings()
    retriever = Retriever(library, vector_settings, embeddings)
    reads = []
    original = library.cached_vectors
    monkeypatch.setattr(
        library, "cached_vectors", lambda *a, **k: reads.append(1) or original(*a, **k)
    )

    async def run():
        first = await retriever.search("苹果", mode="vector")
        assert first[0]["name"] == "fruit.md"
        embedded, read = embeddings.document_count, len(reads)
        for query in ("水果", "报销", "苹果"):
            await retriever.search(query, mode="vector")
        assert embeddings.document_count == embedded
        assert len(reads) == read
        # A fresh process reads the stored vectors once instead of paying to embed again.
        fresh = Retriever(library, vector_settings, KeywordEmbeddings())
        await fresh.search("苹果", mode="vector")
        assert fresh.embeddings.document_count == 0

    asyncio.run(run())


def test_parallel_vector_searches_are_not_serialized(library, vector_settings):
    retriever = Retriever(library, vector_settings, KeywordEmbeddings(query_delay=0.3))

    async def run():
        await retriever.search("苹果", mode="vector")  # warm: every chunk has a vector
        start = time.perf_counter()
        await asyncio.gather(
            *(retriever.search(q, mode="hybrid") for q in ("苹果", "报销", "RAG", "Agent"))
        )
        # Four 0.3 s query embeddings overlap; one at a time would take 1.2 s.
        assert time.perf_counter() - start < 0.9

    asyncio.run(run())


def test_document_deleted_during_a_search_does_not_break_it(library, vector_settings):
    retriever = Retriever(library, vector_settings, KeywordEmbeddings())
    fruit = next(doc for doc in library.list_documents() if doc["name"] == "fruit.md")

    async def run():
        await retriever.search("苹果", mode="vector")
        before = await retriever._latest()
        chunks = [chunk for chunk, _, _ in before.entries]
        library.delete_document(fruit["id"])
        await retriever._latest()  # a concurrent search notices the deletion first

        # The in-flight search still holds the matrix it started with, like the old code
        # that loaded every chunk up front: rows and chunks stay aligned.
        index = retriever._index()
        used, rows = retriever._rows(index, before, chunks, None)
        assert len(used) == len(rows) == len(chunks)

        # Without that matrix, the deleted chunk's vector is gone: it is skipped, not a KeyError.
        index.matrix = None
        used, rows = retriever._rows(index, before, chunks, None)
        assert fruit["id"] not in {chunk["document_id"] for chunk in used}
        assert len(used) == len(rows) == len(chunks) - 1

        # The next search no longer sees the document at all.
        result = await retriever.search("苹果", mode="vector")
        assert fruit["id"] not in {item["document_id"] for item in result}

    asyncio.run(run())


def test_upload_pre_embeds_new_documents_in_the_background(vector_settings):
    with TestClient(create_app(vector_settings)) as client:
        retriever = client.app.state.engine.retriever
        retriever.embeddings = KeywordEmbeddings()
        response = client.post(
            "/api/documents",
            files={"file": ("fruit.md", "# 水果\n\n苹果很甜。".encode(), "text/plain")},
        )
        assert response.status_code == 200
        chunk_ids = {
            c["id"] for c in client.app.state.store.chunks([response.json()["document"]["id"]])
        }
        stored = client.app.state.store.cached_vectors(vector_settings.embedding_fingerprint)
        assert chunk_ids <= set(stored)


def test_failed_background_embedding_does_not_fail_the_upload(vector_settings):
    class Unreachable(KeywordEmbeddings):
        async def aembed_documents(self, texts):
            raise ConnectionError("embedding service down")

    with TestClient(create_app(vector_settings)) as client:
        client.app.state.engine.retriever.embeddings = Unreachable()
        response = client.post(
            "/api/documents",
            files={"file": ("note.md", "# 笔记\n\n内容。".encode(), "text/plain")},
        )
        assert response.status_code == 200
        assert response.json()["duplicate"] is False


def test_database_created_by_v0_3_0_is_migrated(settings):
    """Schema exactly as v0.3.0 created it: no chunks.terms column and no meta table."""
    import sqlite3

    settings.data_dir.mkdir(parents=True)
    with sqlite3.connect(settings.data_dir / "knowledge.sqlite3") as conn:
        conn.executescript("""
            CREATE TABLE documents (
                id TEXT PRIMARY KEY, digest TEXT NOT NULL UNIQUE, name TEXT NOT NULL,
                title TEXT NOT NULL, type TEXT NOT NULL, size INTEGER NOT NULL,
                created_at TEXT NOT NULL, is_sample INTEGER NOT NULL DEFAULT 0,
                metadata TEXT NOT NULL DEFAULT '{}', content TEXT NOT NULL DEFAULT '');
            CREATE TABLE chunks (
                id TEXT PRIMARY KEY,
                document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                position INTEGER NOT NULL, text TEXT NOT NULL, page INTEGER,
                UNIQUE(document_id, position));
            CREATE TABLE embeddings (
                chunk_id TEXT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
                fingerprint TEXT NOT NULL, vector TEXT NOT NULL,
                PRIMARY KEY(chunk_id, fingerprint));
            INSERT INTO documents VALUES ('d1', 'x', 'old.md', '旧制度', 'md', 1,
                '2026-01-01T00:00:00+00:00', 0, '{}', '');
            INSERT INTO chunks VALUES ('c1', 'd1', 0, '加班需要提前一天由部门主管审批。', NULL);
        """)
    store = KnowledgeStore(settings.data_dir)
    result = asyncio.run(Retriever(store, settings).search("加班审批"))
    assert [item["id"] for item in result] == ["c1"]
    added = add(store, settings, "new.md", "# 新\n\n周末加班需要填写申请单。")
    assert {
        item["document_id"] for item in asyncio.run(Retriever(store, settings).search("加班"))
    } == {
        "d1",
        added["id"],
    }
