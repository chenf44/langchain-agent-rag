import asyncio
from concurrent.futures import ThreadPoolExecutor

import pytest
from langchain_core.embeddings import Embeddings
from pydantic import ValidationError

from app.config import Settings
from app.ingest import DocumentError, parse_document
from app.main import seed_samples
from app.retrieval import RetrievalError, Retriever
from app.store import KnowledgeStore
from app.tokenize import tokenize


class CountingEmbeddings(Embeddings):
    """Deterministic test double; not used by the actual application's demo mode."""

    def __init__(self):
        self.document_count = 0

    def embed_documents(self, texts):
        self.document_count += len(texts)
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        return [1.0, 0.05] if "苹果" in text or "水果" in text else [0.05, 1.0]


def add(store, settings, name, text):
    return store.add_document(parse_document(name, text.encode(), settings))[0]


def test_chinese_tokenizer_segments_words():
    # jieba keeps multi-char words whole (unlike character bigrams) and keeps
    # ASCII identifiers verbatim for exact matching.
    assert tokenize("记忆用于上下文保持") == ["记忆", "用于", "上下文", "保持"]
    tokens = tokenize("混合检索 BM25 create_agent")
    assert "混合" in tokens and "检索" in tokens
    assert "bm25" in tokens and "create_agent" in tokens
    assert "上下文" in tokenize("记住上下文")  # not split into 上下 / 下文
    assert tokenize("什么") == []  # stopwords dropped


def test_vector_cache_and_hybrid(settings):
    store = KnowledgeStore(settings.data_dir)
    vector_settings = settings.model_copy(update={"embedding_provider": "ollama"})
    apple = add(store, settings, "fruit.md", "# 苹果\n苹果是一种水果。")
    add(store, settings, "server.md", "# 服务器\n服务器设置和工作进程。")
    embeddings = CountingEmbeddings()
    retriever = Retriever(store, vector_settings, embeddings)

    async def run():
        result = await retriever.search("水果", mode="vector")
        assert result[0]["document_id"] == apple["id"]
        assert embeddings.document_count == 2
        await retriever.search("水果", mode="vector")
        assert embeddings.document_count == 2
        assert len(store.cached_vectors(vector_settings.embedding_fingerprint)) == 2
        hybrid = await retriever.search("苹果", mode="hybrid")
        assert hybrid[0]["document_id"] == apple["id"]
        assert 0 < hybrid[0]["score"] < 1
        scoped = await retriever.search("水果", mode="vector", document_ids=[apple["id"]])
        assert len(scoped) == 1
        changed = vector_settings.model_copy(update={"ollama_embedding_model": "another-model"})
        await Retriever(store, changed, embeddings).search("水果", mode="vector")
        assert embeddings.document_count == 4
        store.delete_document(apple["id"])
        assert len(store.cached_vectors(vector_settings.embedding_fingerprint)) == 1

    asyncio.run(run())


def test_bad_vectors_do_not_get_cached(settings):
    class Broken(CountingEmbeddings):
        def embed_documents(self, texts):
            return [[float("nan")]] * len(texts)

    store = KnowledgeStore(settings.data_dir)
    add(store, settings, "test.md", "# 苹果\n水果")
    retriever = Retriever(
        store, settings.model_copy(update={"embedding_provider": "ollama"}), Broken()
    )
    with pytest.raises(RetrievalError):
        asyncio.run(retriever.search("苹果", mode="vector"))
    assert store.cached_vectors(retriever.settings.embedding_fingerprint) == {}


def test_concurrent_import_is_atomic(settings):
    store = KnowledgeStore(settings.data_dir)
    doc = parse_document("same.md", b"# Same\nConcurrent duplicate content", settings)
    with ThreadPoolExecutor(max_workers=4) as pool:
        outcomes = list(pool.map(lambda _: store.add_document(doc), range(8)))
    assert sum(not duplicate for _, duplicate in outcomes) == 1
    assert store.stats()["documents"] == 1


def test_empty_and_capacity_limits(settings):
    store = KnowledgeStore(settings.data_dir, max_documents=1)
    assert asyncio.run(Retriever(store, settings).search("anything")) == []
    add(store, settings, "first.md", "first text")
    with pytest.raises(DocumentError, match="容量"):
        add(store, settings, "second.md", "second text")


@pytest.mark.parametrize(
    "question,expected",
    [
        ("切块过小为什么会丢失条件？重叠有什么代价？", "01-rag-basics.md"),
        ("Agentic RAG 与普通 RAG 有何区别？工具循环何时停止？", "02-agentic-rag.md"),
        ("create_agent、@tool 和工具允许列表如何配合？", "03-langchain-tools.md"),
        ("BM25 与向量如何用 RRF 融合？", "04-retrieval.md"),
        ("deepseek-flash 聊天模型与嵌入模型有什么区别？密钥应放在哪里？", "05-deepseek-setup.md"),
        ("引用 S1 能证明回答正确吗？如何测试提示注入？", "06-evaluation-security.md"),
    ],
)
def test_sample_retrieval_recall(settings, question, expected):
    store = KnowledgeStore(settings.data_dir)
    seed_samples(store, settings)
    results = asyncio.run(Retriever(store, settings).search(question, top_k=4))
    assert expected in {result["name"] for result in results}


def test_config_rejects_bad_or_insecure_endpoints(settings):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, deepseek_base_url="http://unsafe.example", deepseek_api_key="")
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None, deepseek_base_url="https://user:secret@api.example", deepseek_api_key=""
        )
    with pytest.raises(ValidationError):
        Settings(_env_file=None, embedding_provider="openai", embedding_api_key="")
    assert settings.model_configured is False
