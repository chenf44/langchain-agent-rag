"""A visitor's own embedding key: per request, fixed endpoint, vectors cached per model."""

import asyncio
import json
import logging
from dataclasses import dataclass

import httpx
import httpx2
import pytest
from fastapi.testclient import TestClient
from langchain_anthropic import ChatAnthropic
from langchain_deepseek import ChatDeepSeek
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from app.auth import AuthStore
from app.embedding_models import VISITOR_EMBEDDING_PROVIDERS, EmbeddingChoice
from app.ingest import parse_document
from app.main import create_app
from app.retrieval import RetrievalError, Retriever, VisitorEmbeddingError, resolve_embedding
from app.schemas import ChatRequest, VisitorEmbedding
from app.store import KnowledgeStore
from tests.test_engine import ScriptedToolModel
from tests.test_visitor_keys import OTHER_KEY, VISITOR_KEY, Upstream, configured

SMALL = "text-embedding-3-small"
LARGE = "text-embedding-3-large"
EMBEDDING_URL = "https://api.openai.com/v1/embeddings"
FINGERPRINT = "openai:https://api.openai.com/v1:" + SMALL
LARGE_FINGERPRINT = "openai:https://api.openai.com/v1:" + LARGE
SERVER_EMBEDDING_KEY = "sk-server-embedding-0000111122223333"
QUESTION = "苹果是水果吗"


def fake_vector(text: str, model: str) -> list[float]:
    """Keyword axes; the two models differ in dimension, like the real ones."""
    axes = [
        1.0 if ("苹果" in text or "水果" in text) else 0.05,
        1.0 if ("报销" in text or "审批" in text) else 0.05,
        1.0 if "RAG" in text else 0.05,
        0.3,
    ]
    return axes + ([0.1, 0.1] if model == LARGE else [])


@dataclass
class EmbeddingCall:
    url: str
    key: str
    model: str
    inputs: list[str]


class EmbeddingUpstream(Upstream):
    """The chat fake of test_visitor_keys plus an embeddings endpoint on any host."""

    def __init__(self):
        super().__init__()
        self.embeddings: list[EmbeddingCall] = []
        self.embed_failure = None  # an HTTP status, or an exception to raise
        self.embed_fail_from = None  # fail from this embeddings call on (1-based)
        self.embed_delay = 0.0

    def embedded_documents(self, *questions: str) -> list[str]:
        questions = questions or (QUESTION,)
        return [text for call in self.embeddings for text in call.inputs if text not in questions]

    async def reply(self, request, library) -> tuple:
        if not request.url.path.endswith("/embeddings"):
            return await super().reply(request, library)
        body = json.loads(request.content)
        key = request.headers["authorization"].removeprefix("Bearer ")
        self.embeddings.append(EmbeddingCall(str(request.url), key, body["model"], body["input"]))
        if self.embed_delay:
            await asyncio.sleep(self.embed_delay)
        failing = self.embed_failure is not None and (
            self.embed_fail_from is None or len(self.embeddings) >= self.embed_fail_from
        )
        if failing and isinstance(self.embed_failure, Exception):
            raise self.embed_failure
        if failing:
            # A hostile or careless upstream that echoes the credential in its error body.
            error = {"message": f"secret-upstream-error for key {key}", "type": "x", "code": "x"}
            return self.embed_failure, {"json": {"error": error}}
        data = [
            {"object": "embedding", "index": index, "embedding": fake_vector(text, body["model"])}
            for index, text in enumerate(body["input"])
        ]
        usage = {"prompt_tokens": 1, "total_tokens": 1}
        return 200, {
            "json": {"object": "list", "data": data, "model": body["model"], "usage": usage}
        }


@pytest.fixture
def upstream(monkeypatch):
    upstream = EmbeddingUpstream()
    client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    client2 = httpx2.AsyncClient(transport=httpx2.MockTransport(upstream.anthropic))
    built, embedders = [], []

    def factory(cls, record, http_client=client):
        def build(**kwargs):
            record.append(kwargs)
            kwargs["max_retries"] = 0
            return cls(**kwargs, http_async_client=http_client)

        return build

    monkeypatch.setattr("app.engine.ChatOpenAI", factory(ChatOpenAI, built))
    monkeypatch.setattr("app.engine.ChatDeepSeek", factory(ChatDeepSeek, built))
    monkeypatch.setattr("app.engine.ChatAnthropic", factory(ChatAnthropic, built, client2))
    monkeypatch.setattr("app.retrieval.OpenAIEmbeddings", factory(OpenAIEmbeddings, embedders))
    # Neither an SDK-level endpoint override nor a key in the server's environment may
    # ever be used for a visitor's embedding request.
    monkeypatch.setenv("OPENAI_API_BASE", "https://not-authorized.example/v1")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://not-authorized.example/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-environment-key-must-not-be-used")
    upstream.built = built
    upstream.embedders = embedders
    yield upstream
    asyncio.run(client.aclose())
    asyncio.run(client2.aclose())


def add(store, settings, name, text):
    return store.add_document(parse_document(name, text.encode(), settings))[0]


def library(settings, extra: int = 0) -> KnowledgeStore:
    store = KnowledgeStore(settings.data_dir)
    add(store, settings, "fruit.md", "# 水果\n\n苹果和香蕉都是常见水果。")
    add(store, settings, "finance.md", "# 报销制度\n\n报销超过五千元需要财务经理审批。")
    add(store, settings, "rag.md", "# RAG\n\nRAG 先检索原文证据，再生成回答。")
    for number in range(extra):
        add(store, settings, f"note-{number}.md", f"# 笔记 {number}\n\n第 {number} 条会议记录。")
    return store


def visitor(key=VISITOR_KEY, model=SMALL, provider="openai", **extra) -> dict:
    return {"provider": provider, "model": model, "api_key": key, **extra}


def ask(client, mode="search", retrieval="vector", message=QUESTION, embedding=None, **extra):
    body = {"message": message, "mode": mode, "retrieval": retrieval, **extra}
    if embedding is not False:
        body["visitor_embedding"] = embedding or visitor()
    return client.post("/api/chat", json=body)


def choice(settings, key=VISITOR_KEY, model=SMALL) -> EmbeddingChoice:
    return resolve_embedding(
        settings, VisitorEmbedding(provider="openai", model=model, api_key=key), "vector"
    )


# ---- the feature -------------------------------------------------------------------


@pytest.mark.parametrize("retrieval", ["vector", "hybrid"])
def test_visitor_embedding_enables_vector_search_without_a_server_embedder(
    settings, upstream, retrieval
):
    store = library(settings)
    assert settings.embedding_provider == "none" and settings.retrieval_modes == ["bm25"]
    with TestClient(create_app(settings)) as client:
        response = ask(client, retrieval=retrieval)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["sources"][0]["name"] == "fruit.md"
    assert result["model"] is None  # search mode: no chat model
    assert any("text-embedding-3-small" in warning for warning in result["warnings"])
    assert VISITOR_KEY not in response.text
    # One query embedding and one batch with every chunk, all with the visitor's key.
    assert [len(call.inputs) for call in upstream.embeddings] == [1, 3]
    assert {call.key for call in upstream.embeddings} == {VISITOR_KEY}
    assert {call.url for call in upstream.embeddings} == {EMBEDDING_URL}
    assert {call.model for call in upstream.embeddings} == {SMALL}
    assert set(store.cached_vectors(FINGERPRINT)) == {chunk["id"] for chunk in store.chunks()}
    assert upstream.requests == []  # no chat endpoint was contacted


def test_only_the_selected_scope_is_embedded(settings, upstream):
    store = library(settings)
    fruit = next(doc for doc in store.list_documents() if doc["name"] == "fruit.md")
    with TestClient(create_app(settings)) as client:
        response = ask(client, document_ids=[fruit["id"]])
    assert response.status_code == 200
    assert len(upstream.embedded_documents()) == 1
    assert set(store.cached_vectors(FINGERPRINT)) == {c["id"] for c in store.chunks([fruit["id"]])}


@pytest.mark.parametrize("mode", ["search", "retrieve"])
def test_only_the_filtered_scope_is_embedded_with_the_visitors_key(settings, upstream, mode):
    store = KnowledgeStore(settings.data_dir)
    fruit = add(
        store, settings, "fruit.md", "---\nkind: fruit\n---\n# 水果\n\n苹果和香蕉都是常见水果。"
    )
    add(store, settings, "apple.md", "---\nkind: device\n---\n# 苹果手机\n\n苹果手机不是水果。")
    add(store, settings, "plain.md", "# 没有元数据\n\n苹果派是一种水果甜点。")
    with TestClient(create_app(settings)) as client:
        # A filter that matches nothing sends nothing to the provider, not even the question.
        empty = ask(client, mode=mode, metadata_filter={"kind": ["none"]})
        assert empty.status_code == 200 and empty.json()["scope_documents"] == 0
        assert upstream.embeddings == [] and upstream.embedders == []

        response = ask(client, mode=mode, metadata_filter={"kind": ["fruit"]})
    assert response.status_code == 200, response.text
    assert {source["document_id"] for source in response.json()["sources"]} == {fruit["id"]}
    # The question and the one matching chunk; the other two documents were never sent.
    assert upstream.embedded_documents() == ["# 水果\n\n苹果和香蕉都是常见水果。"]
    assert all("kind" not in text for call in upstream.embeddings for text in call.inputs)
    assert set(store.cached_vectors(FINGERPRINT)) == {c["id"] for c in store.chunks([fruit["id"]])}


def test_bm25_request_never_uses_the_embedding_key(settings, upstream):
    library(settings)
    with TestClient(create_app(settings)) as client:
        response = ask(client, retrieval="bm25", message="报销审批")
    assert response.status_code == 200
    assert response.json()["sources"][0]["name"] == "finance.md"
    assert upstream.embeddings == [] and upstream.embedders == []


def test_vector_without_any_embedder_is_still_refused(settings, upstream):
    library(settings)
    with TestClient(create_app(settings)) as client:
        response = ask(client, embedding=False)
    assert response.status_code == 400
    assert "向量模型" in response.json()["detail"]
    assert upstream.embeddings == []


def test_rag_mode_embeds_with_the_visitor_choice(settings, upstream):
    library(settings)
    with TestClient(create_app(settings)) as client:
        # The answer key and the embedding key are separate fields; here they are the
        # same OpenAI key, which is what the page sends when it reuses the answer key.
        response = ask(
            client, mode="rag", visitor_key={"provider": "openai", "api_key": VISITOR_KEY}
        )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["sources"][0]["name"] == "fruit.md"
    assert "尾号 3333" in result["answer"]
    assert {call.key for call in upstream.embeddings} == {VISITOR_KEY}
    assert [str(request.url) for request in upstream.requests] == [
        "https://api.openai.com/v1/responses"
    ]
    assert VISITOR_KEY not in response.text


def test_rag_mode_may_combine_another_answer_provider_with_an_openai_embedding_key(
    settings, upstream
):
    library(settings)
    with TestClient(create_app(settings)) as client:
        response = ask(
            client, mode="rag", visitor_key={"provider": "anthropic", "api_key": OTHER_KEY}
        )
    assert response.status_code == 200, response.text
    assert "尾号 7777" in response.json()["answer"]
    # Each key went to its own provider only.
    assert {call.key for call in upstream.embeddings} == {VISITOR_KEY}
    assert upstream.keys() == [OTHER_KEY]
    assert upstream.requests[0].url.host == "api.anthropic.com"
    assert OTHER_KEY not in json.dumps([call.inputs for call in upstream.embeddings])


def test_retrieve_mode_for_the_browser_model_embeds_with_the_visitor_choice(settings, upstream):
    library(settings)
    assert settings.allow_browser_model is True
    with TestClient(create_app(settings)) as client:
        response = ask(client, mode="retrieve", retrieval="hybrid")
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["mode"] == "retrieve" and result["model"] is None
    assert result["sources"][0]["name"] == "fruit.md"
    # The passages handed to the model in the browser are the ones the dense ranking chose.
    assert result["browser_prompt"]["included_sources"][0] == "S1"
    assert "苹果和香蕉" in result["browser_prompt"]["messages"][1]["content"]
    assert [len(call.inputs) for call in upstream.embeddings] == [1, 3]
    assert {call.key for call in upstream.embeddings} == {VISITOR_KEY}
    assert upstream.requests == []  # the server called no chat model
    assert VISITOR_KEY not in response.text


def test_agent_search_tool_embeds_with_the_visitor_choice(settings, upstream, monkeypatch):
    config = configured(settings, deepseek_api_key="not-a-real-key")
    library(config)
    model = ScriptedToolModel(scenario="search")
    monkeypatch.setattr("app.engine.build_model", lambda _settings: model)
    with TestClient(create_app(config)) as client:
        response = ask(client, mode="agent", message="哪些是水果")
    assert response.status_code == 200, response.text
    result = response.json()
    assert [step["name"] for step in result["steps"]] == ["search_knowledge"]
    # The scripted model always searches for "RAG 检索"; the dense ranking decides.
    assert result["sources"][0]["name"] == "rag.md"
    assert upstream.embeddings[0].inputs == ["RAG 检索"]
    assert {call.key for call in upstream.embeddings} == {VISITOR_KEY}
    assert VISITOR_KEY not in response.text


def test_agent_limits_still_apply_with_a_visitor_embedding(settings, upstream, monkeypatch):
    config = configured(settings, deepseek_api_key="not-a-real-key")
    config.max_agent_steps = 4
    config.max_tool_calls = 1
    library(config)
    monkeypatch.setattr(
        "app.engine.build_model", lambda _settings: ScriptedToolModel(scenario="loop")
    )
    with TestClient(create_app(config)) as client:
        response = ask(client, mode="agent")
    assert response.status_code == 200
    assert "步数上限" in response.json()["answer"]
    assert len(response.json()["steps"]) == 1
    # One search: one query embedding and one document batch.
    assert len(upstream.embeddings) == 2


def test_retriever_search_takes_the_choice_as_one_value(settings, upstream):
    """The entry point another endpoint can call: resolve once, pass `embedding=`."""
    store = library(settings)
    retriever = Retriever(store, settings)

    async def run():
        resolved = choice(settings)
        result = await retriever.search(QUESTION, mode="vector", embedding=resolved)
        assert result[0]["name"] == "fruit.md"
        # BM25 ignores it; without it the server has no embedder.
        assert (await retriever.search("报销审批", embedding=resolved))[0]["name"] == "finance.md"
        with pytest.raises(RetrievalError) as refused:
            await retriever.search(QUESTION, mode="vector")
        assert refused.value.status_code == 400

    asyncio.run(run())
    request = VisitorEmbedding(provider="openai", model=SMALL, api_key=VISITOR_KEY)
    assert resolve_embedding(settings, None, "bm25") is None
    assert resolve_embedding(settings, request, "bm25") is None
    assert resolve_embedding(settings, request, "hybrid").fingerprint == FINGERPRINT


# ---- the key: fixed endpoint, never stored, logged or echoed -----------------------


def test_embedding_key_only_goes_to_the_official_endpoint(settings, upstream):
    # The operator sends the server's own embedding traffic through a private gateway.
    config = configured(
        settings,
        embedding_provider="openai",
        embedding_api_key=SERVER_EMBEDDING_KEY,
        embedding_base_url="https://gateway.internal.example/v1",
        embedding_model="internal-embedding",
        openai_base_url="https://old-proxy.example/v1",
    )
    library(config)
    with TestClient(create_app(config)) as client:
        assert ask(client).status_code == 200
        assert ask(client, embedding=visitor(model=LARGE)).status_code == 200
        # Without a visitor choice the same request uses the server's embedder and key.
        assert ask(client, embedding=False).status_code == 200
    by_key = {}
    for call in upstream.embeddings:
        by_key.setdefault(call.key, set()).add((call.url, call.model))
    assert by_key == {
        VISITOR_KEY: {(EMBEDDING_URL, SMALL), (EMBEDDING_URL, LARGE)},
        SERVER_EMBEDDING_KEY: {
            ("https://gateway.internal.example/v1/embeddings", "internal-embedding")
        },
    }
    # The embedder for a visitor is built with the constant endpoint and that key only.
    visitors = [kwargs for kwargs in upstream.embedders if kwargs["model"] != "internal-embedding"]
    assert {kwargs["base_url"] for kwargs in visitors} == {"https://api.openai.com/v1"}
    assert {kwargs["api_key"].get_secret_value() for kwargs in visitors} == {VISITOR_KEY}
    assert "dimensions" not in json.dumps([sorted(kwargs) for kwargs in visitors])


def test_embedding_key_absent_from_logs_database_and_responses(settings, upstream, caplog):
    library(settings)
    caplog.set_level(logging.DEBUG)
    texts = []
    with TestClient(create_app(settings)) as client:
        texts.append(ask(client).text)
        texts.append(ask(client, retrieval="hybrid", embedding=visitor(model=LARGE)).text)
        for failure in (401, 429, 404, 500, httpx.ReadTimeout("slow"), RuntimeError(VISITOR_KEY)):
            upstream.embed_failure = failure
            texts.append(ask(client).text)
        upstream.embed_failure = None
        # Validation failures must not echo the submitted value either.
        texts.append(ask(client, embedding=visitor(key=VISITOR_KEY + " \n")).text)
        texts.append(ask(client, embedding=visitor(model="text-embedding-ada-002")).text)
        texts.append(ask(client, embedding=visitor(base_url="https://evil.example")).text)
        texts.append(client.get("/api/status").text)
    assert len(upstream.embeddings) == 2 + 2 + 6
    joined = "\n".join(texts)
    assert VISITOR_KEY not in joined and VISITOR_KEY[-8:] not in joined
    assert "secret-upstream-error" not in joined
    logged = "\n".join([caplog.text, *(str(record.__dict__) for record in caplog.records)])
    assert VISITOR_KEY not in logged
    assert VISITOR_KEY[-8:] not in logged
    for path in settings.data_dir.rglob("*"):
        if path.is_file():
            assert VISITOR_KEY.encode() not in path.read_bytes(), path


def test_embedding_key_is_masked_in_reprs_and_dumps(settings):
    request = ChatRequest(message="RAG", retrieval="vector", visitor_embedding=visitor())
    resolved = choice(settings)
    for rendered in (
        repr(request),
        str(request),
        request.model_dump_json(),
        str(request.model_dump()),
        repr(resolved),
        str(resolved),
        str(vars(resolved)),
    ):
        assert VISITOR_KEY not in rendered
    assert request.visitor_embedding.api_key.get_secret_value() == VISITOR_KEY
    assert resolved.api_key.get_secret_value() == VISITOR_KEY
    assert VISITOR_KEY not in resolved.fingerprint


@pytest.mark.parametrize(
    "embedding",
    [
        visitor(model="text-embedding-ada-002"),
        visitor(model="internal-embedding"),
        visitor(model=""),
        visitor(model="../../v1/files"),
        visitor(model=SMALL + "\n"),
        visitor(provider="deepseek"),
        visitor(provider="anthropic"),
        visitor(provider="ollama"),
        visitor(provider="OpenAI"),
        visitor(provider="https://evil.example/v1"),
        {"provider": "openai", "api_key": VISITOR_KEY},
        {"provider": "openai", "model": SMALL},
        {"model": SMALL, "api_key": VISITOR_KEY},
        visitor(key=""),
        visitor(key="short"),
        visitor(key=VISITOR_KEY + " "),
        visitor(key=VISITOR_KEY + "\r\nX-Injected: 1"),
        visitor(key=VISITOR_KEY + "密钥"),
        visitor(key="k" * 257),
        visitor(base_url="https://evil.example/v1"),
        visitor(api_base="http://169.254.169.254/"),
        visitor(dimensions=8),
        visitor(encoding_format="float"),
        visitor(organization="org-someone-else"),
        "text-embedding-3-small",
    ],
)
def test_only_allowlisted_provider_and_model_without_options(settings, upstream, embedding):
    library(settings)
    with TestClient(create_app(settings)) as client:
        response = client.post(
            "/api/chat",
            json={"message": QUESTION, "retrieval": "vector", "visitor_embedding": embedding},
        )
    assert response.status_code == 422
    assert "visitor_embedding" in response.json()["detail"]
    assert VISITOR_KEY not in response.text
    assert "evil.example" not in response.text
    assert upstream.embeddings == [] and upstream.embedders == []


def test_allowlist_is_one_table_with_only_openai():
    assert list(VISITOR_EMBEDDING_PROVIDERS) == ["openai"]
    provider = VISITOR_EMBEDDING_PROVIDERS["openai"]
    assert provider.base_url == "https://api.openai.com/v1"
    assert provider.models == (SMALL, LARGE)


# ---- the switch ----------------------------------------------------------------------


def test_switch_off_refuses_every_mode_and_hides_the_option(settings, upstream):
    # Visitor answer keys stay allowed: the two switches are independent.
    config = configured(settings, allow_visitor_embeddings=False)
    library(config)
    with TestClient(create_app(config)) as client:
        for mode, retrieval in (("search", "vector"), ("search", "bm25"), ("rag", "hybrid")):
            response = ask(client, mode=mode, retrieval=retrieval)
            assert response.status_code == 403, response.text
            assert "向量" in response.json()["detail"]
            assert VISITOR_KEY not in response.text
        status = client.get("/api/status").json()
    assert status["embedding_models"]["visitor"] == {"enabled": False}
    assert status["visitor_keys"]["enabled"] is True
    assert upstream.embeddings == [] and upstream.embedders == []


def test_switch_follows_visitor_keys_unless_set(settings, upstream):
    library(settings)
    # An instance that already refused visitor keys does not start sending its whole
    # library to OpenAI after an upgrade.
    closed = configured(settings, allow_visitor_keys=False)
    assert closed.visitor_embeddings_allowed is False
    with TestClient(create_app(closed)) as client:
        assert ask(client).status_code == 403
        assert client.get("/api/status").json()["embedding_models"]["visitor"] == {"enabled": False}
    # It can still be turned on by itself.
    only_embeddings = configured(settings, allow_visitor_keys=False, allow_visitor_embeddings=True)
    with TestClient(create_app(only_embeddings)) as client:
        assert ask(client).status_code == 200
        status = client.get("/api/status").json()
    assert status["visitor_keys"] == {"enabled": False}
    assert status["embedding_models"]["visitor"]["enabled"] is True


def test_status_describes_the_choices_without_secrets_or_endpoints(settings, upstream):
    library(settings)
    with TestClient(create_app(settings)) as client:
        response = client.get("/api/status")
    status = response.json()
    assert status["embedding_models"] == {
        "server": None,
        "visitor": {
            "enabled": True,
            "providers": [{"name": "openai", "label": "OpenAI", "models": [SMALL, LARGE]}],
        },
        "library_chars": sum(
            len(chunk["text"]) for chunk in KnowledgeStore(settings.data_dir).chunks()
        ),
    }
    # Unchanged: what the server itself can do without a visitor's key.
    assert status["retrieval_modes"] == ["bm25"] and status["embedding_provider"] == "none"
    assert "https://" not in response.text and "base_url" not in response.text

    server = configured(
        settings,
        embedding_provider="openai",
        embedding_api_key=SERVER_EMBEDDING_KEY,
        embedding_base_url="https://gateway.internal.example/v1",
        embedding_model="internal-embedding",
    )
    with TestClient(create_app(server)) as client:
        response = client.get("/api/status")
    assert response.json()["embedding_models"]["server"] == {
        "provider": "openai",
        "model": "internal-embedding",
    }
    assert SERVER_EMBEDDING_KEY not in response.text and "gateway" not in response.text
    ollama = configured(settings, embedding_provider="ollama")
    with TestClient(create_app(ollama)) as client:
        assert client.get("/api/status").json()["embedding_models"]["server"] == {
            "provider": "ollama",
            "model": "bge-m3",
        }


# ---- the vector cache ----------------------------------------------------------------


def test_second_visitor_reuses_cached_vectors_without_a_second_embedding(settings, upstream):
    store = library(settings)
    with TestClient(create_app(settings)) as client:
        assert ask(client).status_code == 200
    assert len(upstream.embedded_documents()) == 3
    stored = store.cached_vectors(FINGERPRINT)
    # A later visitor with another key, on a fresh process: only the question is embedded.
    with TestClient(create_app(settings)) as client:
        response = ask(client, embedding=visitor(key=OTHER_KEY))
    assert response.status_code == 200
    assert response.json()["sources"][0]["name"] == "fruit.md"
    assert len(upstream.embedded_documents()) == 3
    assert [(call.key, call.inputs) for call in upstream.embeddings[2:]] == [
        (OTHER_KEY, [QUESTION])
    ]
    assert store.cached_vectors(FINGERPRINT) == stored
    with store.connect() as conn:
        fingerprints = [
            row[0] for row in conn.execute("SELECT DISTINCT fingerprint FROM embeddings")
        ]
    assert fingerprints == [FINGERPRINT]


def test_models_keep_separate_vectors_side_by_side(settings, upstream, monkeypatch):
    from tests.test_index_cache import KeywordEmbeddings

    config = configured(settings, embedding_provider="ollama")
    store = library(config)
    retriever = Retriever(store, config, KeywordEmbeddings())
    small, large = choice(config), choice(config, model=LARGE)

    async def run():
        for embedding in (small, large, None):
            result = await retriever.search(QUESTION, mode="vector", embedding=embedding)
            assert result[0]["name"] == "fruit.md"
        embedded = len(upstream.embedded_documents())
        assert embedded == 6 and retriever.embeddings.document_count == 3
        # Warm: alternating between the three never re-embeds or re-reads SQLite.
        reads = []
        original = store.cached_vectors
        monkeypatch.setattr(
            store, "cached_vectors", lambda *a, **k: reads.append(1) or original(*a, **k)
        )
        for embedding in (large, None, small, large, small, None):
            result = await retriever.search("报销审批", mode="hybrid", embedding=embedding)
            assert result[0]["name"] == "finance.md"
        assert len(upstream.embedded_documents(QUESTION, "报销审批")) == embedded
        assert retriever.embeddings.document_count == 3
        assert reads == []

    asyncio.run(run())
    chunk_ids = {chunk["id"] for chunk in store.chunks()}
    dimensions = {}
    for fingerprint in (FINGERPRINT, LARGE_FINGERPRINT, config.embedding_fingerprint):
        vectors = store.cached_vectors(fingerprint)
        assert set(vectors) == chunk_ids
        dimensions[fingerprint] = {len(vector) for vector in vectors.values()}
    assert dimensions == {
        FINGERPRINT: {4},
        LARGE_FINGERPRINT: {6},
        config.embedding_fingerprint: {3},
    }
    # One in-memory index per fingerprint; the allowlist bounds how many can exist.
    assert set(retriever._indexes) == set(dimensions)
    assert {index.dimensions for index in retriever._indexes.values()} == {3, 4, 6}
    assert {call.model for call in upstream.embeddings} == {SMALL, LARGE}


def test_same_official_model_on_the_server_shares_one_cache(settings, upstream):
    # Same provider, endpoint and model: the vectors are the same, whoever paid for them.
    config = configured(
        settings,
        embedding_provider="openai",
        embedding_api_key=SERVER_EMBEDDING_KEY,
        embedding_model=SMALL,
    )
    assert config.embedding_fingerprint == FINGERPRINT
    library(config)
    with TestClient(create_app(config)) as client:
        assert ask(client, embedding=False).status_code == 200
        assert ask(client).status_code == 200
    assert [(call.key, len(call.inputs)) for call in upstream.embeddings] == [
        (SERVER_EMBEDDING_KEY, 1),
        (SERVER_EMBEDDING_KEY, 3),
        (VISITOR_KEY, 1),
    ]


def test_concurrent_visitors_with_different_keys_never_mix(settings, upstream):
    store = library(settings)
    retriever = Retriever(store, settings)
    upstream.embed_delay = 0.02
    jobs = [
        (VISITOR_KEY, SMALL, "苹果 甲"),
        (OTHER_KEY, LARGE, "报销 乙"),
        (OTHER_KEY, SMALL, "苹果 丙"),
        (VISITOR_KEY, LARGE, "报销 丁"),
    ] * 3

    async def run():
        return await asyncio.gather(
            *(
                retriever.search(query, mode="vector", embedding=choice(settings, key, model))
                for key, model, query in jobs
            )
        )

    results = asyncio.run(run())
    for (_, _, query), result in zip(jobs, results, strict=True):
        assert result[0]["name"] == ("fruit.md" if "苹果" in query else "finance.md")
    # Every question was embedded with the key and model of its own request.
    questions = {query: (key, model) for key, model, query in jobs}
    for call in upstream.embeddings:
        if call.inputs[0] in questions:
            assert (call.key, call.model) == questions[call.inputs[0]]
    # Each model's documents were embedded once, by whoever came first, and stored apart.
    assert sorted(len(c.inputs) for c in upstream.embeddings if c.inputs[0] not in questions) == [
        3,
        3,
    ]
    assert {len(v) for v in store.cached_vectors(FINGERPRINT).values()} == {4}
    assert {len(v) for v in store.cached_vectors(LARGE_FINGERPRINT).values()} == {6}
    # Each embedder object was built with exactly the key of its own request.
    assert sorted(
        (kwargs["api_key"].get_secret_value(), kwargs["model"]) for kwargs in upstream.embedders
    ) == sorted((key, model) for key, model, _ in jobs)


# ---- first use: batches, partial progress, budget -----------------------------------


def test_partial_progress_survives_a_failure_and_a_retry_continues(settings, upstream):
    store = library(settings, extra=37)  # 40 chunks: batches of 32 and 8
    total = len(store.chunks())
    assert total == 40
    upstream.embed_failure, upstream.embed_fail_from = 429, 3  # query, batch 1, then fail
    with TestClient(create_app(settings)) as client:
        failed = ask(client)
    assert failed.status_code == 429
    assert "向量" in failed.json()["detail"] and "已缓存" in failed.json()["detail"]
    assert [len(call.inputs) for call in upstream.embeddings] == [1, 32, 8]
    assert len(store.cached_vectors(FINGERPRINT)) == 32
    # The retry, even on a fresh process and with another visitor's key, embeds only the rest.
    upstream.embed_failure = upstream.embed_fail_from = None
    with TestClient(create_app(settings)) as client:
        retried = ask(client, embedding=visitor(key=OTHER_KEY))
    assert retried.status_code == 200
    assert retried.json()["sources"][0]["name"] == "fruit.md"
    assert [len(call.inputs) for call in upstream.embeddings[3:]] == [1, 8]
    assert len(store.cached_vectors(FINGERPRINT)) == total


def test_library_too_large_for_one_request_reports_progress_and_continues(settings, upstream):
    store = library(settings, extra=67)  # 70 chunks: 32 + 32 + 6
    settings.request_timeout = 3.0  # 2.4 s of it may be spent embedding
    upstream.embed_delay = 1.0  # query at 1 s, first batch at 2 s, second one is cut off
    with TestClient(create_app(settings)) as client:
        slow = ask(client)
        assert slow.status_code == 504
        detail = slow.json()["detail"]
        assert "32 / 70" in detail and "再次" in detail and "向量" in detail
        assert VISITOR_KEY not in slow.text
        assert len(store.cached_vectors(FINGERPRINT)) == 32
        upstream.embed_delay = 0.0
        again = ask(client)
    assert again.status_code == 200
    assert len(store.cached_vectors(FINGERPRINT)) == 70
    # Nothing that was already stored was embedded a second time.
    documents = upstream.embedded_documents()
    assert len(documents) - 70 <= 32 and len(set(documents)) == 70


def test_deadline_only_limits_document_embedding(settings, upstream):
    """Late in a long request (an agent's fifth search) warm vectors still serve."""
    store = library(settings)
    retriever = Retriever(store, settings)

    async def run():
        await retriever.search(QUESTION, mode="vector", embedding=choice(settings))
        late = EmbeddingChoice("openai", SMALL, choice(settings).api_key, deadline=0.0)
        assert late.remaining() == 0.0
        result = await retriever.search("报销审批", mode="vector", embedding=late)
        assert result[0]["name"] == "finance.md"
        # With something left to embed, the same late request stops and says so.
        add(store, settings, "pear.md", "# 梨\n\n梨也是水果。")
        with pytest.raises(VisitorEmbeddingError) as stopped:
            await retriever.search(QUESTION, mode="vector", embedding=late)
        assert stopped.value.kind == "budget" and "3 / 4" in str(stopped.value)

    asyncio.run(run())


# ---- failures ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "failure,status,fragment",
    [
        (401, 502, "未通过认证"),
        (403, 502, "未通过认证"),
        (429, 429, "额度不足或请求过于频繁"),
        (402, 429, "额度不足或请求过于频繁"),
        (404, 502, "找不到"),
        (httpx.ReadTimeout("slow"), 504, "响应超时"),
        (500, 502, "未能完成"),
        (400, 502, "未能完成"),
        (httpx.ConnectError("refused"), 502, "未能完成"),
        (RuntimeError("private"), 502, "未能完成"),
    ],
)
def test_embedding_failures_map_to_fixed_messages(
    settings, upstream, monkeypatch, failure, status, fragment
):
    config = configured(settings, deepseek_api_key="not-a-real-key")
    library(config)
    monkeypatch.setattr(
        "app.engine.build_model", lambda _settings: ScriptedToolModel(scenario="search")
    )
    upstream.embed_failure = failure
    with TestClient(create_app(config)) as client:
        search = ask(client)
        rag = ask(client, mode="rag")
        agent = ask(client, mode="agent")
    for result in (search, rag, agent):
        assert result.status_code == status, result.text
        detail = result.json()["detail"]
        assert fragment in detail and "向量" in detail and "OpenAI" in detail
        assert VISITOR_KEY not in result.text
        assert "secret-upstream-error" not in result.text and "private" not in result.text
    # A constant per failure class, the same in every mode, and never a 401.
    assert search.json() == rag.json() == agent.json()


def test_embedding_and_answer_failures_are_reported_separately(settings, upstream):
    library(settings)
    answer_key = {"provider": "openai", "api_key": VISITOR_KEY}
    with TestClient(create_app(settings)) as client:
        upstream.embed_failure = 401
        embedding_failed = ask(client, mode="rag", visitor_key=answer_key)
        upstream.embed_failure, upstream.failure = None, 401
        answer_failed = ask(client, mode="rag", visitor_key=answer_key)
    assert embedding_failed.status_code == answer_failed.status_code == 502
    assert "向量" in embedding_failed.json()["detail"]
    assert upstream.requests[0].url.path.endswith("/responses")
    assert len(upstream.requests) == 1  # the failed embedding never reached the answer model
    assert "向量" not in answer_failed.json()["detail"]
    assert "你填写的 OpenAI API Key 未通过认证" in answer_failed.json()["detail"]


def test_failure_carries_no_provider_exception(settings, upstream):
    store = library(settings)
    upstream.embed_failure = 401
    retriever = Retriever(store, settings)
    with pytest.raises(VisitorEmbeddingError) as caught:
        asyncio.run(retriever.search(QUESTION, mode="vector", embedding=choice(settings)))
    error = caught.value
    assert error.kind == "auth" and error.status_code == 502
    # Provider errors can quote the key back, so nothing of them is chained.
    assert error.__cause__ is None and error.__context__ is None
    assert VISITOR_KEY not in str(error) and VISITOR_KEY not in repr(error.args)


# ---- limits and login ----------------------------------------------------------------


def test_visitor_embedding_requests_still_need_a_login(settings, upstream):
    config = configured(settings, auth_required=True)
    library(config)
    AuthStore(KnowledgeStore(config.data_dir)).create_user("bob", "correct horse 1", "member")
    with TestClient(create_app(config)) as client:
        assert ask(client).status_code == 401  # not signed in: nothing to do with the key
        assert upstream.embeddings == []
        login = client.post(
            "/api/auth/login", json={"username": "bob", "password": "correct horse 1"}
        )
        assert login.status_code == 200
        # A read-only member may bring a key; it grants nothing beyond searching.
        assert ask(client).status_code == 200
        assert client.post("/api/documents/seed").status_code == 403


def test_anonymous_member_of_the_public_demo_may_bring_an_embedding_key(settings, upstream):
    # The demo's configuration: no login, read-only visitors, no server key or embedder,
    # six sample documents seeded at start.
    config = configured(settings, auth_required=False, open_access_role="member", seed_samples=True)
    with TestClient(create_app(config)) as client:
        status = client.get("/api/status").json()
        assert status["documents"] == 6 and status["embedding_models"]["server"] is None
        response = ask(client, retrieval="hybrid", message="RAG 如何让回答更可靠")
        assert response.status_code == 200, response.text
        assert response.json()["sources"]
        assert client.post("/api/documents/seed").status_code == 403
    assert len(upstream.embedded_documents("RAG 如何让回答更可靠")) == status["chunks"]


def test_visitor_embedding_does_not_bypass_the_chat_semaphore(settings, upstream):
    config = configured(settings, max_concurrent_chats=1)
    library(config)
    app = create_app(config)
    with TestClient(app) as client:
        client.portal.call(app.state.chat_semaphore.acquire)
        response = ask(client)
        app.state.chat_semaphore.release()
    assert response.status_code == 429
    assert upstream.embeddings == []


def test_visitor_embedding_does_not_bypass_the_request_timeout(settings, upstream):
    library(settings)
    settings.request_timeout = 0.05
    upstream.embed_delay = 1
    with TestClient(create_app(settings)) as client:
        response = ask(client)
    assert response.status_code == 504
    assert VISITOR_KEY not in response.text


def test_upload_background_embedding_never_uses_a_visitor_choice(settings, upstream):
    from tests.test_index_cache import KeywordEmbeddings

    # No server embedder: an upload embeds nothing, even after a visitor used a model.
    library(settings)
    with TestClient(create_app(settings)) as client:
        assert ask(client).status_code == 200
        calls = len(upstream.embeddings)
        upload = client.post(
            "/api/documents",
            files={"file": ("pear.md", "# 梨\n\n梨也是水果。".encode(), "text/plain")},
        )
        assert upload.status_code == 200
        assert len(upstream.embeddings) == calls
        new_chunks = {
            chunk["id"]
            for chunk in client.app.state.store.chunks([upload.json()["document"]["id"]])
        }
        assert not new_chunks & set(client.app.state.store.cached_vectors(FINGERPRINT))
        # The next visitor search embeds just the new chunk.
        assert ask(client).status_code == 200
        assert [len(call.inputs) for call in upstream.embeddings[calls:]] == [1, 1]

    # With a server embedder the upload uses it, and only it.
    config = configured(settings, embedding_provider="ollama", data_dir=settings.data_dir / "b")
    with TestClient(create_app(config)) as client:
        retriever = client.app.state.engine.retriever
        retriever.embeddings = KeywordEmbeddings()
        calls = len(upstream.embeddings)
        upload = client.post(
            "/api/documents",
            files={"file": ("fruit.md", "# 水果\n\n苹果很甜。".encode(), "text/plain")},
        )
        assert upload.status_code == 200
        assert retriever.embeddings.document_count == 1
        assert len(upstream.embeddings) == calls
        assert client.app.state.store.cached_vectors(FINGERPRINT) == {}
