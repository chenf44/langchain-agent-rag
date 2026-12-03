"""A visitor's own provider key: used for one request, never stored, logged or echoed."""

import asyncio
import json
import logging

import httpx
import httpx2
import openai
import pytest
from fastapi.testclient import TestClient
from langchain_anthropic import ChatAnthropic
from langchain_core.embeddings import Embeddings
from langchain_deepseek import ChatDeepSeek
from langchain_openai import ChatOpenAI

from app.auth import AuthStore
from app.config import Settings
from app.engine import ChatEngine
from app.ingest import parse_document
from app.main import create_app
from app.retrieval import Retriever
from app.schemas import ChatRequest, VisitorKey
from app.store import KnowledgeStore
from tests.test_engine import ScriptedToolModel

VISITOR_KEY = "sk-visitor-AAAA1111bbbb2222CCCC3333"
OTHER_KEY = "sk-visitor-ZZZZ9999yyyy8888XXXX7777"
SERVER_KEY = "sk-server-only-0000111122223333"
ENDPOINTS = {
    "openai": "https://api.openai.com/v1/responses",
    "deepseek": "https://api.deepseek.com/chat/completions",
    "anthropic": "https://api.anthropic.com/v1/messages",
}


def configured(settings, **overrides) -> Settings:
    return Settings(_env_file=None, **{**settings.model_dump(), **overrides})


def openai_body(text, model):
    return {
        "id": "resp_visitor",
        "object": "response",
        "created_at": 1,
        "model": model,
        "status": "completed",
        "error": None,
        "incomplete_details": None,
        "output": [
            {
                "id": "msg_visitor",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [
                    {"type": "output_text", "text": text, "annotations": [], "logprobs": []}
                ],
            }
        ],
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "store": False,
        "usage": {
            "input_tokens": 30,
            "output_tokens": 10,
            "total_tokens": 40,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        },
    }


def deepseek_body(text, model):
    return {
        "id": "chat_visitor",
        "object": "chat.completion",
        "created": 1,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40},
    }


def anthropic_body(text, model):
    return {
        "id": "msg_visitor",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 30, "output_tokens": 10},
    }


def sent_key(request) -> str:
    # Anthropic authenticates with x-api-key, the others with a bearer token.
    return request.headers.get("x-api-key") or request.headers["authorization"].removeprefix(
        "Bearer "
    )


class Upstream:
    """In-memory OpenAI, DeepSeek and Anthropic endpoints that record what the server sends."""

    def __init__(self):
        self.requests: list[httpx.Request] = []
        self.failure = None  # an HTTP status, or an exception to raise
        self.stop_reason = "end_turn"  # what the fake Claude reports
        self.delay = 0.0

    def keys(self) -> list[str]:
        return [sent_key(request) for request in self.requests]

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        status, content = await self.reply(request, httpx)
        return httpx.Response(status, **content)

    async def anthropic(self, request: httpx2.Request) -> httpx2.Response:
        # The Anthropic SDK is built on httpx2, so its fake transport speaks httpx2.
        status, content = await self.reply(request, httpx2)
        return httpx2.Response(status, **content)

    async def reply(self, request, library) -> tuple:
        self.requests.append(request)
        key = sent_key(request)
        if self.delay:
            await asyncio.sleep(self.delay)
        if isinstance(self.failure, httpx.HTTPError):
            # Raise the transport error of the HTTP library this SDK uses.
            raise getattr(library, type(self.failure).__name__)(str(self.failure))
        if isinstance(self.failure, Exception):
            raise self.failure
        if self.failure:
            # A hostile or careless upstream that echoes the credential in its error body.
            error = {
                "message": f"secret-upstream-error for key {key}",
                "type": "invalid_request_error",
                "code": "test",
            }
            return self.failure, {"json": {"type": "error", "error": error}}
        body = json.loads(request.content)
        text = f"答案来自密钥尾号 {key[-4:]}。[S1]"
        if request.url.host == "api.openai.com":
            return 200, {"json": openai_body(text, body["model"])}
        if request.url.host == "api.anthropic.com":
            reply = {**anthropic_body(text, body["model"]), "stop_reason": self.stop_reason}
            return 200, {"json": reply}
        return 200, {"json": deepseek_body(text, body["model"])}


@pytest.fixture
def upstream(monkeypatch):
    upstream = Upstream()
    client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    client2 = httpx2.AsyncClient(transport=httpx2.MockTransport(upstream.anthropic))
    built = []

    def factory(cls, http_client=client):
        def build(**kwargs):
            built.append(kwargs)
            kwargs["max_retries"] = 0
            return cls(**kwargs, http_async_client=http_client)

        return build

    monkeypatch.setattr("app.engine.ChatOpenAI", factory(ChatOpenAI))
    monkeypatch.setattr("app.engine.ChatDeepSeek", factory(ChatDeepSeek))
    monkeypatch.setattr("app.engine.ChatAnthropic", factory(ChatAnthropic, client2))
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://not-authorized.example")
    monkeypatch.setenv("ANTHROPIC_API_URL", "https://not-authorized.example")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-environment-key-must-not-be-used")
    # An SDK-level endpoint override in the environment must never redirect a visitor key.
    monkeypatch.setenv("OPENAI_API_BASE", "https://not-authorized.example/v1")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://not-authorized.example/v1")
    monkeypatch.setenv("DEEPSEEK_API_BASE", "https://not-authorized.example/v1")
    upstream.built = built
    yield upstream
    asyncio.run(client.aclose())
    asyncio.run(client2.aclose())


def add_document(target_settings):
    store = KnowledgeStore(target_settings.data_dir)
    store.add_document(
        parse_document(
            "rag.md", "# RAG\nRAG 先检索原文证据，再生成回答。".encode(), target_settings
        )
    )
    return store


def ask(client, provider="openai", key=VISITOR_KEY, mode="rag", **extra):
    visitor = {"provider": provider, "api_key": key, **extra.pop("visitor", {})}
    return client.post(
        "/api/chat",
        json={"message": "RAG 如何检索？", "mode": mode, "visitor_key": visitor, **extra},
    )


@pytest.mark.parametrize("provider", ["openai", "deepseek", "anthropic"])
@pytest.mark.parametrize("mode", ["rag", "agent"])
def test_visitor_key_answers_without_a_server_key(settings, upstream, provider, mode):
    add_document(settings)
    assert settings.model_configured is False
    with TestClient(create_app(settings)) as client:
        response = ask(client, provider, mode=mode)
    assert response.status_code == 200, response.text
    result = response.json()
    assert "尾号 3333" in result["answer"]
    assert result["mode"] == mode
    assert (
        result["model"]
        == {
            "openai": settings.openai_model,
            "deepseek": "deepseek-flash",
            "anthropic": settings.anthropic_model,
        }[provider]
    )
    if mode == "rag":  # the scripted upstream answers the agent without calling a tool
        assert result["sources"][0]["cited"] is True
    assert set(upstream.keys()) == {VISITOR_KEY}
    assert {str(request.url) for request in upstream.requests} == {ENDPOINTS[provider]}
    assert VISITOR_KEY not in response.text
    # Output budgets and reasoning options stay under server control.
    body = json.loads(upstream.requests[0].content)
    if provider == "openai":
        assert body["max_output_tokens"] == settings.openai_max_output_tokens
        assert body["reasoning"] == {"effort": settings.openai_reasoning_effort}
        assert body["store"] is False
    elif provider == "anthropic":
        assert body["max_tokens"] == settings.anthropic_max_output_tokens
        # Current Claude models reject sampling parameters and explicit thinking budgets.
        assert not {"temperature", "top_p", "top_k", "thinking"} & set(body)
        # The key in the server's environment is never sent in any header.
        assert "sk-ant-environment" not in str(upstream.requests[0].headers.raw)
    else:
        assert body["max_tokens"] == 1800
        assert body["thinking"] == {"type": settings.deepseek_thinking}
    assert VISITOR_KEY not in upstream.requests[0].content.decode()


def test_visitor_key_is_used_for_that_request_only(settings, upstream):
    config = configured(settings, chat_provider="deepseek", deepseek_api_key=SERVER_KEY)
    add_document(config)
    with TestClient(create_app(config)) as client:
        first = ask(client, "openai", visitor={"model": "gpt-visitor-choice"})
        second = client.post("/api/chat", json={"message": "RAG 如何检索？", "mode": "rag"})
        third = ask(client, "deepseek", key=OTHER_KEY)
    assert [first.status_code, second.status_code, third.status_code] == [200, 200, 200]
    assert upstream.keys() == [VISITOR_KEY, SERVER_KEY, OTHER_KEY]
    assert [request.url.host for request in upstream.requests] == [
        "api.openai.com",
        "api.deepseek.com",
        "api.deepseek.com",
    ]
    assert first.json()["model"] == "gpt-visitor-choice"
    assert json.loads(upstream.requests[0].content)["model"] == "gpt-visitor-choice"
    assert second.json()["model"] == "deepseek-flash"
    for response in (first, second, third):
        for secret in (VISITOR_KEY, OTHER_KEY, SERVER_KEY):
            assert secret not in response.text
    # Each model object was built with exactly the key of its own request.
    assert [kwargs["api_key"].get_secret_value() for kwargs in upstream.built] == [
        VISITOR_KEY,
        SERVER_KEY,
        OTHER_KEY,
    ]


def test_visitor_key_never_goes_to_a_server_configured_endpoint(settings, upstream):
    # The operator points the server's own DeepSeek traffic at a private gateway.
    config = configured(
        settings,
        chat_provider="deepseek",
        deepseek_api_key=SERVER_KEY,
        deepseek_base_url="https://gateway.internal.example/v1",
        openai_base_url="https://old-proxy.example/v1",
    )
    add_document(config)
    with TestClient(create_app(config)) as client:
        assert ask(client, "deepseek").status_code == 200
        assert ask(client, "openai").status_code == 200
        assert ask(client, "anthropic").status_code == 200
    assert [str(request.url) for request in upstream.requests] == [
        ENDPOINTS["deepseek"],
        ENDPOINTS["openai"],
        ENDPOINTS["anthropic"],
    ]
    # Nor does a key from the server's environment ever replace the visitor's.
    assert upstream.keys()[-1] == VISITOR_KEY


def test_visitor_key_absent_from_logs_database_and_responses(settings, upstream, caplog):
    add_document(settings)
    caplog.set_level(logging.DEBUG)
    texts = []
    with TestClient(create_app(settings)) as client:
        texts.append(ask(client, "openai").text)
        texts.append(ask(client, "deepseek", mode="agent").text)
        for failure in (401, 429, 500, httpx.ReadTimeout("slow"), RuntimeError(VISITOR_KEY)):
            upstream.failure = failure
            texts.append(ask(client, "openai").text)
            texts.append(ask(client, "deepseek").text)
        upstream.failure = None
        # Validation failures must not echo the submitted value either.
        texts.append(ask(client, "openai", key=VISITOR_KEY + " \n").text)
        texts.append(ask(client, "nobody").text)
        texts.append(client.get("/api/status").text)
    assert len(upstream.requests) == 12
    assert VISITOR_KEY not in "\n".join(texts)
    assert "secret-upstream-error" not in "\n".join(texts)
    logged = "\n".join([caplog.text, *(str(record.__dict__) for record in caplog.records)])
    assert VISITOR_KEY not in logged
    assert VISITOR_KEY[-8:] not in logged
    for path in settings.data_dir.rglob("*"):
        if path.is_file():
            assert VISITOR_KEY.encode() not in path.read_bytes(), path


def test_visitor_key_is_masked_in_reprs_and_dumps():
    request = ChatRequest(
        message="RAG", mode="rag", visitor_key={"provider": "openai", "api_key": VISITOR_KEY}
    )
    for rendered in (
        repr(request),
        str(request),
        request.model_dump_json(),
        str(request.model_dump()),
    ):
        assert VISITOR_KEY not in rendered
    assert request.visitor_key.api_key.get_secret_value() == VISITOR_KEY


def test_concurrent_requests_with_different_keys_never_mix(settings, upstream):
    store = add_document(settings)
    engine = ChatEngine(store, Retriever(store, settings), settings)
    upstream.delay = 0.02
    jobs = [
        ("openai", VISITOR_KEY, "gpt-one"),
        ("deepseek", OTHER_KEY, "deepseek-two"),
        ("openai", OTHER_KEY, "gpt-three"),
        ("deepseek", VISITOR_KEY, "deepseek-four"),
    ] * 3

    async def run():
        return await asyncio.gather(
            *(
                engine.answer(
                    ChatRequest(
                        message="RAG 如何检索？",
                        mode="rag",
                        visitor_key=VisitorKey(provider=provider, api_key=key, model=model),
                    )
                )
                for provider, key, model in jobs
            )
        )

    results = asyncio.run(run())
    for (_, key, model), result in zip(jobs, results, strict=True):
        assert f"尾号 {key[-4:]}" in result.answer
        assert result.model == model
    seen = {
        (request.url.host, key, json.loads(request.content)["model"])
        for request, key in zip(upstream.requests, upstream.keys(), strict=True)
    }
    assert seen == {
        ("api.openai.com" if provider == "openai" else "api.deepseek.com", key, model)
        for provider, key, model in jobs
    }
    # The shared settings object still has no key afterwards.
    assert settings.model_configured is False


def test_disabled_switch_returns_a_clear_error(settings, upstream):
    config = configured(settings, allow_visitor_keys=False)
    add_document(config)
    with TestClient(create_app(config)) as client:
        for mode in ("rag", "agent", "search"):
            response = ask(client, "openai", mode=mode)
            assert response.status_code == 403
            assert "API Key" in response.json()["detail"]
            assert VISITOR_KEY not in response.text
        status = client.get("/api/status").json()
    assert status["visitor_keys"] == {"enabled": False}
    assert upstream.requests == [] and upstream.built == []


@pytest.mark.parametrize(
    "visitor",
    [
        {"provider": "gemini", "api_key": VISITOR_KEY},
        {"provider": "ollama", "api_key": VISITOR_KEY},
        {"provider": "https://evil.example/v1", "api_key": VISITOR_KEY},
        {"provider": "OpenAI", "api_key": VISITOR_KEY},
        {"provider": "openai"},
        {"provider": "openai", "api_key": ""},
        {"provider": "openai", "api_key": "short"},
        {"provider": "openai", "api_key": VISITOR_KEY + " "},
        {"provider": "openai", "api_key": VISITOR_KEY + "\r\nX-Injected: 1"},
        {"provider": "openai", "api_key": VISITOR_KEY + "密钥"},
        {"provider": "openai", "api_key": "k" * 257},
        {"provider": "openai", "api_key": VISITOR_KEY, "base_url": "https://evil.example/v1"},
        {"provider": "deepseek", "api_key": VISITOR_KEY, "api_base": "http://169.254.169.254/"},
        {"provider": "openai", "api_key": VISITOR_KEY, "reasoning_effort": "max"},
        {"provider": "openai", "api_key": VISITOR_KEY, "model": ""},
        {"provider": "openai", "api_key": VISITOR_KEY, "model": "gpt 4"},
        {"provider": "openai", "api_key": VISITOR_KEY, "model": "../../v1/files"},
        {"provider": "openai", "api_key": VISITOR_KEY, "model": "https://evil.example/m"},
        {"provider": "openai", "api_key": VISITOR_KEY, "model": "m" * 65},
        {"provider": "openai", "api_key": VISITOR_KEY, "model": "模型"},
        {"provider": "openai", "api_key": VISITOR_KEY, "model": "gpt-4\n"},
        "just-a-string",
    ],
)
def test_invalid_provider_key_or_model_rejected(settings, upstream, visitor):
    add_document(settings)
    with TestClient(create_app(settings)) as client:
        response = client.post(
            "/api/chat", json={"message": "RAG", "mode": "rag", "visitor_key": visitor}
        )
    assert response.status_code == 422
    assert VISITOR_KEY not in response.text
    assert "evil.example" not in response.text
    assert upstream.requests == [] and upstream.built == []


@pytest.mark.parametrize(
    "provider,label", [("openai", "OpenAI"), ("deepseek", "DeepSeek"), ("anthropic", "Claude")]
)
@pytest.mark.parametrize(
    "failure,status,fragment",
    [
        (401, 502, "未通过认证"),
        (403, 502, "未通过认证"),
        (429, 429, "额度不足或请求过于频繁"),
        (402, 429, "额度不足或请求过于频繁"),
        (404, 502, "找不到所填模型"),
        (httpx.ReadTimeout("slow"), 504, "响应超时"),
        (500, 502, "未能完成这次请求"),
        (400, 502, "未能完成这次请求"),
        (httpx.ConnectError("refused"), 502, "未能完成这次请求"),
        (RuntimeError("private"), 502, "未能完成这次请求"),
    ],
)
def test_provider_failures_map_to_fixed_messages(
    settings, upstream, provider, label, failure, status, fragment
):
    add_document(settings)
    upstream.failure = failure
    with TestClient(create_app(settings)) as client:
        response = ask(client, provider)
        agent = ask(client, provider, mode="agent")
    for result in (response, agent):
        assert result.status_code == status, result.text
        detail = result.json()["detail"]
        assert fragment in detail and label in detail
        assert VISITOR_KEY not in result.text
        assert "secret-upstream-error" not in result.text
        assert "private" not in result.text
    # The message is a constant per failure class, independent of the upstream body.
    assert response.json() == agent.json()


def test_embedding_failure_is_not_blamed_on_the_visitor_key(settings, upstream):
    config = configured(settings, embedding_provider="ollama")
    add_document(config)

    class Rejected(Embeddings):
        def embed_documents(self, texts):
            raise AssertionError("not used")

        def embed_query(self, text):
            raise AssertionError("not used")

        async def aembed_query(self, text):
            request = httpx.Request("POST", "https://embedding.example/v1/embeddings")
            raise openai.AuthenticationError(
                "bad embedding key", response=httpx.Response(401, request=request), body=None
            )

    app = create_app(config)
    app.state.engine.retriever.embeddings = Rejected()
    with TestClient(app) as client:
        response = ask(client, "openai", retrieval="vector")
    assert response.status_code == 502
    assert "你填写的" not in response.json()["detail"]
    assert "Embedding" in response.json()["detail"]
    assert upstream.requests == []


def test_visitor_key_requests_still_need_a_login(settings, upstream):
    config = configured(settings, auth_required=True)
    add_document(config)
    AuthStore(KnowledgeStore(config.data_dir)).create_user("bob", "correct horse 1", "member")
    with TestClient(create_app(config)) as client:
        assert ask(client, "openai").status_code == 401
        assert upstream.requests == []
        login = client.post(
            "/api/auth/login", json={"username": "bob", "password": "correct horse 1"}
        )
        assert login.status_code == 200
        # A read-only member may bring a key; it grants nothing beyond asking.
        assert ask(client, "openai").status_code == 200
        assert client.post("/api/documents/seed").status_code == 403


def test_anonymous_guest_of_an_open_instance_may_bring_a_key(settings, upstream):
    config = configured(settings, auth_required=False, open_access_role="member")
    add_document(config)
    with TestClient(create_app(config)) as client:
        assert ask(client, "deepseek").status_code == 200
        assert client.post("/api/documents/seed").status_code == 403


def test_visitor_key_does_not_bypass_the_chat_semaphore(settings, upstream):
    config = configured(settings, max_concurrent_chats=1)
    add_document(config)
    app = create_app(config)
    with TestClient(app) as client:
        client.portal.call(app.state.chat_semaphore.acquire)
        response = ask(client, "openai")
        app.state.chat_semaphore.release()
    assert response.status_code == 429
    assert upstream.requests == []


def test_visitor_key_does_not_bypass_the_request_timeout(settings, upstream):
    add_document(settings)
    settings.request_timeout = 0.05
    upstream.delay = 1
    with TestClient(create_app(settings)) as client:
        response = ask(client, "openai")
    assert response.status_code == 504
    assert VISITOR_KEY not in response.text


def test_visitor_key_does_not_bypass_agent_limits(settings, monkeypatch):
    add_document(settings)
    settings.max_agent_steps = 4
    settings.max_tool_calls = 1
    built = []

    def looping(server_settings, visitor):
        built.append(visitor.api_key.get_secret_value())
        return ScriptedToolModel(scenario="loop")

    monkeypatch.setattr("app.engine.build_visitor_model", looping)
    with TestClient(create_app(settings)) as client:
        response = ask(client, "openai", mode="agent")
    assert response.status_code == 200
    result = response.json()
    assert "步数上限" in result["answer"]
    assert len(result["steps"]) == 1
    assert built == [VISITOR_KEY]


def test_search_mode_ignores_a_visitor_key(settings, upstream):
    add_document(settings)
    with TestClient(create_app(settings)) as client:
        response = ask(client, "openai", mode="search")
    assert response.status_code == 200
    assert response.json()["model"] is None
    assert upstream.requests == [] and upstream.built == []
    assert VISITOR_KEY not in response.text


def test_status_lists_visitor_providers_without_secrets(settings):
    config = configured(
        settings, openai_api_key=SERVER_KEY, deepseek_api_key=SERVER_KEY, openai_model="gpt-team"
    )
    with TestClient(create_app(config)) as client:
        response = client.get("/api/status")
    assert SERVER_KEY not in response.text
    assert "base_url" not in response.text and "https://" not in response.text
    assert response.json()["visitor_keys"] == {
        "enabled": True,
        "providers": [
            {"name": "openai", "label": "OpenAI", "default_model": "gpt-team"},
            {"name": "deepseek", "label": "DeepSeek", "default_model": "deepseek-flash"},
            {"name": "anthropic", "label": "Claude", "default_model": "claude-opus-5-5"},
        ],
    }


def test_missing_server_key_message_is_unchanged_without_a_visitor_key(settings, upstream):
    with TestClient(create_app(settings)) as client:
        response = client.post("/api/chat", json={"message": "RAG", "mode": "rag"})
    assert response.status_code == 503
    assert "DEEPSEEK_API_KEY" in response.json()["detail"]
    assert upstream.built == []


@pytest.mark.parametrize("stop_reason", ["max_tokens", "refusal"])
def test_truncated_or_declined_claude_answer_is_not_presented_as_complete(
    settings, upstream, stop_reason
):
    add_document(settings)
    upstream.stop_reason = stop_reason
    with TestClient(create_app(settings)) as client:
        response = ask(client, "anthropic")
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["answer"].startswith("模型响应未完成")
    assert result["warnings"]
