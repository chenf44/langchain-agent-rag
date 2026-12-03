"""Retrieve-only chat for the in-browser model: the server finds evidence, never generates."""

import asyncio

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.answer_models import (
    BROWSER_MAX_OUTPUT_TOKENS,
    BROWSER_MAX_QUESTION_CHARS,
    BROWSER_MODEL,
    BROWSER_PROMPT_TOKENS,
    BROWSER_UNKNOWN_CITATION_WARNING,
    BROWSER_UNVERIFIED_MARKER,
    estimate_tokens,
)
from app.auth import AuthStore
from app.config import Settings
from app.engine import RunEvidence, finalize_citations
from app.ingest import parse_document
from app.main import create_app
from app.store import KnowledgeStore
from tests.test_engine import ScriptedToolModel

STRICT_CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; connect-src 'self'; font-src 'self'; "
    "frame-ancestors 'none'; base-uri 'self'; form-action 'self'; object-src 'none'"
)
BROWSER_CSP = (
    "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; connect-src 'self' https://huggingface.co https://*.huggingface.co "
    "https://*.hf.co https://raw.githubusercontent.com; font-src 'self'; "
    "frame-ancestors 'none'; base-uri 'self'; form-action 'self'; object-src 'none'"
)


def configured(settings, **overrides) -> Settings:
    return Settings(_env_file=None, **{**settings.model_dump(), **overrides})


def add(target_settings, name, text):
    store = KnowledgeStore(target_settings.data_dir)
    return store.add_document(parse_document(name, text.encode(), target_settings))[0]


def retrieve(client, message="RAG 如何检索？", **extra):
    return client.post("/api/chat", json={"message": message, "mode": "retrieve", **extra})


def test_retrieve_returns_the_same_evidence_as_rag_without_calling_a_model(settings, monkeypatch):
    config = configured(settings, deepseek_api_key="server-test-only")
    add(config, "rag.md", "# RAG\nRAG 先检索原文证据，再生成回答。")
    add(config, "agent.md", "# Agent\nAgent 可以按需调用检索工具，RAG 流程固定。")
    add(config, "coffee.md", "# 咖啡\n日晒咖啡豆带来坚果和莓果风味。")
    built = []

    def scripted(server_settings):
        built.append(server_settings)
        return ScriptedToolModel(scenario="rag")

    monkeypatch.setattr("app.engine.build_model", scripted)
    with TestClient(create_app(config)) as client:
        rag = client.post("/api/chat", json={"message": "RAG 如何检索？", "mode": "rag"}).json()
        assert len(built) == 1
        response = retrieve(client)
    assert response.status_code == 200, response.text
    result = response.json()
    assert len(built) == 1, "retrieve must not build a chat model"

    def evidence(sources):
        return [{**source, "cited": None} for source in sources]

    assert len(result["sources"]) >= 2
    assert evidence(result["sources"]) == evidence(rag["sources"])
    assert [source["id"] for source in result["sources"]] == [
        f"S{number}" for number in range(1, len(result["sources"]) + 1)
    ]
    assert [
        (step["name"], step["label"], step["detail"], step["count"]) for step in result["steps"]
    ] == [(step["name"], step["label"], step["detail"], step["count"]) for step in rag["steps"]]
    assert result["mode"] == "retrieve"
    assert result["model"] is None
    assert result["answer"] == ""
    assert result["usage"] == {}
    assert all(source["cited"] is False for source in result["sources"])

    prompt = result["browser_prompt"]
    assert [message["role"] for message in prompt["messages"]] == ["system", "user"]
    user = prompt["messages"][1]["content"]
    for source in result["sources"]:
        assert f"[{source['id']}]" in user
        assert source["text"] in user
    assert "RAG 如何检索？" in user
    assert prompt["included_sources"] == [source["id"] for source in result["sources"]]
    assert prompt["truncated_sources"] == []
    assert prompt["max_tokens"] == BROWSER_MAX_OUTPUT_TOKENS
    assert prompt["context_window"] == BROWSER_MODEL["context_window"] == 4096
    assert result["warnings"] == []
    # Ordinary modes never carry a browser prompt.
    assert rag["browser_prompt"] is None


def test_retrieve_respects_document_scope(settings):
    wanted = add(settings, "rag.md", "# RAG\nRAG 先检索原文证据，再生成回答。")
    add(settings, "private.md", "# 私有 RAG\nRAG 的私有资料不在本次范围内。")
    with TestClient(create_app(settings)) as client:
        scoped = retrieve(client, document_ids=[wanted["id"]]).json()
        assert {source["document_id"] for source in scoped["sources"]} == {wanted["id"]}
        assert "私有资料" not in scoped["browser_prompt"]["messages"][1]["content"]
        # A deleted or unknown document never widens the scope to everything.
        assert retrieve(client, document_ids=["a" * 32]).status_code == 400
        assert retrieve(client, retrieval="vector").status_code == 400
        assert retrieve(client, top_k=9).status_code == 422
        assert retrieve(client, top_k=1).json()["browser_prompt"]["included_sources"] == ["S1"]


def test_retrieve_without_evidence_answers_like_rag_and_sends_no_prompt(settings, monkeypatch):
    config = configured(settings, deepseek_api_key="server-test-only")
    add(config, "coffee.md", "# 咖啡\n日晒咖啡豆带来坚果和莓果风味。")
    monkeypatch.setattr(
        "app.engine.build_model", lambda server_settings: ScriptedToolModel(scenario="rag")
    )
    with TestClient(create_app(config)) as client:
        rag = client.post("/api/chat", json={"message": "quasarx999", "mode": "rag"}).json()
        result = retrieve(client, "quasarx999").json()
    assert result["sources"] == [] and result["browser_prompt"] is None
    assert result["answer"] == rag["answer"]
    assert "没有足够依据" in result["answer"]
    assert result["warnings"] == rag["warnings"]


def test_retrieve_says_that_history_is_not_used(settings):
    add(settings, "rag.md", "# RAG\nRAG 先检索原文证据，再生成回答。")
    history = [{"role": "user", "content": "RAG 是什么"}, {"role": "assistant", "content": "…[S1]"}]
    with TestClient(create_app(settings)) as client:
        result = retrieve(client, history=history).json()
    assert any("对话历史" in warning for warning in result["warnings"])
    assert "RAG 是什么" not in str(result["browser_prompt"]["messages"])


def test_prompt_is_bounded_for_the_small_context_window(settings):
    # Eight long Chinese passages cannot all fit a 4096-token window.
    for number in range(8):
        add(
            settings,
            f"long-{number}.md",
            f"# 长文 {number}\n"
            + f"检索增强生成第{number}篇，" * 3
            + "知识库回答需要依据原文证据。" * 55,
        )
    with TestClient(create_app(settings)) as client:
        result = retrieve(client, "检索增强生成需要什么证据？", top_k=8).json()
    prompt = result["browser_prompt"]
    assert len(result["sources"]) == 8
    included = prompt["included_sources"]
    # A prefix in rank order: the best passages are kept, the rest are only listed.
    assert included == [f"S{number}" for number in range(1, len(included) + 1)]
    assert 1 <= len(included) < 8
    estimated = sum(estimate_tokens(message["content"]) for message in prompt["messages"])
    assert estimated <= BROWSER_PROMPT_TOKENS
    assert BROWSER_PROMPT_TOKENS + BROWSER_MAX_OUTPUT_TOKENS < BROWSER_MODEL["context_window"]
    user = prompt["messages"][1]["content"]
    for source in result["sources"]:
        assert (f"[{source['id']}]" in user) == (source["id"] in included)
    assert set(prompt["truncated_sources"]) <= {included[-1]}
    warning = next(item for item in result["warnings"] if "4096" in item)
    assert f"{len(included)} 个" in warning and "8 个" in warning
    # Every retrieved passage is still returned in full for the reader to check.
    assert all(len(source["text"]) > 500 for source in result["sources"])


def test_token_estimate_is_conservative_for_chinese_and_never_zero():
    assert estimate_tokens("知识库回答需要依据原文证据") >= 13
    assert estimate_tokens("retrieval augmented generation") >= 8
    assert estimate_tokens("1234567890") == 10
    assert estimate_tokens("") == 0


def test_overlong_question_is_rejected_with_a_clear_message(settings):
    add(settings, "rag.md", "# RAG\nRAG 先检索原文证据，再生成回答。")
    with TestClient(create_app(settings)) as client:
        response = retrieve(client, "问" * (BROWSER_MAX_QUESTION_CHARS + 1))
        assert response.status_code == 400
        assert str(BROWSER_MAX_QUESTION_CHARS) in response.json()["detail"]
        assert retrieve(client, "RAG " + "问" * (BROWSER_MAX_QUESTION_CHARS - 4)).status_code == 200


def test_browser_citation_notes_match_the_server_side_wording():
    evidence = RunEvidence()
    evidence.register(
        [
            {
                "id": "c" * 32,
                "document_id": "d" * 32,
                "name": "a.md",
                "title": "A",
                "index": 0,
                "text": "正文",
            }
        ]
    )
    answer = finalize_citations("结论 [S1] [S9]", evidence)
    assert BROWSER_UNVERIFIED_MARKER in answer
    assert BROWSER_UNKNOWN_CITATION_WARNING in evidence.warnings


def test_disabled_switch_returns_a_clear_error_and_keeps_the_strict_policy(settings):
    config = configured(settings, allow_browser_model=False)
    add(config, "rag.md", "# RAG\nRAG 先检索原文证据，再生成回答。")
    with TestClient(create_app(config)) as client:
        response = retrieve(client)
        assert response.status_code == 403
        assert "浏览器模型" in response.json()["detail"]
        status = client.get("/api/status")
        assert status.json()["browser_model"] == {"enabled": False}
        for path in ("/", "/api/status", "/static/app.js", "/api/chat"):
            assert client.get(path).headers["content-security-policy"] == STRICT_CSP, path
        assert response.headers["content-security-policy"] == STRICT_CSP
        # Search is unaffected by the switch.
        assert (
            client.post("/api/chat", json={"message": "RAG", "mode": "search"}).status_code == 200
        )


def test_enabled_switch_widens_the_policy_by_exactly_the_documented_sources(settings):
    assert settings.allow_browser_model is True
    with TestClient(create_app(settings)) as client:
        assert client.get("/").headers["content-security-policy"] == BROWSER_CSP
        status = client.get("/api/status")
    assert status.headers["content-security-policy"] == BROWSER_CSP
    assert status.json()["browser_model"] == {
        "enabled": True,
        "label": "Qwen2.5 1.5B Instruct",
        "model_id": "Qwen2.5-1.5B-Instruct-q4f16_1-MLC",
        "fallback_model_id": "Qwen2.5-1.5B-Instruct-q4f32_1-MLC",
        "context_window": 4096,
        "max_question_chars": BROWSER_MAX_QUESTION_CHARS,
        "runtime": "/static/vendor/web-llm/index.js",
        "runtime_version": "0.2.89",
    }
    # Nothing that would let page scripts be injected or evaluated as text.
    for forbidden in (
        "'unsafe-eval'",
        "script-src 'self' 'unsafe-inline'",
        "blob:",
        " * ",
        "http:",
    ):
        assert forbidden not in BROWSER_CSP


def test_connect_sources_are_configurable_but_validated(settings):
    config = configured(settings, browser_model_connect_src="https://models.example.org")
    with TestClient(create_app(config)) as client:
        policy = client.get("/").headers["content-security-policy"]
    assert "connect-src 'self' https://models.example.org; " in policy
    assert "huggingface" not in policy
    for hostile in (
        "https://ok.example; script-src *",
        "*",
        "http://plain.example",
        "https://*",
        "'unsafe-inline'",
        "https://ok.example/path",
        "data:",
        "",
    ):
        with pytest.raises(ValidationError):
            configured(settings, browser_model_connect_src=hostile)


def test_retrieve_keeps_the_login_requirement_and_the_semaphore(settings):
    config = configured(settings, auth_required=True, max_concurrent_chats=1)
    add(config, "rag.md", "# RAG\nRAG 先检索原文证据，再生成回答。")
    AuthStore(KnowledgeStore(config.data_dir)).create_user("bob", "correct horse 1", "member")
    app = create_app(config)
    with TestClient(app) as client:
        assert retrieve(client).status_code == 401
        client.post("/api/auth/login", json={"username": "bob", "password": "correct horse 1"})
        assert retrieve(client).status_code == 200
        client.portal.call(app.state.chat_semaphore.acquire)
        assert retrieve(client).status_code == 429
        app.state.chat_semaphore.release()


def test_retrieve_keeps_the_request_timeout(settings, monkeypatch):
    add(settings, "rag.md", "# RAG\nRAG 先检索原文证据，再生成回答。")
    settings.request_timeout = 0.05
    app = create_app(settings)

    async def slow(*args, **kwargs):
        await asyncio.sleep(1)
        return []

    monkeypatch.setattr(app.state.engine.retriever, "search", slow)
    with TestClient(app) as client:
        assert retrieve(client).status_code == 504


def test_anonymous_guest_may_use_retrieve_and_a_visitor_key_is_ignored(settings, monkeypatch):
    config = configured(settings, auth_required=False, open_access_role="member")
    add(config, "rag.md", "# RAG\nRAG 先检索原文证据，再生成回答。")

    def forbidden(*args, **kwargs):
        raise AssertionError("retrieve must not build a chat model")

    monkeypatch.setattr("app.engine.build_model", forbidden)
    monkeypatch.setattr("app.engine.build_visitor_model", forbidden)
    key = "sk-visitor-AAAA1111bbbb2222"
    with TestClient(create_app(config)) as client:
        response = retrieve(client, visitor_key={"provider": "openai", "api_key": key})
    assert response.status_code == 200
    assert response.json()["browser_prompt"]["included_sources"] == ["S1"]
    assert key not in response.text
