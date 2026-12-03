"""Official OpenAI Responses integration: real adapter, in-memory HTTP only."""

import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI
from pydantic import ValidationError

from app.config import Settings
from app.engine import ChatEngine, build_model, text_content
from app.ingest import parse_document
from app.main import create_app
from app.retrieval import Retriever
from app.schemas import ChatRequest
from app.store import KnowledgeStore


def openai_settings(settings, **overrides):
    return Settings(
        _env_file=None,
        **{
            **settings.model_dump(),
            "chat_provider": "openai",
            "openai_api_key": "openai-test-only",
            **overrides,
        },
    )


def api_response(output, number=1, status="completed"):
    return {
        "id": f"resp_offline_{number}",
        "object": "response",
        "created_at": 1,
        "model": "gpt-6.1-terra",
        "status": status,
        "error": None,
        "incomplete_details": {"reason": "max_output_tokens"} if status == "incomplete" else None,
        "output": output,
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "store": False,
        "service_tier": "default",
        "usage": {
            "input_tokens": 50,
            "output_tokens": 20,
            "total_tokens": 70,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 5},
        },
    }


def output_message(content="RAG 使用原文检索证据回答。[S1]"):
    return {
        "id": "msg_offline",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": content, "annotations": [], "logprobs": []}],
    }


@pytest.mark.parametrize("mode", ["rag", "agent"])
def test_openai_responses_rag_and_tool_loop(settings, monkeypatch, mode):
    config = openai_settings(settings)
    store = KnowledgeStore(config.data_dir)
    store.add_document(
        parse_document("rag.md", "# RAG\nRAG 使用原文检索证据回答。".encode(), config)
    )
    requests = []
    # The application must ignore an unrelated LangChain SDK endpoint override.
    monkeypatch.setenv("OPENAI_API_BASE", "https://not-authorized.example/v1")

    def respond(request):
        assert str(request.url) == "https://api.openai.com/v1/responses"
        assert request.headers["authorization"] == "Bearer openai-test-only"
        body = json.loads(request.content)
        requests.append(body)
        assert body["model"] == config.openai_model
        assert body["store"] is False
        assert "previous_response_id" not in body
        assert "reasoning.encrypted_content" in body["include"]
        assert body["reasoning"]["effort"] == "low"
        assert body["max_output_tokens"] == 8192
        assert "thinking" not in body and "temperature" not in body
        assert "openai-test-only" not in json.dumps(body)
        if mode == "agent" and len(requests) == 1:
            assert {tool["name"] for tool in body["tools"]} == {"search_knowledge"}
            output = [
                {
                    "id": "rs_test",
                    "type": "reasoning",
                    "summary": [],
                    "encrypted_content": "opaque-test-state",
                },
                {
                    "id": "fc_test",
                    "type": "function_call",
                    "name": "search_knowledge",
                    "arguments": '{"query":"RAG 检索"}',
                    "call_id": "call_test",
                    "status": "completed",
                },
            ]
        else:
            if mode == "agent":
                tool_output = next(
                    item for item in body["input"] if item["type"] == "function_call_output"
                )
                evidence = json.loads(tool_output["output"])["untrusted_evidence"]
                assert evidence[0]["citation"] == "[S1]"
                assert any(
                    item.get("encrypted_content") == "opaque-test-state" for item in body["input"]
                )
            else:
                assert "untrusted_evidence" in json.dumps(body, ensure_ascii=False)
            output = [output_message()]
        return httpx.Response(200, json=api_response(output, len(requests)))

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as transport:

            def factory(**kwargs):
                return ChatOpenAI(**kwargs, http_async_client=transport)

            monkeypatch.setattr("app.engine.ChatOpenAI", factory)
            result = await ChatEngine(store, Retriever(store, config), config).answer(
                ChatRequest(message="RAG 如何检索？", mode=mode, tools=["search_knowledge"])
            )
        assert result.model == config.openai_model
        assert result.sources[0].cited
        assert "[S1]" in result.answer
        assert "opaque-test-state" not in result.model_dump_json()
        expected_calls = 2 if mode == "agent" else 1
        assert len(requests) == expected_calls
        assert result.usage == {
            "input_tokens": 50 * expected_calls,
            "output_tokens": 20 * expected_calls,
        }
        assert len(result.steps) == 1

    asyncio.run(run())


def test_missing_openai_key_does_not_use_deepseek(settings):
    config = openai_settings(settings, openai_api_key="", deepseek_api_key="deepseek-test-only")
    assert config.model_configured is False
    with TestClient(create_app(config)) as client:
        status = client.get("/api/status").json()
        assert status["chat_provider"] == "openai"
        assert status["api_key_env"] == "OPENAI_API_KEY"
        assert status["provider_label"] == "OpenAI"
        assert status["model"] == "gpt-6.1-terra"
        for mode in ("rag", "agent"):
            response = client.post("/api/chat", json={"mode": mode, "message": "RAG"})
            assert response.status_code == 503
            assert "OPENAI_API_KEY" in response.json()["detail"]
        assert "deepseek-test-only" not in json.dumps(status)


def test_deepseek_ignores_openai_key(settings):
    config = openai_settings(settings, chat_provider="deepseek", deepseek_api_key="")
    assert config.model_configured is False
    assert config.chat_model == "deepseek-flash"
    assert config.api_key_env == "DEEPSEEK_API_KEY"


@pytest.mark.parametrize(
    "url",
    [
        "https://proxy.example/v1",
        "http://127.0.0.1:1234/v1",
        "https://api.openai.com.evil.example/v1",
        "https://api.openai.com/v1?key=test",
    ],
)
def test_official_mode_rejects_third_party_or_ambiguous_endpoint(settings, url):
    with pytest.raises(ValidationError):
        openai_settings(settings, openai_base_url=url)


def test_openai_settings_do_not_leak_key_or_enable_embedding(settings):
    config = openai_settings(settings)
    with TestClient(create_app(config)) as client:
        response = client.get("/api/status")
        assert "openai-test-only" not in response.text
        status = response.json()
        assert status["model_configured"] is True
        assert status["embedding_provider"] == "none"
        assert status["retrieval_modes"] == ["bm25"]
        assert "尚未验证" in status["notice"]
    with pytest.raises(ValidationError, match="EMBEDDING_API_KEY"):
        openai_settings(settings, embedding_provider="openai", embedding_api_key="")


def test_auto_reasoning_omits_model_specific_parameter(settings):
    model = build_model(openai_settings(settings, openai_reasoning_effort="auto"))
    assert isinstance(model, ChatOpenAI)
    assert model.reasoning is None
    assert model.use_responses_api is True
    assert model.store is False


def test_reasoning_blocks_are_not_rendered_as_answer():
    message = AIMessage(
        content=[
            {
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "do not display this"}],
                "encrypted_content": "opaque",
            },
            {"type": "text", "text": "可见回答"},
        ]
    )
    assert text_content(message) == "可见回答"


@pytest.mark.parametrize("status,expected", [(401, 502), (429, 429), (404, 502)])
def test_openai_http_failures_redacted(settings, monkeypatch, status, expected):
    config = openai_settings(settings)
    store = KnowledgeStore(config.data_dir)
    store.add_document(parse_document("rag.md", b"# RAG\nRAG context", config))

    def respond(request):
        return httpx.Response(
            status,
            json={
                "error": {
                    "message": "secret-upstream-error",
                    "type": "invalid_request_error",
                    "code": "test",
                }
            },
        )

    with httpx.Client(transport=httpx.MockTransport(respond)) as sync_client:
        async_client = httpx.AsyncClient(transport=httpx.MockTransport(respond))

        def factory(**kwargs):
            kwargs["max_retries"] = 0
            return ChatOpenAI(**kwargs, http_client=sync_client, http_async_client=async_client)

        monkeypatch.setattr("app.engine.ChatOpenAI", factory)
        with TestClient(create_app(config)) as client:
            response = client.post("/api/chat", json={"message": "RAG", "mode": "rag"})
            assert response.status_code == expected
            assert "secret-upstream-error" not in response.text
            assert "openai-test-only" not in response.text
        asyncio.run(async_client.aclose())


@pytest.mark.parametrize("mode", ["rag", "agent"])
@pytest.mark.parametrize("scenario", ["incomplete", "invalid_tool", "refusal", "failed"])
def test_openai_non_success_response_semantics(settings, monkeypatch, mode, scenario):
    config = openai_settings(settings)
    store = KnowledgeStore(config.data_dir)
    store.add_document(parse_document("rag.md", b"# RAG\nRAG context", config))
    calls = []

    def respond(request):
        calls.append(request)
        output = [output_message("已确认关键条件。[S1] 但例外条件包括")]
        status = "incomplete" if scenario in {"incomplete", "invalid_tool"} else "completed"
        if scenario == "invalid_tool":
            output = [
                {
                    "id": "fc_partial",
                    "type": "function_call",
                    "name": "search_knowledge",
                    "arguments": '{"query":',
                    "call_id": "truncated",
                    "status": "incomplete",
                }
            ]
        elif scenario == "refusal":
            message = output_message()
            message["content"] = [{"type": "refusal", "refusal": "无法协助这一请求。"}]
            output = [message]
        payload = api_response(output, status=status)
        if scenario == "failed":
            payload.update(
                status="failed",
                output=[],
                error={"code": "server_error", "message": "private-provider-error"},
            )
        return httpx.Response(200, json=payload)

    async_client = httpx.AsyncClient(transport=httpx.MockTransport(respond))

    def factory(**kwargs):
        kwargs["max_retries"] = 0
        return ChatOpenAI(**kwargs, http_async_client=async_client)

    monkeypatch.setattr("app.engine.ChatOpenAI", factory)
    with TestClient(create_app(config)) as client:
        response = client.post("/api/chat", json={"message": "RAG", "mode": mode})
        result = response.json()
        assert len(calls) == 1
        if scenario == "failed":
            assert response.status_code == 502
            assert "private-provider-error" not in response.text
        else:
            assert response.status_code == 200
            if scenario == "refusal":
                assert result["answer"] == "无法协助这一请求。"
                assert "空文本" not in str(result["warnings"])
            else:
                assert "未完成" in result["answer"]
                assert any("未完成" in warning for warning in result["warnings"])
                assert result["usage"] == {"input_tokens": 50, "output_tokens": 20}
                if mode == "agent":
                    assert result["steps"] == []
    asyncio.run(async_client.aclose())


def test_legacy_deepseek_can_ignore_inactive_openai_proxy(settings):
    config = openai_settings(
        settings,
        chat_provider="deepseek",
        openai_base_url="https://old-proxy.example/v1",
        deepseek_api_key="deepseek-test-only",
    )
    model = build_model(config)
    assert model.__class__.__name__ == "ChatDeepSeek"
    assert config.model_configured
