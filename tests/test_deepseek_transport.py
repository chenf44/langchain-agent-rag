"""Verify actual ChatDeepSeek wire payloads without contacting a model service."""

import asyncio
import json

import httpx
from langchain_deepseek import ChatDeepSeek

from app.engine import ChatEngine
from app.ingest import parse_document
from app.retrieval import Retriever
from app.schemas import ChatRequest
from app.store import KnowledgeStore


def test_deepseek_agent_serializes_tools_and_consumes_citations(settings, monkeypatch):
    config = settings.__class__(
        **{**settings.model_dump(), "deepseek_api_key": "offline-test-only"}, _env_file=None
    )
    store = KnowledgeStore(settings.data_dir)
    store.add_document(
        parse_document("context.md", "# RAG\nRAG 先检索原文再生成回答。".encode(), settings)
    )
    requests = []

    def respond(request):
        assert request.url.host == "api.deepseek.com"
        assert request.url.path.endswith("/chat/completions")
        body = json.loads(request.content)
        requests.append(body)
        if len(requests) == 1:
            message = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_search_1",
                        "type": "function",
                        "function": {
                            "name": "search_knowledge",
                            "arguments": '{"query":"RAG 检索"}',
                        },
                    }
                ],
            }
            reason = "tool_calls"
        else:
            tool_results = [message for message in body["messages"] if message["role"] == "tool"]
            assert tool_results
            evidence = json.loads(tool_results[0]["content"])["untrusted_evidence"]
            assert evidence[0]["citation"] == "[S1]"
            assert "RAG 先检索" in evidence[0]["text"]
            message = {"role": "assistant", "content": "先检索原文，再基于片段生成回答。[S1]"}
            reason = "stop"
        return httpx.Response(
            200,
            json={
                "id": f"test-completion-{len(requests)}",
                "object": "chat.completion",
                "created": 1,
                "model": "deepseek-flash",
                "choices": [{"index": 0, "message": message, "finish_reason": reason}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 15, "total_tokens": 65},
            },
        )

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as transport:

            def model_factory(**kwargs):
                return ChatDeepSeek(**kwargs, http_async_client=transport)

            monkeypatch.setattr("app.engine.ChatDeepSeek", model_factory)
            result = await ChatEngine(store, Retriever(store, config), config).answer(
                ChatRequest(message="RAG 如何使用？", mode="agent", tools=["search_knowledge"])
            )
        assert result.sources[0].cited
        assert result.usage == {"input_tokens": 100, "output_tokens": 30}
        assert len(result.steps) == 1
        assert len(requests) == 2
        for body in requests:
            assert body["model"] == "deepseek-flash"
            assert body["thinking"] == {"type": "disabled"}
            assert {item["function"]["name"] for item in body["tools"]} == {"search_knowledge"}
            assert "offline-test-only" not in json.dumps(body)

    asyncio.run(run())
