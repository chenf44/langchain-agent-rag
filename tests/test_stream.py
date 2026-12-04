"""POST /api/chat/stream: the same turn as /api/chat, delivered as server-sent events."""

import asyncio
import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import PrivateAttr

from app.auth import AuthStore
from app.main import create_app
from app.store import KnowledgeStore
from tests.test_visitor_keys import VISITOR_KEY, add_document, configured

ANSWER_PARTS = ["普通 RAG ", "先检索原文，", "再生成回答。[S1] [S999]"]
PREAMBLE = "我先检索一下。"
LEAKY_ERROR = f"secret-upstream-error for key {VISITOR_KEY}"


class StreamingModel(BaseChatModel):
    """Scripted chat model that streams its answer in chunks (agent: tool call first)."""

    failure: str = ""  # "mid" raises after the first chunk, "hang" waits forever
    _calls: int = PrivateAttr(default=0)
    _cancelled: bool = PrivateAttr(default=False)

    @property
    def _llm_type(self):
        return "unit-test-streaming-model"

    def bind_tools(self, tools, **kwargs):
        return self

    def _script(self, messages) -> list[AIMessageChunk]:
        self._calls += 1
        if self._has_tools and not any(isinstance(m, ToolMessage) for m in messages):
            call = {
                "name": "search_knowledge",
                "args": json.dumps({"query": "RAG 检索"}),
                "id": "call-1",
                "index": 0,
                "type": "tool_call_chunk",
            }
            return [
                AIMessageChunk(content=PREAMBLE),
                AIMessageChunk(content="", tool_call_chunks=[call]),
            ]
        chunks = [AIMessageChunk(content=part) for part in ANSWER_PARTS]
        chunks[-1].usage_metadata = {"input_tokens": 20, "output_tokens": 10, "total_tokens": 30}
        return chunks

    _has_tools: bool = PrivateAttr(default=False)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        merged = None
        script = self._script(messages)
        if self.failure == "mid" and len(script) > 1:
            raise RuntimeError(LEAKY_ERROR)
        for chunk in script:
            merged = chunk if merged is None else merged + chunk
        message = AIMessage(**merged.model_dump(exclude={"type", "tool_call_chunks"}))
        return ChatResult(generations=[ChatGeneration(message=message)])

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        for index, chunk in enumerate(self._script(messages)):
            if index == 1 and self.failure == "mid":
                raise RuntimeError(LEAKY_ERROR)
            if index == 1 and self.failure == "hang":
                try:
                    await asyncio.sleep(30)
                except asyncio.CancelledError:
                    self._cancelled = True
                    raise
            yield ChatGenerationChunk(message=chunk)


def agent_model(**kwargs) -> StreamingModel:
    model = StreamingModel(**kwargs)
    model._has_tools = True
    return model


def parse(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.split("\n\n"):
        lines = [line for line in block.splitlines() if not line.startswith(":")]
        if not lines:
            continue
        assert lines[0].startswith("event: ") and lines[1].startswith("data: "), block
        assert len(lines) == 2
        events.append((lines[0][7:], json.loads(lines[1][6:])))
    return events


@pytest.fixture
def server(settings, monkeypatch):
    """App with a server model (a scripted streaming fake) and one document."""
    config = configured(settings, deepseek_api_key="not-a-real-key")
    add_document(config)
    holder = {"model": StreamingModel()}
    monkeypatch.setattr("app.engine.build_model", lambda _settings: holder["model"])
    app = create_app(config)
    app.state.holder = holder
    return app


def stream(client, **body):
    return client.post("/api/chat/stream", json={"message": "RAG 如何检索？", **body})


def without_duration(result: dict) -> dict:
    """A response without its timings, which differ between two runs."""
    steps = [{**step, "duration_ms": 0} for step in result["steps"]]
    return {**result, "duration_ms": 0, "steps": steps}


def test_rag_streams_sources_then_deltas_then_final(server):
    with TestClient(server) as client:
        response = stream(client, mode="rag")
        plain = client.post("/api/chat", json={"message": "RAG 如何检索？", "mode": "rag"})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-accel-buffering"] == "no"
    events = parse(response.text)
    names = [name for name, _ in events]
    assert names == ["sources", "delta", "delta", "delta", "final"]
    assert events[0][1]["sources"][0]["id"] == "S1"
    deltas = [data["text"] for name, data in events if name == "delta"]
    assert deltas == ANSWER_PARTS
    final = events[-1][1]
    # Deltas are the raw answer; final has citations checked ([S999] is not a source).
    assert "".join(deltas).strip() == "".join(ANSWER_PARTS).strip()
    assert "[S999]" not in final["answer"] and "来源未验证" in final["answer"]
    assert final["usage"] == {"input_tokens": 20, "output_tokens": 10}
    assert plain.status_code == 200
    assert without_duration(final) == without_duration(plain.json())


def test_agent_streams_steps_and_answer_text(server):
    server.state.holder["model"] = agent_model()
    with TestClient(server) as client:
        response = stream(client, mode="agent")
        server.state.holder["model"] = agent_model()
        plain = client.post("/api/chat", json={"message": "RAG 如何检索？", "mode": "agent"})
    events = parse(response.text)
    names = [name for name, _ in events]
    assert names[-1] == "final" and "error" not in names
    steps = [data for name, data in events if name == "step"]
    assert [step["name"] for step in steps] == ["search_knowledge"]
    # Text after the last step is the answer; text before it preceded a tool call.
    last_step = max(index for index, name in enumerate(names) if name == "step")
    before = "".join(data["text"] for name, data in events[:last_step] if name == "delta")
    after = "".join(data["text"] for name, data in events[last_step:] if name == "delta")
    assert before == PREAMBLE
    assert after == "".join(ANSWER_PARTS)
    final = events[-1][1]
    assert final["steps"] == steps
    assert final["sources"][0]["cited"] is True
    assert final["usage"]["output_tokens"] == 10
    assert without_duration(final) == without_duration(plain.json())


@pytest.mark.parametrize("mode", ["rag", "agent"])
def test_visitor_failure_mid_stream_is_one_fixed_error_event(settings, monkeypatch, mode):
    add_document(settings)
    models = []

    def build(_settings, visitor):
        models.append(visitor.api_key.get_secret_value())
        model = agent_model(failure="mid") if mode == "agent" else StreamingModel(failure="mid")
        return model

    monkeypatch.setattr("app.engine.build_visitor_model", build)
    body = {"mode": mode, "visitor_key": {"provider": "deepseek", "api_key": VISITOR_KEY}}
    with TestClient(create_app(settings)) as client:
        response = stream(client, **body)
        plain = client.post("/api/chat", json={"message": "RAG 如何检索？", **body})
    assert response.status_code == 200
    events = parse(response.text)
    errors = [data for name, data in events if name == "error"]
    assert len(errors) == 1 and events[-1][0] == "error"
    assert "final" not in [name for name, _ in events]
    assert errors[0] == {"status": plain.status_code, "detail": plain.json()["detail"]}
    assert "DeepSeek" in errors[0]["detail"]
    assert VISITOR_KEY not in response.text and VISITOR_KEY[-8:] not in response.text
    assert "secret-upstream-error" not in response.text
    assert models == [VISITOR_KEY, VISITOR_KEY]


def test_visitor_key_never_appears_in_the_stream(settings, monkeypatch):
    add_document(settings)
    monkeypatch.setattr("app.engine.build_visitor_model", lambda _s, _v: StreamingModel())
    with TestClient(create_app(settings)) as client:
        for mode in ("rag", "agent"):
            visitor = {"provider": "openai", "api_key": VISITOR_KEY}
            response = stream(client, mode=mode, visitor_key=visitor)
            assert response.status_code == 200
            assert parse(response.text)[-1][0] == "final"
            assert VISITOR_KEY not in response.text


def test_guards_return_plain_http_errors(settings, server):
    # 401: sign-in required.
    config = configured(settings, auth_required=True)
    AuthStore(KnowledgeStore(config.data_dir)).create_user("bob", "correct horse 1", "member")
    with TestClient(create_app(config)) as client:
        response = stream(client, mode="rag")
        assert response.status_code == 401
        assert response.headers["content-type"].startswith("application/json")
    # 403: visitor keys switched off; 503: no server model.
    closed = configured(settings, allow_visitor_keys=False)
    with TestClient(create_app(closed)) as client:
        visitor = {"provider": "openai", "api_key": VISITOR_KEY}
        response = stream(client, mode="rag", visitor_key=visitor)
        assert response.status_code == 403
        assert VISITOR_KEY not in response.text
        assert stream(client, mode="rag").status_code == 503
    with TestClient(server) as client:
        # 422: validation; 400: a selected document that does not exist.
        assert stream(client, mode="rag", top_k=99).status_code == 422
        response = stream(client, mode="rag", document_ids=["0" * 32])
        assert response.status_code == 400
        # 429: no free slot.
        client.portal.call(server.state.chat_semaphore.acquire)
        try:
            for _ in range(server.state.settings.max_concurrent_chats - 1):
                client.portal.call(server.state.chat_semaphore.acquire)
            response = stream(client, mode="rag")
        finally:
            for _ in range(server.state.settings.max_concurrent_chats):
                server.state.chat_semaphore.release()
        assert response.status_code == 429
        assert response.json()["detail"].startswith("并发问答已达上限")


def test_timeout_mid_stream_is_an_error_event(server):
    server.state.settings.request_timeout = 1.5
    server.state.holder["model"] = StreamingModel(failure="hang")
    with TestClient(server) as client:
        response = stream(client, mode="rag")
    events = parse(response.text)
    assert [name for name, _ in events] == ["sources", "delta", "error"]
    assert events[-1][1] == {"status": 504, "detail": "请求超时；请缩小问题或文档范围后重试"}
    assert server.state.holder["model"]._cancelled
    assert not server.state.chat_semaphore.locked()


def test_heartbeat_while_waiting(server, monkeypatch):
    monkeypatch.setattr("app.main.HEARTBEAT_SECONDS", 0.05)
    server.state.settings.request_timeout = 1.5
    server.state.holder["model"] = StreamingModel(failure="hang")
    with TestClient(server) as client:
        response = stream(client, mode="rag")
    assert ": keep-alive\n\n" in response.text


def test_client_disconnect_cancels_the_model_and_frees_the_slot(settings, monkeypatch):
    config = configured(settings, deepseek_api_key="not-a-real-key", max_concurrent_chats=1)
    add_document(config)
    model = StreamingModel(failure="hang")
    monkeypatch.setattr("app.engine.build_model", lambda _settings: model)
    app = create_app(config)
    body = json.dumps({"message": "RAG 如何检索？", "mode": "rag"}).encode()
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/api/chat/stream",
        "raw_path": b"/api/chat/stream",
        "query_string": b"",
        "root_path": "",
        "headers": [
            (b"host", b"testserver"),
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
        ],
        "client": ("127.0.0.1", 50000),
        "server": ("testserver", 80),
    }

    async def run():
        pending = [{"type": "http.request", "body": body, "more_body": False}]
        gone = asyncio.Event()
        received = []

        async def receive():
            if pending:
                return pending.pop(0)
            await gone.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            received.append(message)
            if b"event: delta" in message.get("body", b""):
                gone.set()  # the visitor closes the page after the first text

        await asyncio.wait_for(app(scope, receive, send), 5)
        for _ in range(100):
            if not app.state.chat_semaphore.locked():
                break
            await asyncio.sleep(0.01)
        return received

    received = asyncio.run(run())
    assert received[0]["status"] == 200
    assert model._cancelled
    assert not app.state.chat_semaphore.locked()


@pytest.mark.parametrize("mode", ["search", "retrieve"])
def test_search_and_retrieve_emit_only_final(server, mode):
    with TestClient(server) as client:
        response = stream(client, mode=mode)
        plain = client.post("/api/chat", json={"message": "RAG 如何检索？", "mode": mode})
    events = parse(response.text)
    assert [name for name, _ in events] == ["final"]
    assert without_duration(events[0][1]) == without_duration(plain.json())
    assert server.state.holder["model"]._calls == 0


def test_empty_scope_streams_the_fixed_answer(server):
    with TestClient(server) as client:
        response = stream(client, mode="rag", metadata_filter={"tags": ["不存在的标签"]})
    events = parse(response.text)
    assert [name for name, _ in events] == ["final"]
    assert events[0][1]["scope_documents"] == 0
    assert server.state.holder["model"]._calls == 0
