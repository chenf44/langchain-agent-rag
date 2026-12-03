"""Regressions found by an independent read-only implementation review."""

import asyncio
import io
import threading

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from ollama import ResponseError
from pydantic import PrivateAttr
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, EncodedStreamObject, NameObject

from app.engine import ChatEngine
from app.ingest import DocumentError, parse_document
from app.main import create_app
from app.retrieval import Retriever
from app.schemas import ChatRequest
from app.store import KnowledgeStore


def test_full_store_can_restart_even_when_demo_seeding_fails(settings):
    settings.max_documents = 1
    store = KnowledgeStore(settings.data_dir, max_documents=1)
    store.add_document(
        parse_document("own.md", "# 自己的资料\n已有资料应能访问。".encode(), settings)
    )
    settings.seed_samples = True
    with TestClient(create_app(settings)) as client:
        result = client.get("/api/status").json()
        assert result["documents"] == 1
        assert "未能全部载入" in result["notice"]
        assert client.get("/api/documents").status_code == 200


def test_search_preserves_literal_source_syntax(client):
    original = "# 原文保真\n合同索引保留 [S42]，这不是应用生成的来源编号。"
    client.post("/api/documents", files={"file": ("literal.md", original.encode())})
    response = client.post("/api/chat", json={"message": "原文保真 合同索引"}).json()
    assert "[S42]" in response["answer"]
    assert response["sources"][0]["text"] == original
    assert not any("模型生成" in warning for warning in response["warnings"])


def test_chunked_oversize_body_is_413(app):
    async def run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:

            async def chunks():
                yield b"x" * 128_500
                yield b"x" * 128_500

            response = await client.post(
                "/api/chat", content=chunks(), headers={"Content-Type": "application/json"}
            )
            assert response.status_code == 413
            assert "请求内容过大" in response.json()["detail"]

    asyncio.run(run())


def test_unsupported_pdf_filter_is_actionable(client):
    writer = PdfWriter()
    page = writer.add_blank_page(width=72, height=72)
    stream = EncodedStreamObject()
    stream._data = b"BT (test) Tj ET"
    stream[NameObject("/Filter")] = NameObject("/UnsupportedFilter")
    page[NameObject("/Contents")] = writer._add_object(stream)
    data = io.BytesIO()
    writer.write(data)
    response = client.post("/api/documents", files={"file": ("bad.pdf", data.getvalue())})
    assert response.status_code == 400
    assert "无法解析 PDF" in response.json()["detail"]


def make_comment_pdf(page_count, bytes_per_page):
    writer = PdfWriter()
    for _ in range(page_count):
        page = writer.add_blank_page(width=72, height=72)
        stream = DecodedStreamObject()
        stream.set_data(b"%" + b"x" * bytes_per_page + b"\n")
        page[NameObject("/Contents")] = writer._add_object(stream.flate_encode())
    data = io.BytesIO()
    writer.write(data)
    return data.getvalue()


def test_pdf_cumulative_expansion_budget(settings, monkeypatch):
    monkeypatch.setattr("app.ingest.PDF_STREAM_LIMIT", 200)
    monkeypatch.setattr("app.ingest.PDF_DOCUMENT_STREAM_LIMIT", 250)
    with pytest.raises(DocumentError, match="累计解压"):
        parse_document("comments.pdf", make_comment_pdf(3, 100), settings)


def test_pdf_decoder_rejects_single_compressed_expansion(settings, monkeypatch):
    monkeypatch.setattr("app.ingest.PDF_STREAM_LIMIT", 200)
    with pytest.raises(DocumentError, match="无法解析"):
        parse_document("compressed.pdf", make_comment_pdf(1, 2000), settings)


@pytest.mark.parametrize(
    "error,status,needle",
    [
        (ConnectionError("private details"), 502, "无法连接"),
        (ResponseError("private details", status_code=404), 502, "ollama pull"),
        (ResponseError("private details", status_code=429), 429, "限流"),
    ],
)
def test_ollama_errors_are_actionable_and_redacted(client, app, monkeypatch, error, status, needle):
    async def fail(body):
        raise error

    monkeypatch.setattr(app.state.engine, "answer", fail)
    response = client.post("/api/chat", json={"message": "test"})
    assert response.status_code == status
    assert needle in response.json()["detail"]
    assert "private details" not in response.text


def test_slow_index_rebuild_does_not_block_timeout_and_runs_once(settings, monkeypatch):
    store = KnowledgeStore(settings.data_dir)
    store.add_document(parse_document("test.md", b"# RAG\nRAG evidence", settings))
    started = threading.Event()
    release = threading.Event()
    calls = []
    original = store.indexed_chunks

    def slow_index():
        calls.append(1)
        started.set()
        release.wait(2)
        return original()

    monkeypatch.setattr(store, "indexed_chunks", slow_index)
    retriever = Retriever(store, settings)

    async def run():
        try:
            # The heavy rebuild runs off the event loop, so a request timeout still fires.
            with pytest.raises(TimeoutError):
                async with asyncio.timeout(0.1):
                    await retriever.search("RAG")
            assert started.is_set()
            # Searches arriving during the rebuild wait for it instead of starting their own.
            waiting = asyncio.gather(*(retriever.search("RAG") for _ in range(3)))
            await asyncio.sleep(0.05)
            release.set()
            results = await waiting
            assert all(result and result[0]["text"].startswith("# RAG") for result in results)
            assert len(calls) == 1
        finally:
            release.set()

    asyncio.run(run())


class RepeatingModel(BaseChatModel):
    _calls: int = PrivateAttr(default=0)

    @property
    def _llm_type(self):
        return "offline-budget-model"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self._calls += 1
        message = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "search_knowledge",
                    "args": {"query": "RAG"},
                    "id": f"t{self._calls}",
                    "type": "tool_call",
                }
            ],
            usage_metadata={"input_tokens": 20, "output_tokens": 10, "total_tokens": 30},
        )
        return ChatResult(generations=[ChatGeneration(message=message)])


def test_hard_tool_budget_keeps_completed_usage(settings, monkeypatch):
    settings = settings.__class__(
        **{
            **settings.model_dump(),
            "deepseek_api_key": "test-only",
            "max_tool_calls": 1,
            "max_agent_steps": 30,
        },
        _env_file=None,
    )
    store = KnowledgeStore(settings.data_dir)
    store.add_document(parse_document("rag.md", b"# RAG\nRAG evidence", settings))
    model = RepeatingModel()
    monkeypatch.setattr("app.engine.build_model", lambda config: model)
    response = asyncio.run(
        ChatEngine(store, Retriever(store, settings), settings).answer(
            ChatRequest(message="RAG", mode="agent")
        )
    )
    assert "工具调用上限" in response.answer
    assert len(response.steps) == 1
    assert model._calls == 2
    assert response.usage == {"input_tokens": 40, "output_tokens": 20}
