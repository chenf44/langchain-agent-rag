import asyncio
import json

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr

from app.engine import ChatEngine, RunEvidence, finalize_citations, make_tools, resolve_scope
from app.ingest import parse_document
from app.retrieval import Retriever
from app.schemas import ChatRequest
from app.store import KnowledgeStore


class ScriptedToolModel(BaseChatModel):
    """Exercises the REAL create_agent graph with deterministic model responses."""

    _tools: list = PrivateAttr(default_factory=list)
    _observed: list = PrivateAttr(default_factory=list)
    scenario: str = "search"

    @property
    def _llm_type(self):
        return "unit-test-scripted-tool-model"

    def bind_tools(self, tools, **kwargs):
        self._tools = tools
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self._observed.append(messages)
        results = [message for message in messages if isinstance(message, ToolMessage)]
        if self.scenario == "rag":
            answer = AIMessage(content="RAG 先检索再生成回答。[S1] [S999]")
        elif self.scenario == "unavailable_tool":
            if not results:
                answer = AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "shell",
                            "args": {"command": "ls"},
                            "id": "bad-tool",
                            "type": "tool_call",
                        }
                    ],
                )
            else:
                answer = AIMessage(content="当前知识库没有足够依据。")
        elif self.scenario == "loop" or not results:
            answer = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_knowledge",
                        "args": {"query": "RAG 检索"},
                        "id": f"call-{len(results)}",
                        "type": "tool_call",
                    }
                ],
            )
        elif self.scenario == "context" and len(results) == 1:
            chunk_id = json.loads(results[0].content)["untrusted_evidence"][0]["chunk_id"]
            answer = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "read_chunk",
                        "args": {"chunk_id": chunk_id},
                        "id": "read-1",
                        "type": "tool_call",
                    }
                ],
            )
        else:
            answer = AIMessage(
                content="普通 RAG 先检索，Agent 可按需调用工具。[S1]",
                usage_metadata={"input_tokens": 20, "output_tokens": 10, "total_tokens": 30},
            )
        return ChatResult(generations=[ChatGeneration(message=answer)])


@pytest.fixture
def system(settings):
    store = KnowledgeStore(settings.data_dir)
    doc = parse_document(
        "rag.md",
        "# RAG\n普通 RAG 先检索，然后依据原文生成回答。Agent 可以选择工具。".encode(),
        settings,
    )
    store.add_document(doc)
    # Keep SecretStr validated even when replacing the test-only model credential.
    configured = settings.__class__(
        **{**settings.model_dump(), "deepseek_api_key": "not-a-real-key"}, _env_file=None
    )
    retriever = Retriever(store, configured)
    return store, retriever, configured, ChatEngine(store, retriever, configured)


@pytest.mark.parametrize(
    "scenario,steps",
    [("search", ["search_knowledge"]), ("context", ["search_knowledge", "read_chunk"])],
)
def test_real_langchain_agent_calls_tools_and_cites(system, monkeypatch, scenario, steps):
    _, _, _, engine = system
    model = ScriptedToolModel(scenario=scenario)
    monkeypatch.setattr("app.engine.build_model", lambda settings: model)
    result = asyncio.run(
        engine.answer(ChatRequest(message="RAG 和 Agent 如何配合？", mode="agent"))
    )
    assert [step.name for step in result.steps] == steps
    assert result.sources[0].cited is True
    assert "[S1]" in result.answer
    assert result.usage["output_tokens"] == 10
    assert "shell" not in {tool.name for tool in model._tools}


def test_rag_unknown_citations_are_not_presented_as_valid(system, monkeypatch):
    _, _, _, engine = system
    monkeypatch.setattr(
        "app.engine.build_model", lambda settings: ScriptedToolModel(scenario="rag")
    )
    result = asyncio.run(engine.answer(ChatRequest(message="RAG 检索", mode="rag")))
    assert "[S999]" not in result.answer
    assert "来源未验证" in result.answer
    assert result.sources[0].cited is True
    assert any("不存在" in warning for warning in result.warnings)


def test_agent_recursion_budget_retains_evidence(system, monkeypatch):
    _, _, settings, engine = system
    settings.max_agent_steps = 4
    settings.max_tool_calls = 1
    monkeypatch.setattr(
        "app.engine.build_model", lambda settings: ScriptedToolModel(scenario="loop")
    )
    result = asyncio.run(engine.answer(ChatRequest(message="RAG 检索", mode="agent")))
    assert "步数上限" in result.answer
    assert len(result.steps) == 1
    assert len(result.sources) >= 1


def test_unregistered_tool_cannot_execute(system, monkeypatch):
    _, _, _, engine = system
    model = ScriptedToolModel(scenario="unavailable_tool")
    monkeypatch.setattr("app.engine.build_model", lambda settings: model)
    result = asyncio.run(
        engine.answer(ChatRequest(message="RAG", mode="agent", tools=["search_knowledge"]))
    )
    assert result.steps == []
    errors = [
        message for call in model._observed for message in call if isinstance(message, ToolMessage)
    ]
    assert errors and "shell" in errors[0].content


def test_read_and_list_tools_respect_document_scope(system):
    store, retriever, settings, _ = system
    permitted = store.list_documents()[0]
    hidden = store.add_document(
        parse_document("secret.md", "# 私有\n不在本次检索范围内。".encode(), settings)
    )[0]
    evidence = RunEvidence()
    request = ChatRequest(message="RAG", mode="agent", document_ids=[permitted["id"]])
    scope = resolve_scope(store, request)
    tools = {
        tool.name: tool for tool in make_tools(store, retriever, settings, request, evidence, scope)
    }

    async def run():
        listing = json.loads(await tools["list_documents"].ainvoke({}))
        assert {doc["id"] for doc in listing["documents"]} == {permitted["id"]}
        hidden_chunk = store.chunks([hidden["id"]])[0]
        result = await tools["read_chunk"].ainvoke({"chunk_id": hidden_chunk["id"]})
        assert "只能读取" in result
        await tools["search_knowledge"].ainvoke({"query": "RAG"})
        assert all(source.document_id == permitted["id"] for source in evidence.sources.values())

    asyncio.run(run())


def test_empty_evidence_does_not_allow_fake_citation():
    evidence = RunEvidence()
    result = finalize_citations("我找到了答案 [S1]", evidence)
    assert "[S1]" not in result
    assert evidence.warnings
