"""Real-browser check of the metadata filter in 「检索范围」; self-contained and offline.

uv run python -m scripts.browser_metadata_filter
uv run python -m scripts.browser_metadata_filter --executable-path /path/to/chrome --output shots/

Starts a throwaway server on a temporary DATA_DIR (never the project's data) with sign-in
required. The server's answer model is an in-memory fake that scripts the Agent's tool
calls and records what it was sent, and the browser model is a stub runtime, so no
provider is contacted, nothing is downloaded and the key below is a made-up test string.

What is checked is the narrowing itself: with a value chosen, every mode (本地检索, RAG,
Agent and its three tools, RAG with the browser model) only ever shows, and only ever
sends to a model, documents that match. The fake model's wording says nothing about a
real model.
"""

import argparse
import json
import tempfile
from pathlib import Path

import httpx
from langchain_deepseek import ChatDeepSeek
from playwright.sync_api import expect, sync_playwright

import app.engine as engine
from app.auth import AuthStore
from app.engine import EMPTY_SCOPE_ANSWER, EMPTY_SCOPE_WARNING
from app.store import KnowledgeStore
from scripts.browser_answer_models import (
    PASSWORD,
    ask,
    open_config,
    open_with_stub,
    serve,
    streamed,
    stub_calls,
)

SERVER_KEY = "sk-server-side-only-filter-check"
QUESTION = "检索流程是什么？"
HOSTILE = '<img src=x onerror="window.__injected = true">'
# Every body contains the question's words, so only the filter decides what is found.
DOCUMENTS = {
    "plain.md": "# 无元数据\n\n这篇文档没有 front matter。检索流程在这里也有描述。PLAINBODY\n",
    "agent.md": (
        "---\ndomain: Agent\nlevel: 基础\ntags: [agents, tools]\nowner: {team: core}\n"
        "_raw: internal\n---\n# Agent 循环\n\nAgent 按需调用工具，检索流程由模型决定。AGENTBODY\n"
    ),
    "rag.md": (
        "---\ndomain: Retrieval\nlevel: 基础\ntags: [rag, agents]\n---\n"
        "# RAG 基础\n\nRAG 的检索流程是先检索再生成。RAGBODY\n"
    ),
    "hybrid.md": (
        "---\ndomain: Retrieval\nlevel: 进阶\ntags: [rag]\n"
        f"note: '{HOSTILE}'\n---\n# 混合检索\n\n混合检索的检索流程合并两种排序。HYBRIDBODY\n"
    ),
}
# Six values of 120 CJK characters: a valid filter, but over 6000 bytes once URL-encoded.
LONG_VALUES = ["标" * 119 + str(index) for index in range(6)]
DOCUMENTS["long.md"] = (
    "---\nlabels: [" + ", ".join(LONG_VALUES) + "]\n---\n# 长标签\n\n这里也写了检索流程。LONGBODY\n"
)
MARKERS = {
    "plain.md": "PLAINBODY",
    "agent.md": "AGENTBODY",
    "rag.md": "RAGBODY",
    "hybrid.md": "HYBRIDBODY",
}
RETRIEVAL = {"rag.md", "hybrid.md"}  # the documents with domain: Retrieval


class ScriptedModel:
    """Stands in for the server's answer model: plain answers, and a fixed Agent script.

    Agent turn: call search_knowledge and list_documents, then read_chunk on the first
    hit, then answer. A request to rewrite a follow-up question gets the question back.
    Every request body is kept so the check can see what a model was given.
    """

    def __init__(self):
        self.calls: list[dict] = []

    def seen(self, start: int = 0) -> str:
        """Everything sent to the model since call number `start`, as one text."""
        return json.dumps(self.calls[start:], ensure_ascii=False)

    def tool_results(self, start: int = 0) -> dict[str, str]:
        """Tool name → what that tool returned, from the latest Agent turn."""
        names, results = {}, {}
        for message in self.calls[-1]["messages"] if len(self.calls) > start else []:
            for call in message.get("tool_calls") or []:
                names[call["id"]] = call["function"]["name"]
            if message["role"] == "tool":
                results[names[message["tool_call_id"]]] = message["content"]
        return results

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.calls.append(body)
        results = {
            message["tool_call_id"]: message["content"]
            for message in body["messages"]
            if message["role"] == "tool"
        }

        def call(identifier, name, arguments):
            function = {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}
            return {"id": identifier, "type": "function", "function": function}

        calls = []
        if body.get("tools") and not results:
            calls = [
                call("call-search", "search_knowledge", {"query": QUESTION}),
                call("call-list", "list_documents", {}),
            ]
        elif body.get("tools") and "call-read" not in results:
            try:
                first = json.loads(results["call-search"])["untrusted_evidence"][0]
                calls = [call("call-read", "read_chunk", {"chunk_id": first["chunk_id"]})]
            except (ValueError, KeyError, IndexError):
                calls = []  # the search found nothing: answer without reading
        rewrite = "可独立检索" in str(body["messages"][0].get("content"))
        answer = QUESTION if rewrite else "筛选范围内的回答。[S1]"
        message = {"role": "assistant", "content": "" if calls else answer}
        if calls:
            message["tool_calls"] = calls
        choice = {
            "index": 0,
            "message": message,
            "finish_reason": "tool_calls" if calls else "stop",
        }
        reply = {
            "id": "chat_check",
            "object": "chat.completion",
            "created": 1,
            "model": body["model"],
            "choices": [choice],
            "usage": {"prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40},
        }
        # The page's answer stream asks the provider for a streamed reply.
        return streamed(reply, 0) if body.get("stream") else httpx.Response(200, json=reply)

    def install(self):
        client = httpx.AsyncClient(transport=httpx.MockTransport(self))

        def build(**kwargs):
            kwargs["max_retries"] = 0
            return ChatDeepSeek(**kwargs, http_async_client=client)

        engine.ChatDeepSeek = build


def sign_in(page, username):
    page.locator("#login-username").fill(username)
    page.locator("#login-password").fill(PASSWORD)
    page.locator("#login-submit").click()
    expect(page.locator("#user-menu")).to_be_visible()
    page.wait_for_load_state("networkidle")


def upload(page, names):
    page.locator("#file-input").set_input_files(
        [
            {"name": name, "mimeType": "text/markdown", "buffer": DOCUMENTS[name].encode()}
            for name in names
        ]
    )
    expect(page.locator("#upload-summary")).to_contain_text(f"处理完成。 已导入 {len(names)} 个")
    page.locator("#clear-upload-results").click()
    page.locator('#upload-dialog .dialog-footer [data-close-dialog="upload-dialog"]').click()
    page.wait_for_load_state("networkidle")


def group(page, key):
    return page.locator("#scope-filter-groups > details").filter(
        has=page.locator(".facet-key", has_text=key)
    )


def value_row(page, key, value):
    return (
        group(page, key)
        .locator(".facet-value")
        .filter(has=page.locator(".facet-value-text", has_text=value))
    )


def open_scope(page):
    open_config(page)
    details = page.locator("#scope-details")
    if details.get_attribute("open") is None:
        details.locator("> summary").click()
    expect(page.locator("#scope-details .scope-mode")).to_be_visible()


def answered(page, count):
    """Wait for turn number `count` to finish; returns it."""
    turn = page.locator(".chat-turn").nth(count - 1)
    expect(turn.locator(".turn-meta")).to_be_visible(timeout=15000)
    return turn


def source_names(turn):
    return set(
        turn.locator(".source-card .source-metadata > span:first-child").evaluate_all(
            "items => items.map(item => item.textContent)"
        )
    )


def assert_only(text, allowed, label):
    """`text` may contain the bodies of the allowed documents and of no other."""
    for name, marker in MARKERS.items():
        assert (marker in text) == (name in allowed), f"{label}: {name} {marker in text}"


def no_overflow(page):
    assert page.evaluate(
        "document.documentElement.scrollWidth <= document.documentElement.clientWidth"
    ), "horizontal overflow"


def shot(page, output, name):
    if output:
        page.evaluate("window.scrollTo(0, 0)")
        page.screenshot(path=str(output / name), full_page=True)
        card = page.locator("#workspace-config")
        if card.is_visible():
            card.screenshot(path=str(output / name.replace("filter-", "filter-config-")))


def check_desktop(browser, url, model, output):
    """Administrator at 1440 px: the whole flow, in every mode."""
    page, watch, _ = open_with_stub(browser, url, width=1440, height=1000)
    sign_in(page, "admin")
    chats = watch.chat_bodies
    turns = 0

    # Nothing to filter on: the block is absent for an empty library and for documents
    # without front matter.
    open_scope(page)
    expect(page.locator("#scope-filter")).to_be_hidden()
    upload(page, ["plain.md"])
    expect(page.locator("[data-document-count]").first).to_have_text("1")
    expect(page.locator("#scope-filter")).to_be_hidden()
    upload(page, ["agent.md", "rag.md", "hybrid.md"])
    expect(page.locator("[data-document-count]").first).to_have_text("4")

    # Facets appear: one closed group per key; internal and nested keys are not offered.
    block = page.locator("#scope-filter")
    expect(block).to_be_visible()
    keys = page.locator("#scope-filter-groups .facet-key").all_text_contents()
    assert set(keys) == {"domain", "level", "tags", "note"}, keys
    assert keys[-1] == "note", keys  # free text, one value per document, comes last
    assert page.locator("#scope-filter-groups > details[open]").count() == 0
    expect(group(page, "domain").locator(".facet-summary")).to_have_text("2 个取值")
    expect(page.locator("#scope-filter-status")).to_have_text(
        "1 篇文档没有可筛选的元数据，启用筛选后不会被检索。"
    )
    expect(page.locator("#scope-filter-clear")).to_be_hidden()
    expect(page.locator("#composer-summary-label")).to_have_text("关键词检索 · 全部文档")
    expect(page.locator("#composer-summary-filter")).to_be_hidden()
    # Metadata is shown as text: the hostile value is a label, not an element.
    group(page, "note").locator("> summary").click()
    expect(value_row(page, "note", "<img")).to_contain_text(HOSTILE)
    assert block.locator("img, script").count() == 0
    group(page, "note").locator("> summary").click()

    # Choosing a value, with the keyboard.
    group(page, "domain").locator("> summary").focus()
    page.keyboard.press("Enter")
    retrieval = value_row(page, "domain", "Retrieval")
    expect(retrieval).to_contain_text("2 篇")
    retrieval.locator("input").focus()
    page.keyboard.press("Space")
    expect(retrieval.locator("input")).to_be_checked()
    expect(retrieval.locator("input")).to_be_focused()  # ticking does not rebuild the list
    expect(page.locator("#scope-filter-status")).to_have_text(
        "有 2 篇文档符合筛选条件。另有 1 篇文档没有可筛选的元数据，筛选后不会被检索。"
    )
    expect(group(page, "domain").locator(".facet-summary")).to_have_text("已选 1 · 2 个取值")
    expect(page.locator("#scope-summary")).to_have_text("全部文档 · 筛选 1 项")
    expect(page.locator("#composer-summary-label")).to_have_text("关键词检索 · 全部文档")
    expect(page.locator("#composer-summary-filter")).to_have_text("筛选 1 项")
    expect(page.locator("#scope-help")).to_contain_text("只检索符合下方筛选的文档")
    expect(page.locator("#scope-filter-clear")).to_be_visible()
    previews = [r.url for r in watch.requests if "/api/documents?metadata_filter=" in r.url]
    assert previews and "Retrieval" in previews[-1]
    shot(page, output, "filter-chosen-1440.png")

    # 本地检索: only matching documents come back, and the turn says what applied.
    page.locator("#mode-search").click()
    ask(page, QUESTION)
    turns += 1
    turn = answered(page, turns)
    assert chats()[-1]["metadata_filter"] == {"domain": ["Retrieval"]}
    assert chats()[-1]["mode"] == "search" and chats()[-1]["document_ids"] == []
    assert source_names(turn) == RETRIEVAL, source_names(turn)
    expect(turn.locator(".turn-meta")).to_contain_text("筛选 domain＝Retrieval")
    expect(turn.locator(".turn-meta")).to_contain_text("范围 2 篇文档")
    assert model.calls == []

    # RAG with the server's (fake) model: the model is only given matching text.
    page.locator("#mode-rag").click()
    ask(page, QUESTION)
    turns += 1
    turn = answered(page, turns)
    assert chats()[-1]["mode"] == "rag"
    assert chats()[-1]["metadata_filter"] == {"domain": ["Retrieval"]}
    assert source_names(turn) == RETRIEVAL
    expect(turn.locator(".answer-text")).to_contain_text("筛选范围内的回答")
    assert len(model.calls) == 2  # the follow-up rewrite and the answer
    assert_only(model.seen(), RETRIEVAL, "rag prompt")

    # Agent: all three tools work inside the same scope.
    before = len(model.calls)
    page.locator("#mode-agent").click()
    ask(page, QUESTION)
    turns += 1
    turn = answered(page, turns)
    assert chats()[-1]["mode"] == "agent"
    assert chats()[-1]["metadata_filter"] == {"domain": ["Retrieval"]}
    assert sorted(chats()[-1]["tools"]) == ["list_documents", "read_chunk", "search_knowledge"]
    assert source_names(turn) == RETRIEVAL
    expect(turn.locator(".trace-details summary")).to_contain_text("3 项")
    results = model.tool_results(before)
    assert set(results) == {"search_knowledge", "list_documents", "read_chunk"}, set(results)
    listing = json.loads(results["list_documents"])
    assert {doc["name"] for doc in listing["documents"]} == RETRIEVAL and listing["total"] == 2
    assert_only(results["search_knowledge"], RETRIEVAL, "search_knowledge")
    read = {item["name"] for item in json.loads(results["read_chunk"])["untrusted_evidence"]}
    assert read and read <= RETRIEVAL, read
    assert_only(model.seen(before), RETRIEVAL, "agent messages")

    # Two keys narrow further (AND); two values of one key widen within it (OR).
    open_scope(page)
    group(page, "level").locator("> summary").click()
    value_row(page, "level", "进阶").locator("input").check()
    expect(page.locator("#scope-filter-status")).to_contain_text("有 1 篇文档符合筛选条件。")
    expect(page.locator("#scope-summary")).to_have_text("全部文档 · 筛选 2 项")
    page.locator("#mode-search").click()
    ask(page, QUESTION)
    turns += 1
    turn = answered(page, turns)
    assert chats()[-1]["metadata_filter"] == {"domain": ["Retrieval"], "level": ["进阶"]}
    assert source_names(turn) == {"hybrid.md"}
    value_row(page, "level", "进阶").locator("input").uncheck()
    expect(page.locator("#scope-filter-status")).to_contain_text("有 2 篇文档符合筛选条件。")

    # RAG with the browser model: the server only retrieves ("retrieve"), still filtered,
    # and the prompt handed to the browser model holds matching text only.
    page.locator("#answer-model").select_option("browser")
    page.locator("#browser-model-load").click()
    expect(page.locator("#browser-model-status")).to_contain_text("已就绪", timeout=15000)
    page.locator("#mode-rag").click()
    before = len(model.calls)
    ask(page, QUESTION)
    turns += 1
    turn = answered(page, turns)
    assert chats()[-1]["mode"] == "retrieve"
    assert chats()[-1]["metadata_filter"] == {"domain": ["Retrieval"]}
    assert source_names(turn) == RETRIEVAL
    prompt = json.dumps(stub_calls(page)["completions"][-1], ensure_ascii=False)
    assert_only(prompt, RETRIEVAL, "browser prompt")
    assert len(model.calls) == before  # no server model in this mode
    expect(turn.locator(".turn-meta")).to_contain_text("范围 2 篇文档")
    page.locator("#answer-model").select_option("server")

    # Selected documents ∩ filter can be empty: sending is blocked, nothing widens.
    open_scope(page)
    page.locator('input[name="scope-mode"][value="selected"]').check()
    page.locator("#scope-list label").filter(has_text="无元数据").locator("input").check()
    expect(page.locator("#scope-filter-status")).to_contain_text(
        "当前检索范围内没有文档符合筛选条件；发送时不会自动扩大到全部文档。"
    )
    sent = len(chats())
    ask(page, QUESTION)
    expect(page.locator("#composer-error")).to_contain_text("没有文档符合元数据筛选条件")
    expect(page.locator("#question")).to_have_value(QUESTION)
    assert len(chats()) == sent
    # Adding a matching document to the selection makes it one.
    page.locator("#scope-list label").filter(has_text="RAG 基础").locator("input").check()
    expect(page.locator("#scope-filter-status")).to_contain_text(
        "勾选的文档中有 1 篇符合筛选条件。"
    )
    page.locator("#mode-search").click()
    ask(page, QUESTION)
    turns += 1
    turn = answered(page, turns)
    assert len(chats()[-1]["document_ids"]) == 2
    assert source_names(turn) == {"rag.md"}
    open_scope(page)
    page.locator('input[name="scope-mode"][value="all"]').check()

    # Narrow to the one Agent document, then delete it from another session.
    value_row(page, "domain", "Retrieval").locator("input").uncheck()
    value_row(page, "domain", "Agent").locator("input").check()
    expect(page.locator("#scope-filter-status")).to_contain_text("有 1 篇文档符合筛选条件。")
    with httpx.Client(base_url=url, trust_env=False) as other:
        login = other.post("/api/auth/login", json={"username": "admin", "password": PASSWORD})
        assert login.status_code == 200
        documents = other.get("/api/documents").json()["documents"]
        agent = next(doc for doc in documents if doc["name"] == "agent.md")
        assert other.delete(f"/api/documents/{agent['id']}").json() == {"deleted": True}

    # This page has not refreshed yet, so it sends. The server finds an empty scope and
    # answers with the fixed text: no retrieval, no model call, no other document.
    for mode in ("rag", "agent", "search"):
        before = len(model.calls)
        page.locator(f"#mode-{mode}").click()
        ask(page, QUESTION)
        turns += 1
        turn = answered(page, turns)
        assert chats()[-1]["metadata_filter"] == {"domain": ["Agent"]}
        expect(turn.locator(".answer-text")).to_have_text(EMPTY_SCOPE_ANSWER)
        expect(turn.locator(".response-warning")).to_have_text(EMPTY_SCOPE_WARNING)
        assert turn.locator(".source-card").count() == 0
        expect(turn.locator(".turn-meta")).to_contain_text("未调用语言模型")
        expect(turn.locator(".turn-meta")).to_contain_text("范围 0 篇文档")
        expect(turn.locator(".turn-meta")).not_to_contain_text("服务器模型")
        expect(turn).not_to_contain_text("扩大检索范围")
        assert len(model.calls) == before, mode
    shot(page, output, "filter-empty-answer-1440.png")

    # After a refresh the value is gone from the library, but it stays chosen and
    # visible, and sending is blocked. Only the visitor can untick it.
    page.locator('.nav-item[data-view="library"]').click()
    page.locator("#refresh-library").click()
    expect(page.locator(".toast").last).to_contain_text("共 3 篇文档")
    page.locator('.nav-item[data-view="workspace"]').click()
    gone = value_row(page, "domain", "Agent")
    expect(gone).to_be_visible()
    expect(gone.locator("input")).to_be_checked()
    expect(gone.locator(".facet-count")).to_have_text("0 篇 · 已不在知识库")
    expect(page.locator("#scope-summary")).to_have_text("全部文档 · 筛选 1 项")
    expect(page.locator("#composer-summary-filter")).to_have_text("筛选 1 项")
    expect(page.locator("#scope-filter-status")).to_contain_text(
        "当前检索范围内没有文档符合筛选条件；发送时不会自动扩大到全部文档。"
    )
    sent = len(chats())
    ask(page, QUESTION)
    expect(page.locator("#composer-error")).to_contain_text("没有文档符合元数据筛选条件")
    assert len(chats()) == sent
    page.locator(".toast .icon-button").click()
    shot(page, output, "filter-vanished-1440.png")
    # A key that disappears entirely is kept the same way.
    with httpx.Client(base_url=url, trust_env=False) as other:
        other.post("/api/auth/login", json={"username": "admin", "password": PASSWORD})
        documents = other.get("/api/documents").json()["documents"]
        hybrid = next(doc for doc in documents if doc["name"] == "hybrid.md")
        value_row(page, "domain", "Agent").locator("input").uncheck()
        group(page, "note").locator("> summary").click()
        value_row(page, "note", "<img").locator("input").check()
        expect(page.locator("#scope-filter-status")).to_contain_text("有 1 篇文档符合筛选条件。")
        assert other.delete(f"/api/documents/{hybrid['id']}").json() == {"deleted": True}
    page.locator('.nav-item[data-view="library"]').click()
    page.locator("#refresh-library").click()
    expect(page.locator(".toast").last).to_contain_text("共 2 篇文档")
    page.locator('.nav-item[data-view="workspace"]').click()
    expect(group(page, "note").locator(".facet-summary")).to_have_text("已选 1 · 已不在知识库")
    expect(value_row(page, "note", "<img").locator("input")).to_be_checked()
    sent = len(chats())
    ask(page, QUESTION)
    expect(page.locator("#composer-error")).to_contain_text("没有文档符合元数据筛选条件")
    assert len(chats()) == sent

    # Clearing the filter removes the field from the next request.
    page.locator("#scope-filter-clear").click()
    expect(page.locator("#scope-summary")).to_have_text("全部文档")
    expect(page.locator("#composer-summary-filter")).to_be_hidden()
    expect(page.locator("#scope-help")).to_have_text("检索知识库中的所有文档。")
    expect(page.locator("#scope-filter-clear")).to_be_hidden()
    assert group(page, "note").count() == 0
    ask(page, QUESTION)
    turns += 1
    turn = answered(page, turns)
    assert "metadata_filter" not in chats()[-1]
    assert source_names(turn) == {"plain.md", "rag.md"}
    expect(turn.locator(".turn-meta")).not_to_contain_text("范围")

    # The document preview lists the metadata as text, without internal keys.
    upload(page, ["hybrid.md"])
    page.locator('.nav-item[data-view="library"]').click()
    page.locator(".document-title", has_text="混合检索").click()
    metadata = page.locator("#preview-body .preview-metadata")
    expect(metadata).to_be_visible()
    rows = metadata.locator("dl > div").evaluate_all(
        "rows => rows.map(row => [row.querySelector('dt').textContent, row.querySelector('dd').textContent])"
    )
    assert rows == [
        ["domain", "Retrieval"],
        ["level", "进阶"],
        ["tags", "rag"],
        ["note", HOSTILE],
    ], rows
    assert metadata.locator("img, script").count() == 0
    shot(page, output, "filter-preview-1440.png")
    page.locator('#preview-dialog .dialog-footer [data-close-dialog="preview-dialog"]').click()
    page.locator(".document-title", has_text="无元数据").click()
    expect(page.locator("#preview-body .preview-chunk").first).to_be_visible()
    assert page.locator("#preview-body .preview-metadata").count() == 0
    page.locator('#preview-dialog .dialog-footer [data-close-dialog="preview-dialog"]').click()

    # A filter too long for a URL has no match preview, and the page says so instead of
    # sending a request the server would refuse. The question still carries the filter.
    upload(page, ["long.md"])
    page.locator('.nav-item[data-view="workspace"]').click()
    open_scope(page)
    group(page, "labels").locator("> summary").click()
    boxes = group(page, "labels").locator(".facet-value input")
    expect(boxes).to_have_count(6)
    for index in range(6):
        boxes.nth(index).check()
    expect(page.locator("#scope-filter-status")).to_have_text(
        "筛选条件较多，无法预览匹配数量；发送时服务器仍会应用筛选。"
    )
    previews = [r for r in watch.responses if "/api/documents?metadata_filter=" in r.url]
    assert previews and all(response.status == 200 for response in previews)
    assert max(len(response.url) for response in previews) < 6100
    ask(page, QUESTION)
    turns += 1
    turn = answered(page, turns)
    assert sorted(chats()[-1]["metadata_filter"]["labels"]) == LONG_VALUES
    assert source_names(turn) == {"long.md"}
    expect(turn.locator(".turn-meta")).to_contain_text("范围 1 篇文档")
    assert len(turn.locator(".turn-filter").text_content()) < 130  # shortened, not a wall of text
    no_overflow(page)
    page.locator("#scope-filter-clear").click()
    with httpx.Client(base_url=url, trust_env=False) as other:
        other.post("/api/auth/login", json={"username": "admin", "password": PASSWORD})
        documents = other.get("/api/documents").json()["documents"]
        long = next(doc for doc in documents if doc["name"] == "long.md")
        assert other.delete(f"/api/documents/{long['id']}").json() == {"deleted": True}

    assert page.evaluate("window.__injected") is None
    no_overflow(page)
    watch.assert_clean(allowed_statuses=[401])
    page.close()


def check_phone(browser, url, output):
    """A member at 390 px: the filter lives in the panel that opens from 更改."""
    page, watch, _ = open_with_stub(browser, url, width=390, height=844)
    sign_in(page, "member")
    expect(page.locator("#workspace-config")).to_be_hidden()
    expect(page.locator("#composer-summary-label")).to_have_text("关键词检索 · 全部文档")
    open_scope(page)
    expect(page.locator("#scope-filter")).to_be_visible()
    assert page.locator("#scope-filter-groups > details[open]").count() == 0
    group(page, "tags").locator("> summary").click()
    row = value_row(page, "tags", "rag")
    box = row.bounding_box()
    assert box and box["height"] >= 40, box  # a comfortable touch target
    row.locator("input").check()
    expect(page.locator("#scope-filter-status")).to_contain_text("有 2 篇文档符合筛选条件。")
    expect(page.locator("#scope-filter-status")).to_contain_text("另有 1 篇文档没有可筛选的元数据")
    no_overflow(page)
    shot(page, output, "filter-panel-390.png")
    page.locator("#config-close").click()
    expect(page.locator("#workspace-config")).to_be_hidden()
    # With the panel closed the composer still says that a filter applies.
    chip = page.locator("#composer-summary-filter")
    expect(chip).to_have_text("筛选 1 项")
    # ... in full: the label beside it may be shortened, the filter never is, and the
    # send button keeps its one line.
    assert chip.evaluate("item => item.scrollWidth <= item.clientWidth"), "filter chip cut off"
    assert page.locator("#send-button").bounding_box()["height"] <= 44
    page.locator("#mode-search").click()
    ask(page, QUESTION)
    turn = answered(page, 1)
    assert watch.chat_bodies()[-1]["metadata_filter"] == {"tags": ["rag"]}
    assert source_names(turn) == {"rag.md", "hybrid.md"}
    expect(turn.locator(".turn-meta")).to_contain_text("范围 2 篇文档")
    no_overflow(page)
    shot(page, output, "filter-answer-390.png")
    # The summary opens the panel again, where the choice is still ticked.
    page.locator("#composer-summary").click()
    expect(page.locator("#workspace-config")).to_be_visible()
    expect(value_row(page, "tags", "rag").locator("input")).to_be_checked()
    assert page.evaluate("window.__injected") is None
    watch.assert_clean(allowed_statuses=[401])
    page.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--channel", default="chrome")
    parser.add_argument("--executable-path", help="Use this browser binary instead of a channel")
    parser.add_argument("--output", type=Path, help="Directory for screenshots (optional)")
    args = parser.parse_args()
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
    model = ScriptedModel()
    model.install()
    launch = (
        {"executable_path": args.executable_path}
        if args.executable_path
        else {"channel": args.channel}
    )
    with tempfile.TemporaryDirectory(prefix="zhiyu-browser-check-") as scratch:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True, **launch)
            with serve(
                Path(scratch),
                "team",
                seed_samples=False,
                auth_required=True,
                deepseek_api_key=SERVER_KEY,
            ) as (url, settings):
                accounts = AuthStore(KnowledgeStore(settings.data_dir))
                accounts.create_user("admin", PASSWORD, "admin")
                accounts.create_user("member", PASSWORD, "member")
                check_desktop(browser, url, model, args.output)
                check_phone(browser, url, args.output)
            browser.close()
    print(
        json.dumps(
            {
                "status": "passed",
                "model_calls": len(model.calls),
                "screenshots": str(args.output) if args.output else None,
                "coverage": [
                    "hidden-without-filterable-metadata",
                    "facets-listed-closed-by-default",
                    "keyboard-selection",
                    "documents-without-metadata-counted",
                    "search-rag-agent-retrieve-narrowed",
                    "agent-tools-share-the-scope",
                    "model-only-sees-matching-text",
                    "selection-and-filter-intersect",
                    "empty-scope-fixed-answer-no-model-call",
                    "vanished-value-and-key-stay-chosen-and-block-sending",
                    "clear-removes-the-field",
                    "metadata-rendered-as-text",
                    "filter-too-long-for-a-url-has-no-preview",
                    "no-console-errors-or-csp-violations",
                    "1440px",
                    "390px",
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
