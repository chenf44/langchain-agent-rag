"""Real-browser check of the 「向量模型」 choice; self-contained and offline.

uv run python -m scripts.browser_embedding_models
uv run python -m scripts.browser_embedding_models --executable-path /path/to/chrome \
    --output shots/ --data-root /some/scratch/dir

Starts throwaway servers on a scratch DATA_DIR (never the project's data) and points the
embedding and chat adapters at in-memory fakes, so no key leaves this machine and no
provider is contacted. The keys below are made-up test strings. The fake embedding
endpoint returns keyword vectors, so rankings here say nothing about a real model.
"""

import argparse
import json
import tempfile
from pathlib import Path

import httpx
from langchain_openai import OpenAIEmbeddings
from playwright.sync_api import expect, sync_playwright

import app.retrieval as retrieval
from app.auth import AuthStore
from app.store import KnowledgeStore
from scripts.browser_answer_models import (
    PASSWORD,
    FakeProviders,
    Watch,
    ask,
    open_with_stub,
    option_values,
    serve,
)

EMBEDDING_KEY = "sk-embed-check-CCCC3333dddd4444"
ANSWER_KEY = "sk-answer-check-EEEE5555ffff6666"
DEEPSEEK_KEY = "sk-deepseek-check-GGGG7777hhhh"
SERVER_EMBEDDING_KEY = "sk-server-embedding-only-0000"
STORAGE_ENTRY = "zhiyu.visitor-embedding-key"
ANSWER_STORAGE_ENTRY = "zhiyu.visitor-api-key"
SMALL = "visitor:openai:text-embedding-3-small"
LARGE = "visitor:openai:text-embedding-3-large"
ALL_MODES = ["bm25", "vector", "hybrid"]


class FakeEmbeddings:
    """Stands in for every embeddings endpoint inside the server process."""

    def __init__(self):
        self.calls: list[tuple[str, str, str, int]] = []  # (host, key, model, inputs)
        self.status = 200

    def keys(self) -> list[str]:
        return [key for _, key, _, _ in self.calls]

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        key = request.headers["authorization"].removeprefix("Bearer ")
        body = json.loads(request.content)
        assert request.url.path.endswith("/embeddings"), request.url
        self.calls.append((request.url.host, key, body["model"], len(body["input"])))
        if self.status != 200:
            error = {"message": f"upstream echo {key}", "type": "test", "code": "test"}
            return httpx.Response(self.status, json={"error": error})
        data = [
            {
                "object": "embedding",
                "index": index,
                "embedding": [
                    1.0 if "RAG" in text else 0.1,
                    1.0 if "Agent" in text else 0.1,
                    1.0 if "BM25" in text else 0.1,
                    0.3,
                ],
            }
            for index, text in enumerate(body["input"])
        ]
        usage = {"prompt_tokens": 1, "total_tokens": 1}
        return httpx.Response(
            200, json={"object": "list", "data": data, "model": body["model"], "usage": usage}
        )

    def install(self):
        client = httpx.AsyncClient(transport=httpx.MockTransport(self))

        def build(**kwargs):
            kwargs["max_retries"] = 0
            return OpenAIEmbeddings(**kwargs, http_async_client=client)

        retrieval.OpenAIEmbeddings = build


def stored(page, entry=STORAGE_ENTRY):
    return page.evaluate(f"window.localStorage.getItem('{entry}')")


def page_text(page):
    return page.evaluate("document.documentElement.innerText")


def shot(page, output, name):
    """A full-page screenshot plus a close-up of the workbench configuration card."""
    if output:
        page.evaluate("window.scrollTo(0, 0)")
        page.screenshot(path=str(output / name), full_page=True)
        card = page.locator("#workspace-config")
        if card.is_visible():
            card.screenshot(path=str(output / name.replace("embedding-", "embedding-config-")))


def check_guest_instance(browser, url, embeddings, providers, output):
    """The public demo: anonymous read-only visitor, no server key, no server embedder."""
    page = browser.new_page(
        viewport={"width": 1280, "height": 900}, device_scale_factor=1, reduced_motion="reduce"
    )
    watch = Watch(page)
    page.goto(url, wait_until="networkidle")
    status = page.evaluate("fetch('/api/status').then(response => response.json())")
    offered = status["embedding_models"]
    assert offered["server"] is None and offered["visitor"]["enabled"] is True
    assert status["retrieval_modes"] == ["bm25"]

    # The option list follows /api/status; "none" is the default and only BM25 is offered.
    assert option_values(page, "#embedding-model") == ["none", SMALL, LARGE]
    expect(page.locator("#embedding-model")).to_have_value("none")
    assert option_values(page, "#retrieval") == ["bm25"]
    expect(page.locator("#embedding-key-form")).to_be_hidden()
    # Before choosing: whose key and who pays, in one visible line; what it is used for
    # and roughly how much text, one click (or Enter) behind it.
    summary = page.locator("#embedding-cost-summary")
    expect(summary).to_be_visible()
    expect(summary).to_contain_text("文档片段会发给 OpenAI，费用由你承担")
    note = page.locator("#embedding-cost-note")
    expect(note).to_be_hidden()
    summary.focus()
    page.keyboard.press("Enter")
    expect(note).to_be_visible()
    expect(note).to_contain_text("你的 API Key 会被用来为知识库文本生成向量")
    expect(note).to_contain_text(f"{status['documents']} 篇文档、{status['chunks']} 个片段")
    expect(note).to_contain_text("OpenAI")
    assert offered["library_chars"] > 0
    watch.assert_clean()
    shot(page, output, "embedding-none-1280.png")

    # Choosing a model enables vector and hybrid retrieval; the mode itself is not touched.
    page.locator("#embedding-model").select_option(SMALL)
    assert option_values(page, "#retrieval") == ALL_MODES
    expect(page.locator("#retrieval")).to_have_value("bm25")
    # The option is the bare model name; its group says whose key pays for it.
    expect(page.locator("#embedding-model option:checked")).to_have_text("text-embedding-3-small")
    expect(page.locator("#embedding-model optgroup")).to_have_attribute(
        "label", "用我的 OpenAI API Key"
    )
    expect(page.locator("#embedding-model-help")).to_contain_text("OpenAI text-embedding-3-small")
    expect(page.locator("#embedding-mode-hint")).to_contain_text("仍是关键词检索")
    expect(page.locator("#embedding-key-form")).to_be_visible()
    key_input = page.locator("#embedding-api-key")
    expect(key_input).to_be_visible()
    expect(key_input).to_be_focused()
    expect(key_input).to_have_attribute("type", "password")
    expect(key_input).to_have_attribute("autocomplete", "off")
    expect(page.locator("#embedding-key-reuse")).to_be_hidden()
    expect(page.locator("#embedding-key-help")).to_contain_text("不提供向量模型")
    expect(page.locator("#embedding-key-help")).to_contain_text("DeepSeek")
    expect(page.locator("#embedding-key-help")).to_contain_text("Claude")

    # With BM25 still selected nothing about the key is needed or sent.
    ask(page, "BM25 是什么？")
    expect(page.locator(".chat-turn .answer-text").last).to_contain_text("匹配片段")
    assert "visitor_embedding" not in watch.chat_bodies()[-1]
    assert embeddings.calls == []

    # Hybrid without a key: nothing is sent and the question is kept.
    page.locator("#retrieval").select_option("hybrid")
    expect(page.locator("#embedding-mode-hint")).to_be_hidden()
    sent = len(watch.chat_bodies())
    ask(page, "RAG 是什么？")
    expect(page.locator("#composer-error")).to_contain_text("向量模型")
    expect(key_input).to_be_focused()
    expect(page.locator("#question")).to_have_value("RAG 是什么？")
    key_input.fill("有 空格 的 密钥")
    expect(page.locator("#embedding-key-error")).to_contain_text("格式不正确")
    page.locator("#send-button").click()
    assert len(watch.chat_bodies()) == sent and embeddings.calls == []

    # The key travels only in the body of the chat request; pasted whitespace is dropped.
    key_input.fill(f"  {EMBEDDING_KEY}\n")
    expect(page.locator("#embedding-key-error")).to_be_hidden()
    page.locator("#send-button").click()
    turn = page.locator(".chat-turn").last
    expect(turn.locator(".answer-text")).to_contain_text("匹配片段")
    body = watch.chat_bodies()[-1]
    assert body["mode"] == "search" and body["retrieval"] == "hybrid"
    assert body["visitor_embedding"] == {
        "provider": "openai",
        "model": "text-embedding-3-small",
        "api_key": EMBEDDING_KEY,
    }
    assert "visitor_key" not in body
    assert {(host, key, model) for host, key, model, _ in embeddings.calls} == {
        ("api.openai.com", EMBEDDING_KEY, "text-embedding-3-small")
    }
    # First use: the question, then every chunk of the library in bounded batches.
    counts = [count for *_, count in embeddings.calls]
    assert counts[0] == 1 and sum(counts[1:]) == status["chunks"] and max(counts) <= 32
    first_use = len(counts)
    expect(turn.locator(".turn-meta")).to_contain_text("混合检索")
    expect(turn.locator(".turn-meta")).to_contain_text(
        "OpenAI text-embedding-3-small · 我的 API Key"
    )
    expect(turn.locator(".answer-disclaimer")).to_contain_text("OpenAI text-embedding-3-small")
    assert EMBEDDING_KEY not in page_text(page)
    assert EMBEDDING_KEY not in page.evaluate("document.documentElement.outerHTML")
    assert EMBEDDING_KEY not in page.url
    watch.assert_key_only_in_chat_bodies(EMBEDDING_KEY)
    shot(page, output, "embedding-own-key-1280.png")

    # The next question only embeds the question: the vectors are cached on the server.
    ask(page, "Agent 如何调用工具？")
    expect(page.locator(".chat-turn").last.locator(".answer-text")).to_contain_text("匹配片段")
    assert [count for *_, count in embeddings.calls[first_use:]] == [1]

    # Remember off (the default): memory only.
    expect(page.locator("#embedding-remember")).not_to_be_checked()
    assert stored(page) is None
    assert page.evaluate("window.localStorage.length + window.sessionStorage.length") == 0
    assert page.context.cookies() == []

    # Remember on: one clearly named entry for this key, restored after a reload.
    page.locator("#embedding-remember").check()
    assert json.loads(stored(page)) == {"provider": "openai", "api_key": EMBEDDING_KEY}
    assert page.evaluate("window.localStorage.length") == 1
    page.reload(wait_until="networkidle")
    # The choice itself is per page load: back to "none", and never switched on silently.
    expect(page.locator("#embedding-model")).to_have_value("none")
    assert option_values(page, "#retrieval") == ["bm25"]
    page.locator("#embedding-model").select_option(SMALL)
    expect(page.locator("#embedding-api-key")).to_have_value(EMBEDDING_KEY)
    expect(page.locator("#embedding-remember")).to_be_checked()
    page.locator("#embedding-remember").uncheck()
    assert stored(page) is None
    page.locator("#embedding-remember").check()
    assert stored(page) is not None

    # Another answer provider: its key answers, the OpenAI key embeds, neither crosses over.
    page.locator("#retrieval").select_option("vector")
    expect(page.locator("#answer-model")).to_have_value("visitor")
    page.locator("#visitor-provider").select_option("deepseek")
    page.locator("#visitor-api-key").fill(DEEPSEEK_KEY)
    expect(page.locator("#embedding-key-reuse")).to_be_hidden()
    expect(page.locator("#embedding-api-key")).to_be_visible()
    page.locator("#mode-rag").click()
    calls = len(embeddings.calls)
    ask(page, "RAG 如何检索？")
    expect(page.locator(".chat-turn .answer-text").last).to_contain_text("RAG 先检索再回答")
    body = watch.chat_bodies()[-1]
    assert body["visitor_key"] == {"provider": "deepseek", "api_key": DEEPSEEK_KEY}
    assert body["visitor_embedding"]["api_key"] == EMBEDDING_KEY
    assert set(embeddings.keys()[calls:]) == {EMBEDDING_KEY}
    assert (providers.keys[-1], providers.hosts[-1]) == (DEEPSEEK_KEY, "api.deepseek.com")
    assert DEEPSEEK_KEY not in embeddings.keys()

    # OpenAI as the answer provider with a key entered: that key is reused, not retyped.
    page.locator("#visitor-provider").select_option("openai")
    expect(page.locator("#embedding-api-key")).to_be_visible()  # no answer key yet
    page.locator("#visitor-api-key").fill(ANSWER_KEY)
    expect(page.locator("#embedding-key-reuse")).to_be_visible()
    expect(page.locator("#embedding-key-reuse")).to_contain_text("不需要再输入")
    expect(page.locator("#embedding-api-key")).to_be_hidden()
    expect(page.locator("#embedding-remember")).to_be_hidden()
    expect(page.locator("#retrieval-description")).to_contain_text("沿用回答模型的 API Key")
    calls = len(embeddings.calls)
    ask(page, "RAG 是什么？")
    expect(page.locator(".turn-meta").last).to_contain_text("沿用回答模型的 API Key")
    body = watch.chat_bodies()[-1]
    assert body["visitor_key"] == {"provider": "openai", "api_key": ANSWER_KEY}
    assert body["visitor_embedding"] == {
        "provider": "openai",
        "model": "text-embedding-3-small",
        "api_key": ANSWER_KEY,
    }
    assert set(embeddings.keys()[calls:]) == {ANSWER_KEY}
    assert (providers.keys[-1], providers.hosts[-1]) == (ANSWER_KEY, "api.openai.com")
    # The reused key is not copied into the embedding entry of this browser.
    assert json.loads(stored(page))["api_key"] == EMBEDDING_KEY
    assert stored(page, ANSWER_STORAGE_ENTRY) is None
    shot(page, output, "embedding-reused-key-1280.png")

    # The settings page describes this session, not only the server's configuration.
    page.locator('.nav-item[data-view="settings"]').click()
    expect(page.locator("#settings-session-embedding")).to_contain_text(
        "OpenAI text-embedding-3-small · 沿用回答模型的 API Key"
    )
    expect(page.locator("#settings-embedding")).to_contain_text("未配置")
    expect(page.locator("#settings-visitor-embeddings")).to_contain_text("已开启")
    expect(page.locator("#settings-retrieval")).to_have_text("关键词检索 / 向量检索 / 混合检索")
    assert page.locator('#view-settings input[type="password"]').count() == 0
    shot(page, output, "embedding-settings-1280.png")
    page.locator('.nav-item[data-view="workspace"]').click()

    # A provider failure shows the server's fixed embedding message, not the upstream text.
    watch.assert_clean()
    page.locator("#mode-search").click()
    for status_code, fragment in ((401, "未通过认证"), (429, "额度不足或请求过于频繁")):
        embeddings.status = status_code
        ask(page, "这次 Embedding 接口会拒绝")
        expect(page.locator("#composer-error")).to_contain_text("向量模型")
        expect(page.locator("#composer-error")).to_contain_text(fragment)
        expect(page.locator("#question")).to_have_value("这次 Embedding 接口会拒绝")
        expect(page.locator(".chat-turn").last.locator(".request-error")).to_contain_text(fragment)
        assert "upstream echo" not in page_text(page)
        assert ANSWER_KEY not in page_text(page)
        # Still on the workbench: an embedding failure is never taken for an expired login.
        expect(page.locator("#login-screen")).to_be_hidden()
    shot(page, output, "embedding-failure-1280.png")
    embeddings.status = 200

    # The other model has its own vectors: first use embeds the library again.
    page.locator("#embedding-model").select_option(LARGE)
    expect(page.locator("#retrieval")).to_have_value("vector")
    calls = len(embeddings.calls)
    ask(page, "RAG 是什么？")
    expect(page.locator(".chat-turn").last.locator(".answer-text")).to_contain_text("匹配片段")
    large = embeddings.calls[calls:]
    assert {model for _, _, model, _ in large} == {"text-embedding-3-large"}
    assert sum(count for *_, count in large) == 1 + status["chunks"]

    # Back to "none": only BM25 remains, and the change of retrieval mode is announced.
    page.locator("#embedding-model").select_option("none")
    assert option_values(page, "#retrieval") == ["bm25"]
    expect(page.locator("#retrieval")).to_have_value("bm25")
    expect(page.locator(".toast").last).to_contain_text("检索方式已改回关键词检索")
    expect(page.locator("#embedding-key-form")).to_be_hidden()
    calls = len(embeddings.calls)
    ask(page, "BM25 是什么？")
    expect(page.locator(".chat-turn").last.locator(".answer-text")).to_contain_text("匹配片段")
    assert "visitor_embedding" not in watch.chat_bodies()[-1]
    assert watch.chat_bodies()[-1]["retrieval"] == "bm25"
    assert len(embeddings.calls) == calls

    for key in (EMBEDDING_KEY, ANSWER_KEY, DEEPSEEK_KEY):
        watch.assert_key_only_in_chat_bodies(key)
    watch.assert_clean(allowed_statuses=[502, 429])
    page.close()

    # Phone width: the control, its note and the key form fit without horizontal scrolling.
    mobile = browser.new_page(
        viewport={"width": 390, "height": 844},
        device_scale_factor=1,
        is_mobile=True,
        has_touch=True,
        reduced_motion="reduce",
    )
    mobile_watch = Watch(mobile)
    mobile.goto(url, wait_until="networkidle")
    mobile.locator("#embedding-model").scroll_into_view_if_needed()
    assert not mobile.evaluate("document.documentElement.scrollWidth > innerWidth")
    shot(mobile, output, "embedding-none-390.png")
    mobile.locator("#embedding-model").select_option(SMALL)
    mobile.locator("#retrieval").select_option("hybrid")
    expect(mobile.locator("#embedding-key-form")).to_be_visible()
    mobile.locator("#embedding-api-key").fill(EMBEDDING_KEY)
    assert not mobile.evaluate("document.documentElement.scrollWidth > innerWidth")
    shot(mobile, output, "embedding-own-key-390.png")
    ask(mobile, "RAG 是什么？")
    expect(mobile.locator(".chat-turn .turn-meta").last).to_contain_text("text-embedding-3-small")
    assert not mobile.evaluate("document.documentElement.scrollWidth > innerWidth")
    shot(mobile, output, "embedding-answer-390.png")
    mobile_watch.assert_clean()
    mobile.close()


def check_browser_model_retrieval(browser, url, embeddings):
    """The in-browser answer model (stub runtime) retrieves with the visitor's vector model."""
    page, watch, _ = open_with_stub(browser, url)
    expect(page.locator("#answer-model")).to_have_value("browser")
    page.locator("#browser-model-load").click()
    expect(page.locator("#browser-model-status")).to_contain_text("已就绪", timeout=15000)
    page.locator("#embedding-model").select_option(SMALL)
    page.locator("#retrieval").select_option("vector")
    page.locator("#embedding-api-key").fill(EMBEDDING_KEY)
    page.locator("#mode-rag").click()
    calls = len(embeddings.calls)
    ask(page, "RAG 是什么？")
    expect(page.locator(".chat-turn .answer-text").last).to_contain_text("RAG 先检索")
    body = watch.chat_bodies()[-1]
    assert body["mode"] == "retrieve" and body["retrieval"] == "vector"
    assert body["visitor_embedding"]["api_key"] == EMBEDDING_KEY and "visitor_key" not in body
    assert set(embeddings.keys()[calls:]) == {EMBEDDING_KEY}
    expect(page.locator(".turn-meta").last).to_contain_text("OpenAI text-embedding-3-small")
    watch.assert_key_only_in_chat_bodies(EMBEDDING_KEY)
    watch.assert_clean()
    page.close()


def check_server_embedder(browser, url, embeddings, output):
    """A server with its own embedder: it is listed by model name and is the default."""
    page = browser.new_page(
        viewport={"width": 1280, "height": 900}, device_scale_factor=1, reduced_motion="reduce"
    )
    watch = Watch(page)
    page.goto(url, wait_until="networkidle")
    assert option_values(page, "#embedding-model") == ["none", "server", SMALL, LARGE]
    expect(page.locator("#embedding-model")).to_have_value("server")
    expect(page.locator("#embedding-model option:checked")).to_have_text("服务器向量模型")
    expect(page.locator("#embedding-model-help")).to_contain_text("internal-embedding")
    assert option_values(page, "#retrieval") == ALL_MODES
    expect(page.locator("#retrieval")).to_have_value("hybrid")
    expect(page.locator("#embedding-key-form")).to_be_hidden()
    assert "gateway" not in page.evaluate("document.documentElement.outerHTML")
    ask(page, "RAG 是什么？")
    expect(page.locator(".chat-turn .answer-text").last).to_contain_text("匹配片段")
    assert "visitor_embedding" not in watch.chat_bodies()[-1]
    assert {(host, key, model) for host, key, model, _ in embeddings.calls} == {
        ("gateway.internal.example", SERVER_EMBEDDING_KEY, "internal-embedding")
    }
    expect(page.locator(".turn-meta").last).to_contain_text("服务器向量模型 internal-embedding")
    shot(page, output, "embedding-server-1280.png")

    # A deliberate choice survives a status refresh; it is never switched back silently.
    page.locator("#embedding-model").select_option(SMALL)
    expect(page.locator("#retrieval")).to_have_value("hybrid")
    page.locator("#embedding-api-key").fill(EMBEDDING_KEY)
    page.locator('.nav-item[data-view="settings"]').click()
    page.locator("#refresh-status").click()
    expect(page.locator(".toast").last).to_contain_text("配置状态已刷新")
    expect(page.locator("#settings-session-embedding")).to_contain_text(
        "OpenAI text-embedding-3-small · 我的 API Key"
    )
    expect(page.locator("#settings-embedding")).to_contain_text("internal-embedding")
    page.locator('.nav-item[data-view="workspace"]').click()
    expect(page.locator("#embedding-model")).to_have_value(SMALL)
    expect(page.locator("#retrieval")).to_have_value("hybrid")
    calls = len(embeddings.calls)
    ask(page, "Agent 是什么？")
    expect(page.locator(".turn-meta").last).to_contain_text("OpenAI text-embedding-3-small")
    assert watch.chat_bodies()[-1]["visitor_embedding"]["api_key"] == EMBEDDING_KEY
    # The visitor's key went to the official host, never to the server's gateway.
    assert {(host, key) for host, key, _, _ in embeddings.calls[calls:]} == {
        ("api.openai.com", EMBEDDING_KEY)
    }
    assert SERVER_EMBEDDING_KEY not in page.evaluate("document.documentElement.outerHTML")
    watch.assert_key_only_in_chat_bodies(EMBEDDING_KEY)
    watch.assert_clean()
    page.close()


def check_switch_off(browser, url):
    """ALLOW_VISITOR_EMBEDDINGS=false: no option, no note, and a leftover key is removed."""
    page = browser.new_page(viewport={"width": 1280, "height": 900}, reduced_motion="reduce")
    watch = Watch(page)
    page.goto(url, wait_until="networkidle")
    leftover = json.dumps({"provider": "openai", "api_key": EMBEDDING_KEY})
    page.evaluate(f"window.localStorage.setItem('{STORAGE_ENTRY}', {json.dumps(leftover)})")
    page.reload(wait_until="networkidle")
    assert option_values(page, "#embedding-model") == ["none"]
    assert option_values(page, "#retrieval") == ["bm25"]
    expect(page.locator("#embedding-cost")).to_be_hidden()
    expect(page.locator("#embedding-key-form")).to_be_hidden()
    expect(page.locator("#embedding-model-help")).to_contain_text("只提供关键词检索")
    assert stored(page) is None
    # Visitor answer keys are a separate switch and stay available.
    assert "visitor" in option_values(page)
    page.locator('.nav-item[data-view="settings"]').click()
    expect(page.locator("#settings-visitor-embeddings")).to_have_text("此实例未开启")
    expect(page.locator("#settings-session-embedding")).to_contain_text("不使用向量")
    watch.assert_clean()
    page.close()


def check_team_instance(browser, url):
    """Sign-in required: a member may bring a key, and sign-out forgets it."""
    page = browser.new_page(viewport={"width": 1280, "height": 900}, reduced_motion="reduce")
    watch = Watch(page)
    page.goto(url, wait_until="networkidle")
    page.locator("#login-username").fill("member")
    page.locator("#login-password").fill(PASSWORD)
    page.locator("#login-submit").click()
    expect(page.locator("#user-menu")).to_be_visible()
    page.wait_for_load_state("networkidle")
    page.locator("#embedding-model").select_option(SMALL)
    page.locator("#retrieval").select_option("vector")
    page.locator("#embedding-api-key").fill(EMBEDDING_KEY)
    page.locator("#embedding-remember").check()
    assert stored(page) is not None
    page.locator("#mode-search").click()
    ask(page, "RAG 是什么？")
    expect(page.locator(".chat-turn .turn-meta").last).to_contain_text("text-embedding-3-small")
    page.locator("#logout-button").click()
    expect(page.locator("#login-screen")).to_be_visible()
    assert stored(page) is None
    watch.assert_key_only_in_chat_bodies(EMBEDDING_KEY)
    watch.assert_clean(allowed_statuses=[401])
    page.close()


def run(root: Path, browser, output):
    embeddings = FakeEmbeddings()
    embeddings.install()
    providers = FakeProviders()
    providers.install()
    with serve(root, "guest", auth_required=False, open_access_role="member") as (url, _):
        check_guest_instance(browser, url, embeddings, providers, output)
        check_browser_model_retrieval(browser, url, embeddings)
    embeddings.calls.clear()
    with serve(
        root,
        "server",
        auth_required=False,
        open_access_role="member",
        embedding_provider="openai",
        embedding_api_key=SERVER_EMBEDDING_KEY,
        embedding_base_url="https://gateway.internal.example/v1",
        embedding_model="internal-embedding",
        default_retrieval="hybrid",
    ) as (url, _):
        check_server_embedder(browser, url, embeddings, output)
    with serve(
        root,
        "off",
        auth_required=False,
        open_access_role="member",
        allow_visitor_embeddings=False,
    ) as (url, _):
        check_switch_off(browser, url)
    with serve(root, "team", auth_required=True) as (url, settings):
        AuthStore(KnowledgeStore(settings.data_dir)).create_user("member", PASSWORD, "member")
        check_team_instance(browser, url)
    return embeddings, providers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--channel", default="chrome")
    parser.add_argument("--executable-path", help="Use this browser binary instead of a channel")
    parser.add_argument("--output", type=Path, help="Directory for screenshots (optional)")
    parser.add_argument("--data-root", type=Path, help="Scratch directory for the DATA_DIRs")
    args = parser.parse_args()
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
    if args.data_root:
        args.data_root.mkdir(parents=True, exist_ok=True)
    launch = (
        {"executable_path": args.executable_path}
        if args.executable_path
        else {"channel": args.channel}
    )
    with tempfile.TemporaryDirectory(
        prefix="zhiyu-embedding-check-", dir=args.data_root
    ) as scratch:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True, **launch)
            embeddings, providers = run(Path(scratch), browser, args.output)
            browser.close()
        # Nothing a visitor typed was written to any server's data directory.
        for path in Path(scratch).rglob("*"):
            if path.is_file():
                content = path.read_bytes()
                for key in (EMBEDDING_KEY, ANSWER_KEY, DEEPSEEK_KEY):
                    assert key.encode() not in content, path
    print(
        json.dumps(
            {
                "status": "passed",
                "embedding_calls": len(embeddings.calls),
                "chat_calls": len(providers.keys),
                "screenshots": str(args.output) if args.output else None,
                "coverage": [
                    "options-follow-status",
                    "cost-note-before-choosing",
                    "model-enables-vector-and-hybrid",
                    "none-leaves-bm25-and-says-so",
                    "embedding-key-only-in-chat-body",
                    "answer-key-reused-for-openai",
                    "separate-key-for-other-answer-providers",
                    "fixed-embedding-error",
                    "remember-on-off",
                    "server-embedder-default",
                    "choice-survives-status-refresh",
                    "browser-model-retrieve-mode",
                    "switch-off",
                    "sign-out-forgets-key",
                    "settings-describe-the-session",
                    "no-console-errors-or-csp-violations",
                    "1280px",
                    "390px",
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
