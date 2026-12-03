"""Real-browser check of the 「回答模型」 choices; self-contained and offline.

uv run python -m scripts.browser_answer_models
uv run python -m scripts.browser_answer_models --executable-path /path/to/chrome --output shots/

Starts throwaway servers on a temporary DATA_DIR (never the project's data) and points the
OpenAI / DeepSeek adapters at an in-memory fake, so no key leaves this machine and no
provider is contacted. The keys below are made-up test strings.
"""

import argparse
import json
import re
import socket
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import httpx
import uvicorn
from langchain_deepseek import ChatDeepSeek
from langchain_openai import ChatOpenAI
from playwright.sync_api import expect, sync_playwright

import app.engine as engine
from app.auth import AuthStore
from app.config import PROJECT_ROOT, Settings
from app.main import create_app
from app.store import KnowledgeStore

VISITOR_KEY = "sk-browser-check-AAAA1111bbbb2222"
SERVER_KEY = "sk-server-side-only-9999"
STORAGE_ENTRY = "zhiyu.visitor-api-key"
PASSWORD = "correct horse 1"
HOSTILE_ANSWER = (
    'RAG 先检索再回答。[S1] <img src=x onerror="window.__injected = true">'
    "<script>window.__injected = true</script>"
)
CSP_PROBE = """
window.__csp = [];
document.addEventListener('securitypolicyviolation', event => {
  window.__csp.push(`${event.violatedDirective} ${event.blockedURI}`);
});
"""


class FakeProviders:
    """Stands in for api.openai.com and api.deepseek.com inside the server process."""

    def __init__(self):
        self.keys: list[str] = []
        self.hosts: list[str] = []
        self.status = 200

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        self.keys.append(request.headers["authorization"].removeprefix("Bearer "))
        self.hosts.append(request.url.host)
        model = json.loads(request.content)["model"]
        if self.status != 200:
            error = {"message": f"upstream echo {self.keys[-1]}", "type": "test", "code": "test"}
            return httpx.Response(self.status, json={"error": error})
        if request.url.host == "api.openai.com":
            content = [
                {"type": "output_text", "text": HOSTILE_ANSWER, "annotations": [], "logprobs": []}
            ]
            message = {
                "id": "msg_check",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": content,
            }
            body = {
                "id": "resp_check",
                "object": "response",
                "created_at": 1,
                "model": model,
                "status": "completed",
                "error": None,
                "incomplete_details": None,
                "output": [message],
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
            return httpx.Response(200, json=body)
        choice = {
            "index": 0,
            "message": {"role": "assistant", "content": HOSTILE_ANSWER},
            "finish_reason": "stop",
        }
        body = {
            "id": "chat_check",
            "object": "chat.completion",
            "created": 1,
            "model": model,
            "choices": [choice],
            "usage": {"prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40},
        }
        return httpx.Response(200, json=body)

    def install(self):
        client = httpx.AsyncClient(transport=httpx.MockTransport(self))

        def factory(cls):
            def build(**kwargs):
                kwargs["max_retries"] = 0
                return cls(**kwargs, http_async_client=client)

            return build

        engine.ChatOpenAI = factory(ChatOpenAI)
        engine.ChatDeepSeek = factory(ChatDeepSeek)


@contextmanager
def serve(root: Path, name: str, **overrides):
    """Run one throwaway instance on a free local port; yields (base URL, settings)."""
    values = {
        "data_dir": root / name,
        "sample_dir": PROJECT_ROOT / "sample_docs",
        "seed_samples": True,
        "chat_provider": "deepseek",
        "openai_api_key": "",
        "deepseek_api_key": "",
        "embedding_provider": "none",
        "default_retrieval": "bm25",
        **overrides,
    }
    settings = Settings(_env_file=None, **values)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    config = uvicorn.Config(create_app(settings), host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 15
    while not server.started:
        if time.monotonic() > deadline or not thread.is_alive():
            raise SystemExit("Test server did not start")
        time.sleep(0.05)
    try:
        yield f"http://127.0.0.1:{port}", settings
    finally:
        server.should_exit = True
        thread.join(timeout=10)


class Watch:
    """Everything a page sent or complained about, for leak and error checks."""

    def __init__(self, page):
        self.page = page
        self.requests = []
        self.errors = []
        page.add_init_script(CSP_PROBE)
        page.on("request", lambda request: self.requests.append(request))
        page.on("pageerror", lambda error: self.errors.append(f"pageerror: {error}"))
        page.on(
            "console",
            lambda message: self.errors.append(message.text) if message.type == "error" else None,
        )

    def chat_bodies(self):
        return [
            request.post_data_json
            for request in self.requests
            if request.url.endswith("/api/chat") and request.method == "POST"
        ]

    def assert_key_only_in_chat_bodies(self, key):
        for request in self.requests:
            assert key not in request.url, request.url
            assert key not in json.dumps(request.headers), request.url
            if not (request.url.endswith("/api/chat") and request.method == "POST"):
                assert key not in (request.post_data or ""), request.url

    def assert_clean(self, allowed_statuses=()):
        allowed = [
            f"Failed to load resource: the server responded with a status of {status}"
            for status in allowed_statuses
        ]
        unexpected = [
            error for error in self.errors if not any(error.startswith(item) for item in allowed)
        ]
        assert not unexpected, unexpected
        assert self.page.evaluate("window.__csp") == []


def stored(page):
    return page.evaluate(f"window.localStorage.getItem('{STORAGE_ENTRY}')")


def option_values(page, selector="#answer-model"):
    return page.locator(f"{selector} option").evaluate_all("items => items.map(item => item.value)")


def check_guest_instance(browser, url, providers, output):
    """Open demo: anonymous read-only visitor, no server key, visitor keys allowed."""
    page = browser.new_page(
        viewport={"width": 1280, "height": 900}, device_scale_factor=1, reduced_motion="reduce"
    )
    watch = Watch(page)
    page.goto(url, wait_until="networkidle")
    status = page.evaluate("fetch('/api/status').then(response => response.json())")
    assert status["visitor_keys"]["enabled"] is True and status["model_configured"] is False

    # The option list follows /api/status: only the visitor-key choice here.
    assert option_values(page) == ["visitor"]
    expect(page.locator("#visitor-key-form")).to_be_visible()
    assert option_values(page, "#visitor-provider") == ["openai", "deepseek"]
    expect(page.locator("#visitor-api-key")).to_have_attribute("type", "password")
    expect(page.locator("#visitor-api-key")).to_have_attribute("autocomplete", "off")
    expect(page.locator("#mode-search")).to_have_attribute("aria-selected", "true")
    watch.assert_clean()
    if output:
        page.screenshot(path=str(output / "answer-model-visitor-1280.png"), full_page=True)

    # Without a key nothing is sent and the question is kept.
    page.locator("#mode-rag").click()
    expect(page.locator("#mode-warning")).to_contain_text("API Key")
    page.locator("#question").fill("RAG 是什么？")
    page.locator("#send-button").click()
    expect(page.locator("#composer-error")).to_contain_text("API Key")
    expect(page.locator("#visitor-api-key")).to_be_focused()
    expect(page.locator("#question")).to_have_value("RAG 是什么？")
    assert watch.chat_bodies() == []

    # A malformed key is caught in the page.
    page.locator("#visitor-api-key").fill("有 空格 的 密钥")
    expect(page.locator("#visitor-key-error")).to_contain_text("格式不正确")
    page.locator("#send-button").click()
    assert watch.chat_bodies() == []

    # The key travels only in the body of the chat request; pasted whitespace is dropped.
    page.locator("#visitor-api-key").fill(f"  {VISITOR_KEY}\n")
    expect(page.locator("#visitor-key-error")).to_be_hidden()
    expect(page.locator("#mode-warning")).to_be_hidden()
    page.locator("#send-button").click()
    answer = page.locator(".chat-turn .answer-text").last
    expect(answer).to_contain_text("RAG 先检索再回答")
    body = watch.chat_bodies()[-1]
    assert body["visitor_key"] == {"provider": "openai", "api_key": VISITOR_KEY}
    assert body["mode"] == "rag"
    assert providers.keys[-1] == VISITOR_KEY and providers.hosts[-1] == "api.openai.com"
    watch.assert_key_only_in_chat_bodies(VISITOR_KEY)

    # Provider output is text, never markup; citations still link to this turn's source.
    expect(answer).to_contain_text("<img src=x")
    expect(answer).to_contain_text("<script>")
    assert not page.evaluate("Boolean(window.__injected)")
    assert page.locator(".answer-text img, .answer-text script").count() == 0
    expect(page.locator(".chat-turn .citation-link").first).to_have_text("S1")
    expect(page.locator(".turn-meta").last).to_contain_text("我的 OpenAI Key")
    assert VISITOR_KEY not in page.evaluate("document.documentElement.innerText")
    assert VISITOR_KEY not in page.evaluate("document.documentElement.outerHTML")
    assert VISITOR_KEY not in page.url

    # Remember off (the default): memory only.
    expect(page.locator("#visitor-remember")).not_to_be_checked()
    assert stored(page) is None
    assert page.evaluate("window.localStorage.length + window.sessionStorage.length") == 0
    assert page.context.cookies() == []

    # Remember on: one clearly named entry, restored after a reload.
    page.locator("#visitor-model").fill("gpt-visitor-choice")
    page.locator("#visitor-remember").check()
    assert json.loads(stored(page)) == {
        "provider": "openai",
        "api_key": VISITOR_KEY,
        "model": "gpt-visitor-choice",
    }
    assert page.evaluate("window.localStorage.length") == 1
    page.reload(wait_until="networkidle")
    expect(page.locator("#visitor-api-key")).to_have_value(VISITOR_KEY)
    expect(page.locator("#visitor-model")).to_have_value("gpt-visitor-choice")
    expect(page.locator("#visitor-remember")).to_be_checked()
    page.locator("#mode-agent").click()
    page.locator("#question").fill("Agent 和 RAG 有什么区别？")
    page.locator("#send-button").click()
    expect(page.locator(".chat-turn .answer-text").last).to_contain_text("RAG 先检索再回答")
    body = watch.chat_bodies()[-1]
    assert body["mode"] == "agent"
    assert body["visitor_key"] == {
        "provider": "openai",
        "api_key": VISITOR_KEY,
        "model": "gpt-visitor-choice",
    }

    # Local search never carries the key.
    page.locator("#mode-search").click()
    page.locator("#question").fill("BM25")
    page.locator("#send-button").click()
    expect(page.locator(".chat-turn").last.locator(".answer-text")).to_contain_text(
        "未调用语言模型"
    )
    assert "visitor_key" not in watch.chat_bodies()[-1]

    # A provider failure shows the server's fixed message, not the upstream text or the key.
    watch.assert_clean()
    providers.status = 401
    page.locator("#mode-rag").click()
    page.locator("#question").fill("这次服务商会拒绝密钥")
    page.locator("#send-button").click()
    expect(page.locator("#composer-error")).to_contain_text("未通过认证")
    expect(page.locator("#question")).to_have_value("这次服务商会拒绝密钥")
    assert "upstream echo" not in page.evaluate("document.documentElement.innerText")
    assert VISITOR_KEY not in page.evaluate("document.documentElement.innerText")
    providers.status = 200

    # Unticking removes the entry at once; a reload then starts empty.
    page.locator("#visitor-remember").uncheck()
    assert stored(page) is None
    page.locator("#visitor-remember").check()
    assert stored(page) is not None

    # A key belongs to one provider: switching clears it everywhere.
    page.locator("#visitor-provider").select_option("deepseek")
    expect(page.locator("#visitor-api-key")).to_have_value("")
    assert stored(page) is None
    page.locator("#visitor-api-key").fill(VISITOR_KEY)
    page.locator("#question").fill("RAG 是什么？")
    page.locator("#send-button").click()
    expect(page.locator(".turn-meta").last).to_contain_text("我的 DeepSeek Key")
    assert watch.chat_bodies()[-1]["visitor_key"]["provider"] == "deepseek"
    assert providers.hosts[-1] == "api.deepseek.com"
    page.locator("#visitor-remember").uncheck()
    page.reload(wait_until="networkidle")
    expect(page.locator("#visitor-api-key")).to_have_value("")
    assert stored(page) is None

    page.locator('.nav-item[data-view="settings"]').click()
    expect(page.locator("#settings-visitor-keys")).to_contain_text("已开启")
    assert page.locator('#view-settings input[type="password"]').count() == 0
    watch.assert_key_only_in_chat_bodies(VISITOR_KEY)
    watch.assert_clean(allowed_statuses=[502])
    page.close()

    # Phone width: the form fits without horizontal scrolling.
    mobile = browser.new_page(
        viewport={"width": 390, "height": 844},
        device_scale_factor=1,
        is_mobile=True,
        has_touch=True,
        reduced_motion="reduce",
    )
    mobile_watch = Watch(mobile)
    mobile.goto(url, wait_until="networkidle")
    mobile.locator("#visitor-api-key").scroll_into_view_if_needed()
    expect(mobile.locator("#visitor-key-form")).to_be_visible()
    mobile.locator("#visitor-api-key").fill(VISITOR_KEY)
    assert not mobile.evaluate("document.documentElement.scrollWidth > innerWidth")
    if output:
        mobile.screenshot(path=str(output / "answer-model-visitor-390.png"), full_page=True)
    mobile_watch.assert_clean()
    mobile.close()


def check_switch_off(browser, url):
    """ALLOW_VISITOR_KEYS=false: no option, no form, and a leftover saved key is removed."""
    page = browser.new_page(viewport={"width": 1280, "height": 900}, reduced_motion="reduce")
    watch = Watch(page)
    page.goto(url, wait_until="networkidle")
    leftover = json.dumps({"provider": "openai", "api_key": VISITOR_KEY, "model": ""})
    page.evaluate(f"window.localStorage.setItem('{STORAGE_ENTRY}', {json.dumps(leftover)})")
    page.reload(wait_until="networkidle")
    assert option_values(page) == [""]
    expect(page.locator("#answer-model")).to_contain_text("仅本地检索可用")
    expect(page.locator("#visitor-key-form")).to_be_hidden()
    assert stored(page) is None
    page.locator("#mode-rag").click()
    page.locator("#question").fill("RAG 是什么？")
    page.locator("#send-button").click()
    expect(page.locator("#composer-error")).to_contain_text("DEEPSEEK_API_KEY")
    assert watch.chat_bodies() == []
    page.locator('.nav-item[data-view="settings"]').click()
    expect(page.locator("#settings-visitor-keys")).to_have_text("此实例未开启")
    watch.assert_clean()
    page.close()


def check_team_instance(browser, url, providers):
    """Sign-in required, server model configured: server first, and sign-out forgets the key."""
    page = browser.new_page(viewport={"width": 1280, "height": 900}, reduced_motion="reduce")
    watch = Watch(page)
    page.goto(url, wait_until="networkidle")
    page.locator("#login-username").fill("member")
    page.locator("#login-password").fill(PASSWORD)
    page.locator("#login-submit").click()
    expect(page.locator("#user-menu")).to_be_visible()
    page.wait_for_load_state("networkidle")

    # The server's model is the default when it is configured.
    assert option_values(page) == ["server", "visitor"]
    expect(page.locator("#answer-model")).to_have_value("server")
    expect(page.locator("#visitor-key-form")).to_be_hidden()
    expect(page.locator("#mode-agent")).to_have_attribute("aria-selected", "true")
    page.locator("#mode-rag").click()
    page.locator("#question").fill("RAG 是什么？")
    page.locator("#send-button").click()
    expect(page.locator(".chat-turn .answer-text").last).to_contain_text("RAG 先检索再回答")
    assert "visitor_key" not in watch.chat_bodies()[-1]
    assert providers.keys[-1] == SERVER_KEY
    assert SERVER_KEY not in page.evaluate("document.documentElement.outerHTML")

    # A deliberate choice survives a status refresh; it is never switched back silently.
    page.locator("#answer-model").select_option("visitor")
    page.locator("#visitor-api-key").fill(VISITOR_KEY)
    page.locator("#visitor-remember").check()
    page.locator('.nav-item[data-view="settings"]').click()
    page.locator("#refresh-status").click()
    expect(page.locator(".toast").last).to_contain_text("配置状态已刷新")
    page.locator('.nav-item[data-view="workspace"]').click()
    expect(page.locator("#answer-model")).to_have_value("visitor")
    page.locator("#question").fill("RAG 如何检索？")
    page.locator("#send-button").click()
    expect(page.locator(".turn-meta").last).to_contain_text("我的 OpenAI Key")
    assert providers.keys[-1] == VISITOR_KEY
    assert stored(page) is not None

    # Signing out removes the remembered key from this browser.
    page.locator("#logout-button").click()
    expect(page.locator("#login-screen")).to_be_visible()
    assert stored(page) is None
    watch.assert_key_only_in_chat_bodies(VISITOR_KEY)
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
    providers = FakeProviders()
    providers.install()
    launch = (
        {"executable_path": args.executable_path}
        if args.executable_path
        else {"channel": args.channel}
    )
    with tempfile.TemporaryDirectory(prefix="zhiyu-browser-check-") as scratch:
        root = Path(scratch)
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True, **launch)
            with serve(root, "guest", auth_required=False, open_access_role="member") as (url, _):
                check_guest_instance(browser, url, providers, args.output)
            with serve(
                root,
                "off",
                auth_required=False,
                open_access_role="member",
                allow_visitor_keys=False,
            ) as (url, _):
                check_switch_off(browser, url)
            with serve(root, "team", auth_required=True, deepseek_api_key=SERVER_KEY) as (
                url,
                settings,
            ):
                AuthStore(KnowledgeStore(settings.data_dir)).create_user(
                    "member", PASSWORD, "member"
                )
                check_team_instance(browser, url, providers)
            browser.close()
    assert not re.search(re.escape(VISITOR_KEY), json.dumps(providers.hosts))
    print(
        json.dumps(
            {
                "status": "passed",
                "provider_calls": len(providers.keys),
                "screenshots": str(args.output) if args.output else None,
                "coverage": [
                    "options-follow-status",
                    "visitor-key-only-in-chat-body",
                    "remember-on-off",
                    "provider-switch-clears-key",
                    "answer-rendered-as-text",
                    "fixed-provider-error",
                    "switch-off",
                    "sign-out-forgets-key",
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
