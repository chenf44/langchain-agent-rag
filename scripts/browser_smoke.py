"""Real-browser smoke test against a running local server; no paid model calls.

uv run python -m scripts.browser_smoke --url http://127.0.0.1:8000
Requires installed Google Chrome; or change --channel after installing Playwright browsers,
or point --executable-path at a Chromium binary.
Uploads and then deletes ONLY its own randomly named test document.
"""

import argparse
import json
import re
import uuid
from pathlib import Path

import httpx
from playwright.sync_api import expect, sync_playwright

from app.config import PROJECT_ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--channel", default="chrome")
    parser.add_argument("--executable-path", help="Use this browser binary instead of a channel")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "docs" / "images")
    args = parser.parse_args()
    if not args.url.startswith(("http://127.0.0.1:", "http://localhost:")):
        raise SystemExit("Only an explicitly local test server is allowed")
    args.output.mkdir(parents=True, exist_ok=True)
    with httpx.Client(base_url=args.url, timeout=10) as client:
        before = client.get("/api/status").json()
    if before["model_configured"] or before["embedding_provider"] != "none":
        raise SystemExit("Run this offline smoke test against an unconfigured BM25-only server")

    identifier = uuid.uuid4().hex[:8]
    title = f"浏览器验收 {identifier}"
    filename = f"browser-smoke-{identifier}.md"
    body = f'# {title}\n\n浏览器验收唯一词 browsermark{identifier}。\n<script>window.__injected = true</script>\n<img src=x onerror="window.__injected = true">\n正文里有字面标签 [S42]。'
    uploaded_id = None
    errors = []
    successful_chat_payloads = []

    try:
        with sync_playwright() as playwright:
            launch = (
                {"executable_path": args.executable_path}
                if args.executable_path
                else {"channel": args.channel}
            )
            browser = playwright.chromium.launch(headless=True, **launch)
            page = browser.new_page(
                viewport={"width": 1440, "height": 1024},
                device_scale_factor=1,
                reduced_motion="reduce",
            )
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on(
                "console",
                lambda message: errors.append(message.text) if message.type == "error" else None,
            )
            page.on(
                "request",
                lambda request: (
                    successful_chat_payloads.append(request.post_data_json)
                    if request.url.endswith("/api/chat") and request.method == "POST"
                    else None
                ),
            )
            page.goto(args.url, wait_until="networkidle")
            expect(page.locator("#model-status")).to_contain_text("本地检索可用")
            expect(page.locator("#mode-search")).to_have_attribute("aria-selected", "true")
            expect(page.locator("[data-document-count]").first).to_have_text(
                str(before["documents"])
            )
            assert not page.evaluate("document.documentElement.scrollWidth > innerWidth")
            page.screenshot(path=str(args.output / "workspace-desktop.png"), full_page=True)

            # Real search and per-turn citation navigation.
            page.locator('[data-prompt*="Agentic RAG"]').click()
            page.locator("#send-button").click()
            expect(page.locator(".chat-turn .answer-disclaimer")).to_contain_text("未调用语言模型")
            expect(page.locator(".chat-turn .answer-text")).to_contain_text("匹配片段")
            expect(page.locator(".source-card")).to_have_count(4)
            page.locator(".citation-link").first.click()
            expect(page.locator(".source-card").first).to_have_attribute("open", "")
            page.locator(".source-open-document").first.click()
            expect(page.locator("#preview-dialog")).to_be_visible()
            expect(page.locator(".preview-chunk-text").first).to_contain_text("RAG")
            page.keyboard.press("Escape")
            expect(page.locator("#preview-dialog")).not_to_be_visible()
            page.locator(".trace-details summary").click()
            expect(page.locator(".trace-list")).to_contain_text("检索知识库")
            page.locator("#conversation-scroll").evaluate("element => element.scrollTop = 0")
            page.screenshot(path=str(args.output / "search-evidence-desktop.png"), full_page=True)

            # No-key guard must preserve input without emitting a model request.
            calls_before = len(successful_chat_payloads)
            page.locator("#mode-agent").click()
            page.locator("#question").fill("这条请求不应调用真实模型")
            page.locator("#send-button").click()
            # With visitor keys allowed the page asks for the visitor's own key instead.
            expect(page.locator("#composer-error")).to_contain_text(
                "API Key"
                if before.get("visitor_keys", {}).get("enabled")
                else before.get("api_key_env", "DEEPSEEK_API_KEY")
            )
            assert len(successful_chat_payloads) == calls_before
            expect(page.locator("#question")).to_have_value("这条请求不应调用真实模型")
            page.locator("#mode-search").click()

            # Actual upload: success, duplicate and invalid file have individual outcomes.
            page.locator('.nav-item[data-view="library"]').click()
            with page.expect_file_chooser() as chooser:
                page.locator(".topbar [data-upload-picker]").click()
            chooser.value.set_files(
                {"name": filename, "mimeType": "text/markdown", "buffer": body.encode()}
            )
            expect(page.locator(".upload-result.is-done")).to_have_count(1)
            expect(page.locator("#upload-summary")).to_contain_text("处理完成")
            with httpx.Client(base_url=args.url) as client:
                docs = client.get("/api/documents").json()["documents"]
            uploaded_id = next(doc["id"] for doc in docs if doc["name"] == filename)
            page.locator("#file-input").set_input_files(
                [
                    {"name": filename, "mimeType": "text/markdown", "buffer": body.encode()},
                    {
                        "name": "not-supported.exe",
                        "mimeType": "application/octet-stream",
                        "buffer": b"test-only",
                    },
                ]
            )
            expect(page.locator(".upload-result.is-duplicate")).to_have_count(1)
            expect(page.locator(".upload-result.is-error")).to_have_count(1)
            expect(page.locator("#upload-summary")).to_contain_text("处理完成")
            page.get_by_role("button", name="关闭导入窗口").click()
            page.locator("#library-filter").fill(title)
            expect(page.locator(".library-table tbody tr")).to_have_count(1)
            page.locator(".document-title").click()
            expect(page.locator("#preview-dialog")).to_be_visible()
            expect(page.locator(".preview-chunk-text")).to_contain_text("<script>")
            assert not page.evaluate("Boolean(window.__injected)")
            assert page.locator("#preview-body script, #preview-body img").count() == 0
            page.keyboard.press("Tab")
            assert page.evaluate(
                "document.querySelector('#preview-dialog').contains(document.activeElement)"
            )
            page.keyboard.press("Escape")
            expect(page.locator(".document-title")).to_be_focused()
            page.locator("#library-filter").fill("")
            page.screenshot(path=str(args.output / "library-desktop.png"), full_page=True)

            # A specific-document scope must not silently become 'all'.
            page.locator('.nav-item[data-view="workspace"]').click()
            page.locator("#scope-details summary").click()
            page.locator('input[name="scope-mode"][value="selected"]').check()
            page.locator("#question").fill(f"browsermark{identifier}")
            page.locator("#send-button").click()
            expect(page.locator("#composer-error")).to_contain_text("至少勾选一篇")
            page.locator(".scope-document").filter(has_text=title).get_by_role("checkbox").check()
            with page.expect_response(
                lambda response: (
                    response.url.endswith("/api/chat") and response.request.method == "POST"
                )
            ) as response_info:
                page.locator("#send-button").click()
            result = response_info.value.json()
            assert {source["document_id"] for source in result["sources"]} == {uploaded_id}
            expect(page.locator(".chat-turn").last.locator(".answer-text")).to_contain_text("[S42]")
            assert not page.evaluate("Boolean(window.__injected)")
            page.locator('input[name="scope-mode"][value="all"]').check()

            # Delete needs confirmation; cancel is non-destructive.
            page.locator('.nav-item[data-view="library"]').click()
            page.locator("#library-filter").fill(title)
            page.locator(".delete-document").click()
            page.get_by_role("button", name="取消", exact=True).click()
            expect(page.locator(".library-table tbody tr")).to_have_count(1)
            page.locator(".delete-document").click()
            page.locator("#confirm-action").click()
            expect(page.locator("#confirm-dialog")).not_to_be_visible()
            expect(page.locator("#library-surface")).to_contain_text("没有找到匹配的文档")
            uploaded_id = None
            page.locator("#library-filter").fill("")
            page.screenshot(path=str(args.output / "library-desktop.png"), full_page=True)

            page.locator('.nav-item[data-view="settings"]').click()
            # The badge describes the session's answer model: the server's when nothing
            # else is offered, otherwise the visitor's key or the browser model.
            expect(page.locator("#settings-model-badge")).to_have_text(
                re.compile("尚未配置|待填写|浏览器模型")
            )
            expect(page.locator("#settings-provider")).to_have_text(
                before.get("provider_label", "DeepSeek")
            )
            expect(page.locator("#model-env-example")).to_contain_text(
                before.get("api_key_env", "DEEPSEEK_API_KEY")
            )
            if before.get("chat_provider") == "openai":
                expect(page.locator("#model-env-help")).to_contain_text("Responses API")
            assert page.locator('#view-settings input[type="password"]').count() == 0
            page.screenshot(path=str(args.output / "settings-desktop.png"), full_page=True)

            # Mobile fresh page: no horizontal overflow in any view or modal.
            mobile = browser.new_page(
                viewport={"width": 390, "height": 844},
                device_scale_factor=1,
                is_mobile=True,
                has_touch=True,
                reduced_motion="reduce",
            )
            mobile.on("pageerror", lambda error: errors.append(str(error)))
            mobile.goto(args.url, wait_until="networkidle")
            for view in ("workspace", "library", "settings"):
                mobile.locator(f'.nav-item[data-view="{view}"]').click()
                assert not mobile.evaluate("document.documentElement.scrollWidth > innerWidth"), (
                    f"Mobile overflow: {view}"
                )
                mobile.screenshot(path=str(args.output / f"{view}-mobile.png"), full_page=True)
            mobile.locator('.nav-item[data-view="workspace"]').click()
            mobile.locator("#question").fill("BM25 与向量如何融合？")
            mobile.locator("#send-button").click()
            expect(mobile.locator(".source-card").first).to_be_visible()
            assert not mobile.evaluate("document.documentElement.scrollWidth > innerWidth")
            mobile.locator(".source-open-document").first.click()
            expect(mobile.locator("#preview-dialog")).to_be_visible()
            assert not mobile.evaluate("document.documentElement.scrollWidth > innerWidth")
            mobile.get_by_role("button", name="关闭文档预览").click()
            browser.close()
        assert not errors, errors
        print(
            json.dumps(
                {
                    "status": "passed",
                    "url": args.url,
                    "screenshots": str(args.output),
                    "real_local_chat_requests": len(successful_chat_payloads),
                    "console_errors": errors,
                    "coverage": [
                        "desktop",
                        "390px-mobile",
                        "citations",
                        "scope",
                        "upload",
                        "duplicates",
                        "XSS-text-rendering",
                        "preview-focus",
                        "delete-confirmation",
                        "no-key-guard",
                        "settings",
                    ],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    finally:
        if uploaded_id:
            # Only delete the exact random test document created by this run, never user data.
            with httpx.Client(base_url=args.url, timeout=10) as client:
                doc = client.get(f"/api/documents/{uploaded_id}")
                if doc.status_code == 200 and doc.json()["document"]["name"] == filename:
                    client.delete(f"/api/documents/{uploaded_id}").raise_for_status()


if __name__ == "__main__":
    main()
