"""Local-only FastAPI app. Run: uv run uvicorn app.main:app --host 127.0.0.1."""

import asyncio
import json
import logging
import re
import time
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path
from urllib.parse import urlparse

import httpx
from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    HTTPException,
    Request,
    Response,
    UploadFile,
)
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from ollama import ResponseError as OllamaResponseError
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    RateLimitError,
)
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app.answer_models import (
    BROWSER_MAX_QUESTION_CHARS,
    VisitorModelError,
    browser_model_status,
    visitor_key_status,
)
from app.auth import AuthStore, LoginThrottle, User
from app.config import Settings
from app.embedding_models import embedding_status
from app.engine import ChatEngine, ModelNotConfigured, ModelServiceError
from app.facets import MAX_FILTER_QUERY_BYTES, parse_filter, summarize
from app.ingest import DocumentError, parse_document
from app.retrieval import RetrievalError, Retriever
from app.schemas import TOOL_INFO, ChatRequest, ChatResponse
from app.store import KnowledgeStore

logger = logging.getLogger("zhiyu")
STATIC_DIR = Path(__file__).resolve().parent / "static"
SESSION_COOKIE = "zhiyu_session"
# A comment line on an idle answer stream keeps proxies from closing it.
HEARTBEAT_SECONDS = 15.0
# Stands in for the signed-in user when AUTH_REQUIRED=false and everyone may manage the
# library (meant for a single-user instance; the name must not claim where it runs).
LOCAL_USER = User(id=0, username="管理员", role="admin")
# Anonymous visitor of an open instance that is not allowed to manage the library.
GUEST_USER = User(id=0, username="访客", role="member")


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


def content_security_policy(settings: Settings) -> str:
    """Strict by default; the browser model adds only what its runtime needs.

    The runtime is a same-origin module, so no script origin is added. It compiles
    WebAssembly ('wasm-unsafe-eval' permits that and nothing else: no eval, no inline
    script) and downloads the model from the configured hosts. It uses no worker.
    """
    script, connect = "'self'", "'self'"
    if settings.allow_browser_model:
        script += " 'wasm-unsafe-eval'"
        connect += f" {settings.browser_model_connect_src}"
    return (
        f"default-src 'self'; script-src {script}; style-src 'self' 'unsafe-inline'; "
        f"img-src 'self' data:; connect-src {connect}; font-src 'self'; "
        "frame-ancestors 'none'; base-uri 'self'; form-action 'self'; object-src 'none'"
    )


def seed_samples(store: KnowledgeStore, settings: Settings) -> dict[str, int]:
    result = {"added": 0, "skipped": 0}
    for path in sorted(settings.sample_dir.glob("*.md")):
        document = parse_document(path.name, path.read_bytes(), settings)
        _, duplicate = store.add_document(document, is_sample=True)
        result["skipped" if duplicate else "added"] += 1
    return result


def valid_document_id(document_id: str) -> None:
    if not re.fullmatch(r"[0-9a-f]{32}", document_id):
        raise HTTPException(status_code=404, detail="文档不存在")


def _unique_keys(pairs: list[tuple[str, object]]) -> dict:
    """json.loads hook: an object with a repeated key is an error, not "last one wins"."""
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("repeated key")
    return result


class BodyTooLarge(HTTPException):
    def __init__(self):
        super().__init__(status_code=413, detail="请求内容过大，请拆分文件或缩短对话")


class BodyLimitMiddleware:
    """Limit raw multipart input before Starlette can spool arbitrarily large files."""

    def __init__(self, app, max_bytes: int):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = dict(scope["headers"])
        limit = self.max_bytes if scope["path"] == "/api/documents" else 256_000
        too_large = JSONResponse(
            status_code=413, content={"detail": "请求内容过大，请拆分文件或缩短对话"}
        )
        try:
            if int(headers.get(b"content-length", b"0")) > limit:
                return await too_large(scope, receive, send)
        except ValueError:
            return await JSONResponse(status_code=400, content={"detail": "无效请求长度"})(
                scope, receive, send
            )
        consumed = 0
        response_started = False

        async def limited_receive():
            nonlocal consumed
            message = await receive()
            if message["type"] == "http.request":
                consumed += len(message.get("body", b""))
                if consumed > limit:
                    raise BodyTooLarge
            return message

        async def tracked_send(message):
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracked_send)
        except BodyTooLarge:
            if not response_started:
                await too_large(scope, receive, send)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    store = KnowledgeStore(settings.data_dir, settings.max_documents, settings.max_total_chunks)
    retriever = Retriever(store, settings)
    engine = ChatEngine(store, retriever, settings)
    auth = AuthStore(store)
    throttle = LoginThrottle()
    security_policy = content_security_policy(settings)

    def current_user(request: Request) -> User:
        if not settings.auth_required:
            return LOCAL_USER if settings.open_access_role == "admin" else GUEST_USER
        user = auth.user_for_token(request.cookies.get(SESSION_COOKIE, ""))
        if user is None:
            raise HTTPException(status_code=401, detail="请先登录")
        return user

    async def embed_in_background(document_id: str) -> None:
        # Runs after the upload response; the first semantic search then needs no embedding.
        try:
            await retriever.embed_document(document_id)
        except Exception as exc:
            # Not fatal: the next semantic search embeds whatever is still missing.
            # Provider messages can contain keys or URLs, so only the type is logged.
            logger.warning("background embedding skipped: %s", type(exc).__name__)

    def require_admin(user: User = Depends(current_user)) -> User:
        if not user.is_admin:
            raise HTTPException(status_code=403, detail="只有管理员可以导入或删除文档")
        return user

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        if settings.seed_samples:
            try:
                await asyncio.to_thread(seed_samples, store, settings)
            except (DocumentError, OSError) as exc:
                # Existing user data must remain accessible even if optional demo seeding fails.
                application.state.startup_notice = (
                    "示例文档未能全部载入；已有文档可继续使用，请检查知识库容量或手动导入。"
                )
                logger.warning("sample seeding skipped: %s", type(exc).__name__)
        yield

    app = FastAPI(
        title="知屿 · Agent + RAG",
        version="0.3.0",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )
    app.state.store = store
    app.state.auth = auth
    app.state.engine = engine
    app.state.settings = settings
    app.state.startup_notice = ""
    app.state.chat_semaphore = asyncio.Semaphore(settings.max_concurrent_chats)
    app.state.import_semaphore = asyncio.Semaphore(1)
    app.add_middleware(BodyLimitMiddleware, max_bytes=(settings.max_upload_mb + 1) * 1024 * 1024)
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=[host.strip() for host in settings.allowed_hosts.split(",")],
    )

    @app.middleware("http")
    async def local_security(request: Request, call_next):
        # Stop hostile websites from posting files or triggering paid requests to localhost.
        origin = request.headers.get("origin")
        if request.url.path.startswith("/api/") and request.method not in {
            "GET",
            "HEAD",
            "OPTIONS",
        }:
            if request.headers.get("sec-fetch-site") == "cross-site":
                return JSONResponse(
                    status_code=403, content={"detail": "拒绝跨站请求；请从本站页面操作"}
                )
            if origin:
                parsed = urlparse(origin)
                if (
                    parsed.netloc != request.headers.get("host")
                    or parsed.scheme != request.url.scheme
                ):
                    return JSONResponse(status_code=403, content={"detail": "仅允许同源操作"})
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = security_policy
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, exc: RequestValidationError):
        # Do not echo user text or file contents in validation responses.
        locations = [".".join(str(item) for item in error["loc"][1:]) for error in exc.errors()]
        return JSONResponse(
            status_code=422, content={"detail": "参数格式或范围不正确：" + "、".join(locations)}
        )

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/auth/state")
    def auth_state():
        # Public: lets the sign-in page explain first-run setup without exposing accounts.
        return {"auth_required": settings.auth_required, "has_users": auth.count_users() > 0}

    @app.post("/api/auth/login")
    async def login(body: LoginRequest, request: Request, response: Response):
        if not settings.auth_required:
            raise HTTPException(status_code=400, detail="当前实例未启用登录")
        client = request.client.host if request.client else "unknown"
        if throttle.blocked(client, body.username):
            raise HTTPException(status_code=429, detail="登录失败次数过多，请 10 分钟后再试")
        user = await asyncio.to_thread(auth.authenticate, body.username, body.password)
        if user is None:
            throttle.failure(client, body.username)
            raise HTTPException(status_code=401, detail="用户名或密码不正确")
        throttle.success(client, body.username)
        lifetime = timedelta(days=settings.session_days)
        token = await asyncio.to_thread(auth.create_session, user, lifetime)
        response.set_cookie(
            SESSION_COOKIE,
            token,
            max_age=int(lifetime.total_seconds()),
            httponly=True,
            samesite="lax",
            secure=settings.session_cookie_secure,
            path="/",
        )
        return {"user": user.public()}

    @app.post("/api/auth/logout")
    def logout(request: Request, response: Response):
        auth.revoke_session(request.cookies.get(SESSION_COOKIE, ""))
        response.delete_cookie(SESSION_COOKIE, path="/")
        return {"signed_out": True}

    @app.get("/api/auth/me")
    def me(user: User = Depends(current_user)):
        return {"user": user.public(), "auth_required": settings.auth_required}

    @app.get("/api/status")
    def status(user: User = Depends(current_user)):
        offered = [
            name
            for name, allowed in (
                ("浏览器模型", settings.allow_browser_model),
                ("你自己的 API Key", settings.allow_visitor_keys),
            )
            if allowed
        ]
        alternatives = (
            f"也可以在工作台的「回答模型」中改用{'或'.join(offered)}。" if offered else ""
        )
        # Which variable to set is for administrators; other people only need the effect.
        unconfigured = (
            f"服务器未配置 {settings.api_key_env}（{settings.provider_label}）；可先使用本地检索。"
            if user.is_admin
            else "此实例没有配置服务器模型；可先使用本地检索。"
        )
        return {
            "name": "知屿",
            "version": "0.3.0",
            "model": settings.chat_model,
            "chat_provider": settings.chat_provider,
            "provider_label": settings.provider_label,
            "api_key_env": settings.api_key_env,
            "model_configured": settings.model_configured,
            "embedding_provider": settings.embedding_provider,
            "retrieval_modes": settings.retrieval_modes,
            "default_retrieval": settings.default_retrieval,
            **store.stats(),
            "tools": TOOL_INFO,
            "limits": {"upload_mb": settings.max_upload_mb, "top_k": 8},
            "visitor_keys": visitor_key_status(settings),
            "browser_model": browser_model_status(settings),
            "embedding_models": embedding_status(settings, store.text_characters()),
            "notice": (
                f"服务器已配置 {settings.provider_label} 的 API Key；尚未验证连接或余额。使用服务器模型时，问题、对话和检索到的文档片段会发送给 {settings.provider_label}。"
                if settings.model_configured
                else unconfigured + alternatives
            )
            + app.state.startup_notice,
            # The same start-up message on its own, for pages that word the rest themselves.
            "startup_notice": app.state.startup_notice,
        }

    @app.get("/api/documents")
    def documents(request: Request, _user: User = Depends(current_user)):
        """The library, or with `?metadata_filter=<JSON>` the documents that filter matches.

        The filter is the chat request's object, matched by the same code, so a client
        can preview a filter without re-implementing the rules. Only a narrowing: the
        same caller gets every document by leaving the parameter out.
        """
        given = request.query_params.getlist("metadata_filter")
        if not given:
            return {"documents": store.list_documents()}
        try:
            # One parameter, short enough for a request line (chat carries filters in a
            # body), and JSON without a repeated key: nothing is dropped or merged quietly.
            if len(given) > 1 or len(request.scope["query_string"]) > MAX_FILTER_QUERY_BYTES:
                raise ValueError("repeated or oversized metadata_filter")
            wanted = parse_filter(json.loads(given[0], object_pairs_hook=_unique_keys))
        except (ValueError, RecursionError) as exc:
            # Same fixed text as a rejected chat filter; the client's input is not echoed.
            raise HTTPException(
                status_code=422, detail="参数格式或范围不正确：metadata_filter"
            ) from exc
        if not wanted:
            return {"documents": store.list_documents()}
        return {"documents": store.list_documents(store.filter_documents(wanted))}

    @app.get("/api/facets")
    def facets(_user: User = Depends(current_user)):
        # An aggregate of the metadata GET /api/documents already returns to the same users.
        return summarize(found for _, found in store.document_facets())

    @app.post("/api/documents")
    async def upload_document(
        background: BackgroundTasks,
        file: UploadFile = File(...),
        _admin: User = Depends(require_admin),
    ):
        try:
            content = await file.read(settings.max_upload_mb * 1024 * 1024 + 1)
            if len(content) > settings.max_upload_mb * 1024 * 1024:
                raise HTTPException(
                    status_code=413, detail=f"文件超过 {settings.max_upload_mb} MB 限制"
                )
            async with app.state.import_semaphore:
                parsed = await asyncio.to_thread(
                    parse_document, file.filename or "", content, settings
                )
                document, duplicate = await asyncio.to_thread(store.add_document, parsed)
            if not duplicate and settings.embedding_provider != "none":
                background.add_task(embed_in_background, document["id"])
            return {"document": document, "duplicate": duplicate}
        except DocumentError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            await file.close()

    @app.post("/api/documents/seed")
    async def seed(_admin: User = Depends(require_admin)):
        async with app.state.import_semaphore:
            try:
                return await asyncio.to_thread(seed_samples, store, settings)
            except DocumentError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/documents/{document_id}")
    def document_detail(document_id: str, _user: User = Depends(current_user)):
        valid_document_id(document_id)
        doc = store.get_document(document_id)
        if doc is None:
            raise HTTPException(status_code=404, detail="文档不存在或已被删除")
        doc["text_origin"] = store.text_origin(document_id)
        return {"document": doc, "chunks": store.chunks([document_id])}

    @app.delete("/api/documents/{document_id}")
    def delete_document(document_id: str, _admin: User = Depends(require_admin)):
        valid_document_id(document_id)
        if not store.delete_document(document_id):
            raise HTTPException(status_code=404, detail="文档不存在或已被删除")
        return {"deleted": True}

    def check_chat_request(body: ChatRequest) -> None:
        """The checks both chat endpoints make before taking a slot."""
        if body.visitor_key is not None and not settings.allow_visitor_keys:
            raise HTTPException(
                status_code=403,
                detail="此实例未开启“使用我的 API Key”；请改用服务器模型或本地检索",
            )
        if body.mode == "retrieve":
            if not settings.allow_browser_model:
                raise HTTPException(
                    status_code=403,
                    detail="此实例未开启浏览器模型；请改用其他回答模型或本地检索",
                )
            if len(body.message) > BROWSER_MAX_QUESTION_CHARS:
                raise HTTPException(
                    status_code=400,
                    detail=f"浏览器模型的上下文很小，问题请控制在 {BROWSER_MAX_QUESTION_CHARS} 个字符以内",
                )
        if app.state.chat_semaphore.locked():
            raise HTTPException(status_code=429, detail="并发问答已达上限，请等待当前请求完成")

    def chat_error(exc: Exception, user: User, started: float) -> HTTPException:
        """The fixed status and message a failed turn reports; never provider text."""
        if isinstance(exc, HTTPException):
            return exc
        if isinstance(exc, ModelNotConfigured):
            # The missing variable is named for administrators only.
            detail = (
                str(exc)
                if user.is_admin
                else "此实例没有配置服务器模型；请切换到“本地检索”，或在「回答模型」中改用其他选项"
            )
            return HTTPException(status_code=503, detail=detail)
        if isinstance(exc, VisitorModelError):
            # Already a fixed message.
            return HTTPException(status_code=exc.status_code, detail=str(exc))
        if isinstance(exc, ModelServiceError):
            return HTTPException(status_code=502, detail=str(exc))
        if isinstance(exc, ValueError):
            return HTTPException(status_code=400, detail="请求无法完成，请检查文档选择和模型配置")
        if isinstance(exc, RetrievalError):
            return HTTPException(status_code=exc.status_code, detail=str(exc))
        if isinstance(exc, AuthenticationError):
            return HTTPException(
                status_code=502,
                detail="服务器的模型或向量模型服务认证失败；需要管理员检查服务器上的 API Key",
            )
        if isinstance(exc, RateLimitError):
            return HTTPException(
                status_code=429,
                detail="模型或向量模型服务限流，请稍后重试；管理员可检查服务器账户的额度",
            )
        if isinstance(exc, (TimeoutError, APITimeoutError, httpx.TimeoutException)):
            return HTTPException(status_code=504, detail="请求超时；请缩小问题或文档范围后重试")
        if isinstance(exc, (APIConnectionError, httpx.ConnectError, ConnectionError)):
            return HTTPException(
                status_code=502,
                detail="服务器无法连接模型或向量模型服务，请稍后重试；管理员可检查服务地址和网络",
            )
        if isinstance(exc, OllamaResponseError):
            if exc.status_code == 404:
                detail = "Ollama 中没有找到向量模型；需要管理员用 ollama pull 安装 OLLAMA_EMBEDDING_MODEL 指定的模型"
            elif exc.status_code == 429:
                detail = "Ollama 向量模型服务限流，请稍后重试"
            else:
                detail = "Ollama 向量模型请求失败；需要管理员检查 Ollama 服务状态和向量模型配置"
            return HTTPException(status_code=429 if exc.status_code == 429 else 502, detail=detail)
        if isinstance(exc, APIStatusError):
            detail = (
                "服务器的模型服务账户余额不足；需要管理员充值后重试"
                if exc.status_code == 402
                else "模型或向量模型服务拒绝了请求；需要管理员检查服务器上的模型名称、权限和配置"
            )
            return HTTPException(status_code=502, detail=detail)
        # Provider exception messages can contain keys, URLs, and private text. Do not echo/log them.
        logger.error(
            "chat failed: %s after %dms",
            type(exc).__name__,
            (time.perf_counter() - started) * 1000,
        )
        return HTTPException(
            status_code=500,
            detail="问答暂时失败，请稍后重试；错误详情只记录在服务器，不会发送到浏览器",
        )

    @app.post("/api/chat", response_model=ChatResponse)
    async def chat(body: ChatRequest, user: User = Depends(current_user)):
        check_chat_request(body)
        started = time.perf_counter()
        try:
            async with app.state.chat_semaphore, asyncio.timeout(settings.request_timeout):
                return await engine.answer(body)
        except Exception as exc:
            # A visitor-key failure is not chained, so provider text cannot follow it.
            cause = None if isinstance(exc, VisitorModelError) else exc
            raise chat_error(exc, user, started) from cause

    @app.post("/api/chat/stream", response_model=None)
    async def chat_stream(body: ChatRequest, user: User = Depends(current_user)):
        """/api/chat as server-sent events: progress while the answer is generated, then
        `final` with exactly the JSON /api/chat returns, or `error` with its status and
        fixed message. Failures before any work starts are plain HTTP errors."""
        check_chat_request(body)
        started = time.perf_counter()
        semaphore = app.state.chat_semaphore
        await semaphore.acquire()
        deadline = asyncio.get_running_loop().time() + settings.request_timeout
        try:
            async with asyncio.timeout_at(deadline):
                turn = await engine.prepare(body)
        except Exception as exc:
            semaphore.release()
            cause = None if isinstance(exc, VisitorModelError) else exc
            raise chat_error(exc, user, started) from cause
        queue: asyncio.Queue = asyncio.Queue()

        def emit(name: str, data: dict) -> None:
            queue.put_nowait((name, data))

        async def produce() -> None:
            try:
                async with asyncio.timeout_at(deadline):
                    response = await engine.answer(body, emit=emit, turn=turn)
                emit("final", response.model_dump(mode="json"))
            except Exception as exc:
                error = chat_error(exc, user, started)
                emit("error", {"status": error.status_code, "detail": error.detail})
            finally:
                # Also reached when the client went away and the task was cancelled.
                semaphore.release()
                queue.put_nowait(None)

        # Started here, not in the body iterator, so the slot is released even if the
        # response is never iterated.
        task = asyncio.create_task(produce())

        async def events():
            try:
                while True:
                    try:
                        item = await asyncio.wait_for(queue.get(), HEARTBEAT_SECONDS)
                    except TimeoutError:
                        yield ": keep-alive\n\n"
                        continue
                    if item is None:
                        return
                    name, data = item
                    yield f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
            finally:
                # The client disconnected (or the stream ended): stop generating now.
                task.cancel()

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


app = create_app()
