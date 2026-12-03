"""Cross-encoder reranking budget: one worker, bounded waiters, deadline, cancellation.

A fake ``sentence_transformers`` module stands in for the optional extra. Threading
events decide when a fake inference starts and ends, and a deadline that has to expire
is made to expire once the fake is known to be blocked (see ``deadline_after``), so no
test races a short wall-clock timeout against the worker thread picking a job up.
"""

import asyncio
import math
import re
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import ValidationError

import app.main as main_module
import app.rerank as rerank_module
from app.config import Settings
from app.ingest import parse_document
from app.main import create_app
from app.rerank import (
    CoverageReranker,
    CrossEncoderReranker,
    RerankBusy,
    RerankError,
    RerankGate,
    RerankTimeout,
    create_reranker,
)
from app.retrieval import RetrievalBusy, RetrievalError, RetrievalTimeout, Retriever
from app.store import KnowledgeStore

SCORE = re.compile(r"#(\d+(?:\.\d+)?)$")
WAIT = 5  # upper bound for "this must happen"; never the expected duration
RUNNING = "加载模型"  # the timeout text of a job that had started
QUEUED = "一直在排队"  # the timeout text of a job that never got the worker


class FakeModel:
    """Scores a passage by its trailing '#<number>'; can block inside predict."""

    def __init__(self, model_name, max_length=None):
        self.model_name = model_name
        self.max_length = max_length
        self.calls: list[dict] = []
        self.started = threading.Event()
        self.release = threading.Event()
        self.release.set()  # non-blocking unless a test clears it
        self.active = 0
        self.peak = 0
        self.guard = threading.Lock()

    def predict(self, pairs, batch_size=32, show_progress_bar=None):
        with self.guard:
            self.calls.append(
                {"pairs": list(pairs), "batch_size": batch_size, "progress": show_progress_bar}
            )
            self.active += 1
            self.peak = max(self.peak, self.active)
        self.started.set()
        assert self.release.wait(WAIT), "test never released the fake model"
        with self.guard:
            self.active -= 1
        return [float(match[1]) if (match := SCORE.search(text)) else 0.0 for _, text in pairs]

    def block(self) -> "FakeModel":
        """Forget earlier calls; the next predict blocks until `release.set()`."""
        self.calls.clear()
        self.started.clear()
        self.release.clear()
        self.peak = 0
        return self


def install(monkeypatch, factory) -> None:
    module = types.ModuleType("sentence_transformers")
    module.CrossEncoder = factory
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)


@pytest.fixture
def fake_models(monkeypatch):
    """Install a fake sentence_transformers; returns the list of constructed models."""
    built: list[FakeModel] = []

    def factory(model_name, max_length=None):
        model = FakeModel(model_name, max_length)
        built.append(model)
        return model

    install(monkeypatch, factory)
    return built


def candidates(*scores: float) -> list[dict]:
    return [{"id": f"c{index}", "text": f"passage #{score}"} for index, score in enumerate(scores)]


def blocking_reranker(fake_models, **options) -> tuple[CrossEncoderReranker, FakeModel]:
    """A loaded reranker whose next predict blocks until `model.release.set()`."""
    reranker = CrossEncoderReranker("fake", **options)
    reranker.rerank("warm", candidates(1.0), 1)
    return reranker, fake_models[-1].block()


def settle(condition) -> None:
    limit = time.monotonic() + WAIT
    while not condition():
        assert time.monotonic() < limit, "condition never became true"
        time.sleep(0.002)


async def until(condition) -> None:
    # Polls on the loop: it must not need a thread of the pool some tests fill up.
    async with asyncio.timeout(WAIT):
        while not condition():
            await asyncio.sleep(0.002)


async def drained(gate: RerankGate) -> None:
    await until(lambda: gate.pending == 0)


class Patched:
    """A module seen through replaced attributes; the module itself is left alone."""

    def __init__(self, module, **replaced):
        self._module = module
        self.__dict__.update(replaced)

    def __getattr__(self, name):
        return getattr(self._module, name)


@contextmanager
def deadline_after(event: threading.Event):
    """Make the gate's deadline expire exactly when `event` is set, whatever its length.

    Only ``asyncio.wait`` as app.rerank sees it is replaced: it waits for the event and
    then performs the real wait with no time left.
    """

    async def wait(futures, timeout=None):
        await until(event.is_set)
        return await asyncio.wait(futures, timeout=0)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(rerank_module, "asyncio", Patched(asyncio, wait=wait))
        yield


# ---- the gate ----------------------------------------------------------


def test_gate_runs_one_job_at_a_time_and_refuses_beyond_its_seats():
    gate = RerankGate(waiting=1)
    started, release = threading.Event(), threading.Event()
    running = []

    def work(_should_stop):
        running.append(threading.current_thread().name)
        started.set()
        assert release.wait(WAIT)
        return len(running)

    async def run():
        try:
            first = asyncio.create_task(gate.run(work, WAIT))
            await until(started.is_set)
            second = asyncio.create_task(gate.run(work, WAIT))
            await asyncio.sleep(0)  # let the second be admitted
            assert gate.pending == 2
            with pytest.raises(RerankBusy, match="排队已满"):
                await gate.run(work, WAIT)
            assert len(running) == 1  # the waiter has not started: one thread only
            release.set()
            assert await asyncio.gather(first, second) == [1, 2]
            await drained(gate)
        finally:
            release.set()

    asyncio.run(run())
    assert len(set(running)) == 1 and running[0].startswith("zhiyu-rerank")


def test_timeout_does_not_free_the_seat_until_the_thread_ends(caplog):
    gate = RerankGate(waiting=0)
    started, release = threading.Event(), threading.Event()

    def stuck(_should_stop):
        started.set()
        assert release.wait(WAIT)
        return "late"

    async def run():
        try:
            with deadline_after(started), pytest.raises(RerankTimeout, match=RUNNING):
                await gate.run(stuck, WAIT)
            assert gate.pending == 1  # the thread is still inside `stuck`
            with pytest.raises(RerankBusy):
                await gate.run(lambda _stop: "never", WAIT)
            release.set()
            await drained(gate)
            assert await gate.run(lambda _stop: "ok", WAIT) == "ok"
        finally:
            release.set()

    asyncio.run(run())
    # The operator is told what a persistent 429/504 means.
    assert "rerank timed out" in caplog.text and "must be restarted" in caplog.text


def test_timeout_while_queued_says_so_keeps_the_seat_and_never_runs():
    gate = RerankGate(waiting=1)
    started, release = threading.Event(), threading.Event()
    ran = []

    def first_work(_should_stop):
        started.set()
        assert release.wait(WAIT)

    async def run():
        try:
            first = asyncio.create_task(gate.run(first_work, WAIT))
            await until(started.is_set)
            # The only thread is busy, so this job cannot start however short the deadline.
            with pytest.raises(RerankTimeout, match=QUEUED) as late:
                await gate.run(lambda _stop: ran.append(1), 0.01)
            assert RUNNING not in str(late.value)
            assert gate.pending == 2  # still counted until the worker reaches and skips it
            with pytest.raises(RerankBusy):
                await gate.run(lambda _stop: None, WAIT)
            release.set()
            await first
            await drained(gate)
            assert ran == []
        finally:
            release.set()

    asyncio.run(run())


def test_cancelled_waiter_keeps_its_seat_and_never_runs():
    gate = RerankGate(waiting=1)
    started, release = threading.Event(), threading.Event()
    ran = []

    def first_work(_should_stop):
        started.set()
        assert release.wait(WAIT)

    async def run():
        try:
            first = asyncio.create_task(gate.run(first_work, WAIT))
            await until(started.is_set)
            queued = asyncio.create_task(gate.run(lambda _stop: ran.append(1), WAIT))
            await asyncio.sleep(0)
            queued.cancel()
            with pytest.raises(asyncio.CancelledError):
                await queued
            # The seat is returned by the worker thread, not by the cancellation.
            assert gate.pending == 2
            with pytest.raises(RerankBusy):
                await gate.run(lambda _stop: None, WAIT)
            release.set()
            await first
            await drained(gate)
            assert ran == []
        finally:
            release.set()

    asyncio.run(run())


def test_gate_reports_work_errors_and_frees_the_seat():
    gate = RerankGate(waiting=0)

    def broken(_should_stop):
        raise RerankError("boom")

    async def run():
        with pytest.raises(RerankError, match="boom"):
            await gate.run(broken, WAIT)
        await drained(gate)
        assert await gate.run(lambda _stop: 7, WAIT) == 7

    asyncio.run(run())


def test_gate_is_not_bound_to_one_event_loop():
    gate = RerankGate(waiting=0)
    for expected in (1, 2):
        assert asyncio.run(gate.run(lambda _stop, value=expected: value, WAIT)) == expected


# ---- the cross-encoder -------------------------------------------------


def test_predict_is_batched_longest_first_and_the_tokenizer_does_the_cutting(fake_models):
    reranker = CrossEncoderReranker("fake", batch_size=2, max_length=64)
    pool = candidates(0.2, 0.9, 0.5, 0.9, 0.1)
    pool[2]["text"] = "x" * 10_000 + " #0.5"  # an oversized legacy chunk
    query = "q" * 10_000
    result = reranker.rerank(query, pool, 3)
    model = fake_models[0]
    assert model.max_length == 64  # truncation is the tokenizer's job, in tokens
    assert [len(call["pairs"]) for call in model.calls] == [2, 2, 1]
    assert all(call["batch_size"] == 2 and call["progress"] is False for call in model.calls)
    # No character pre-cut: the query and the longest passage arrive whole, in batch one.
    assert model.calls[0]["pairs"][0] == (query, pool[2]["text"])
    # Ties keep the retriever's order.
    assert [item["id"] for item in result] == ["c1", "c3", "c2"]


def test_rows_without_text_are_scored_as_empty_passages(fake_models):
    pool = [{"id": "missing"}, {"id": "none", "text": None}, *candidates(0.3)]
    result = CrossEncoderReranker("fake").rerank("q", pool, 3)
    assert [item["id"] for item in result] == ["c0", "missing", "none"]
    assert [text for _, text in fake_models[0].calls[0]["pairs"]] == ["passage #0.3", "", ""]


def test_concurrent_first_use_loads_the_model_once(monkeypatch):
    built = []
    overlap = threading.Event()
    lined_up = threading.Barrier(6)

    def slow_factory(model_name, max_length=None):
        built.append(model_name)
        if len(built) > 1:
            overlap.set()
        # Stay inside the constructor long enough for an unguarded second load to show up.
        overlap.wait(0.2)
        return FakeModel(model_name, max_length)

    install(monkeypatch, slow_factory)
    reranker = CrossEncoderReranker("fake")

    def first_use(_):
        lined_up.wait(WAIT)
        return reranker.rerank("q", candidates(0.1, 0.9), 1)

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(first_use, range(6)))
    assert len(built) == 1
    assert all(result[0]["id"] == "c1" for result in results)


def test_failed_load_is_explicit_private_and_retried(monkeypatch, caplog):
    attempts = []

    def factory(model_name, max_length=None):
        attempts.append(model_name)
        if len(attempts) == 1:
            raise OSError("401 from https://hub.example/secret-token")
        return FakeModel(model_name, max_length)

    install(monkeypatch, factory)
    reranker = CrossEncoderReranker("fake")
    with pytest.raises(RerankError, match="重排模型加载失败") as failure:
        reranker.rerank("q", candidates(0.1), 1)
    assert "secret" not in str(failure.value)
    assert "OSError" in caplog.text and "secret" not in caplog.text  # the type only
    assert reranker._model is None  # a failure is not cached
    assert reranker.rerank("q", candidates(0.1, 0.9), 1)[0]["id"] == "c1"
    assert len(attempts) == 2


def test_missing_extra_does_not_poison_the_instance(monkeypatch, fake_models):
    reranker = CrossEncoderReranker("fake")
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "sentence_transformers", None)
        with pytest.raises(RerankError, match="sentence-transformers"):
            reranker.rerank("q", candidates(0.1), 1)
    assert reranker.rerank("q", candidates(0.1, 0.9), 1)[0]["id"] == "c1"


@pytest.mark.parametrize(
    "scores", [[math.nan, 0.1], [math.inf, 0.1], [0.5], [[0.1, 0.2], [0.3, 0.4]], None]
)
def test_invalid_scores_fail_instead_of_ordering_arbitrarily(fake_models, scores):
    reranker = CrossEncoderReranker("fake")
    reranker.rerank("q", candidates(1.0), 1)
    fake_models[0].predict = lambda pairs, **_: scores
    with pytest.raises(RerankError, match="分数数量或数值无效"):
        reranker.rerank("q", candidates(0.1, 0.9), 2)


def test_inference_failure_is_explicit_and_private(fake_models, caplog):
    reranker = CrossEncoderReranker("fake")
    reranker.rerank("q", candidates(1.0), 1)

    def out_of_memory(pairs, **_):
        raise RuntimeError("MPS backend out of memory at /Users/someone/private")

    fake_models[0].predict = out_of_memory
    with pytest.raises(RerankError, match="重排模型推理失败") as failure:
        reranker.rerank("q", candidates(0.1, 0.9), 2)
    assert "private" not in str(failure.value)
    assert "RuntimeError" in caplog.text and "private" not in caplog.text


def test_cancelled_rerank_holds_the_seat_and_stops_at_the_batch_boundary(fake_models):
    reranker, model = blocking_reranker(fake_models, batch_size=2, max_waiting=0)

    async def run():
        try:
            task = asyncio.create_task(reranker.arerank("q", candidates(1, 2, 3, 4, 5), 2))
            await until(model.started.is_set)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert reranker._gate.pending == 1  # inference cannot be killed
            with pytest.raises(RerankBusy):
                await reranker.arerank("q", candidates(1), 1)
            model.release.set()
            await drained(reranker._gate)
            assert len(model.calls) == 1  # batches 2 and 3 were never started
            assert (await reranker.arerank("q", candidates(1, 9), 1))[0]["id"] == "c1"
        finally:
            model.release.set()

    asyncio.run(run())


def test_request_deadline_above_the_rerank_is_a_cancellation(fake_models):
    reranker, model = blocking_reranker(fake_models, batch_size=2, timeout=WAIT)
    scopes = []

    async def request():
        # The shape of main.py: asyncio.timeout(request_timeout) around the whole chat.
        async with asyncio.timeout(None) as scope:
            scopes.append(scope)
            await reranker.arerank("q", candidates(1, 2, 3), 1)

    async def run():
        try:
            task = asyncio.create_task(request())
            await until(model.started.is_set)
            scopes[0].reschedule(asyncio.get_running_loop().time())  # the deadline is now
            with pytest.raises(TimeoutError) as failure:
                await task
            assert not isinstance(failure.value, RerankError)
            assert reranker._gate.pending == 1
            model.release.set()
            await drained(reranker._gate)
            assert len(model.calls) == 1
        finally:
            model.release.set()

    asyncio.run(run())


def test_concurrent_reranks_run_one_at_a_time(fake_models):
    reranker, model = blocking_reranker(fake_models, batch_size=1)

    async def run():
        try:
            calls = [
                asyncio.create_task(reranker.arerank("q", candidates(0.1, 0.9, 0.5), 1))
                for _ in range(6)
            ]
            await until(lambda: model.started.is_set() and reranker._gate.pending == 6)
            await asyncio.sleep(0.05)  # room for a second thread to show up, were there one
            assert model.active == 1
            model.release.set()
            results = await asyncio.gather(*calls)
        finally:
            model.release.set()
        assert all(result[0]["id"] == "c1" for result in results)

    asyncio.run(run())
    assert model.peak == 1 and len(model.calls) == 18


def test_cold_load_slower_than_the_deadline_loads_once_and_recovers(monkeypatch):
    loading, loaded = threading.Event(), threading.Event()
    built: list[FakeModel] = []
    attempts = []

    def slow_factory(model_name, max_length=None):
        attempts.append(model_name)
        loading.set()
        assert loaded.wait(WAIT), "test never let the load finish"
        built.append(FakeModel(model_name, max_length))
        return built[-1]

    install(monkeypatch, slow_factory)
    reranker = CrossEncoderReranker("fake")

    async def run():
        try:
            with deadline_after(loading):
                results = await asyncio.gather(
                    reranker.arerank("q", candidates(0.1, 0.9), 1),
                    reranker.arerank("q", candidates(0.1, 0.9), 1),
                    return_exceptions=True,
                )
            assert [type(result) for result in results] == [RerankTimeout, RerankTimeout]
            assert RUNNING in str(results[0]) and QUEUED in str(results[1])
            assert reranker._gate.pending == 2  # the load goes on in the worker
            loaded.set()
            await drained(reranker._gate)
            # One load, and the abandoned jobs ran no inference once it finished.
            assert len(attempts) == 1 and built[0].calls == []
            assert (await reranker.arerank("q", candidates(0.1, 0.9), 1))[0]["id"] == "c1"
        finally:
            loaded.set()

    asyncio.run(run())


def test_rerank_settings_are_bounded_and_the_seats_are_derived(settings):
    defaults = Settings(_env_file=None)
    assert (
        defaults.rerank_timeout,
        defaults.rerank_batch_size,
        defaults.rerank_max_length,
    ) == (90, 8, 1024)
    for bad in (
        {"rerank_timeout": 0},
        {"rerank_timeout": 301},
        {"rerank_batch_size": 0},
        {"rerank_batch_size": 65},
        {"rerank_max_length": 63},
        {"rerank_max_length": 8193},
    ):
        with pytest.raises(ValidationError):
            Settings(_env_file=None, **bad)
    reranker = create_reranker(
        rerank_settings(
            settings,
            max_concurrent_chats=3,
            max_tool_calls=5,
            rerank_timeout=7,
            rerank_batch_size=4,
            rerank_max_length=512,
        )
    )
    # One running, plus a seat for every search the chat limits can admit at once.
    assert reranker._gate.capacity == 1 + 3 * 5
    assert (reranker.timeout, reranker.batch_size, reranker.max_length) == (7, 4, 512)


# ---- retriever and API -------------------------------------------------

DOCUMENT = ("rag.md", "# RAG\n\nRAG 先检索再生成。".encode())


def rerank_settings(settings, **overrides) -> Settings:
    """Validated cross-encoder settings; two seats (one running, one waiting) by default."""
    values = {
        **settings.model_dump(),
        "rerank_provider": "cross_encoder",
        "max_concurrent_chats": 1,
        "max_tool_calls": 1,
        **overrides,
    }
    return Settings(**values, _env_file=None)


def library(settings) -> KnowledgeStore:
    store = KnowledgeStore(settings.data_dir)
    store.add_document(parse_document(*DOCUMENT, settings))
    return store


class ScriptedSearches(BaseChatModel):
    """Agent: one turn of `searches` parallel search_knowledge calls, then an answer."""

    searches: int = 1

    @property
    def _llm_type(self):
        return "unit-test-scripted-searches"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if any(isinstance(message, ToolMessage) for message in messages):
            answer = AIMessage(content="RAG 先检索再生成。[S1]")
        else:
            answer = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_knowledge",
                        "args": {"query": f"RAG {index}"},
                        "id": f"call-{index}",
                        "type": "tool_call",
                    }
                    for index in range(self.searches)
                ],
            )
        return ChatResult(generations=[ChatGeneration(message=answer)])


class ScriptedAnswer(ScriptedSearches):
    """RAG: answers from whatever evidence the prompt carries."""

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        answer = AIMessage(content="RAG 先检索再生成。[S1]")
        return ChatResult(generations=[ChatGeneration(message=answer)])


def chat_app(settings, monkeypatch, model=None, **overrides):
    """An app with one document, cross-encoder reranking and, if given, a scripted model."""
    config = rerank_settings(settings, deepseek_api_key="not-a-real-key", **overrides)
    if model is not None:
        monkeypatch.setattr("app.engine.build_model", lambda _settings: model)
    app = create_app(config)
    app.state.store.add_document(parse_document(*DOCUMENT, config))
    return app, app.state.engine.retriever.reranker._gate


def test_search_fails_loudly_on_timeout_and_overload(settings, fake_models):
    config = rerank_settings(settings)
    retriever = Retriever(library(config), config)

    async def run():
        assert (await retriever.search("RAG"))[0]["name"] == "rag.md"  # loads the model
        model = fake_models[0].block()
        try:
            with deadline_after(model.started):
                with pytest.raises(RetrievalTimeout, match=RUNNING) as late:
                    await retriever.search("RAG")
                assert late.value.status_code == 504
                # The next one waits behind the abandoned job and is told so.
                with pytest.raises(RetrievalTimeout, match=QUEUED):
                    await retriever.search("RAG")
            # Both seats are held by jobs nobody waits for: refused, not served un-reranked.
            with pytest.raises(RetrievalBusy, match="排队已满") as busy:
                await retriever.search("RAG")
            assert busy.value.status_code == 429
            model.release.set()
            await drained(retriever.reranker._gate)
            assert len(model.calls) == 1  # the abandoned jobs ran nothing further
            assert (await retriever.search("RAG"))[0]["name"] == "rag.md"
        finally:
            model.release.set()

    asyncio.run(run())


def test_blocked_rerank_leaves_the_shared_thread_pool_free(settings, fake_models):
    config = rerank_settings(settings)
    retriever = Retriever(library(config), config)

    async def run():
        # One shared worker: before the fix a single stuck rerank starved every to_thread.
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=1))
        await retriever.search("RAG")
        model = fake_models[0].block()
        try:
            search = asyncio.create_task(retriever.search("RAG"))
            await until(model.started.is_set)
            assert await asyncio.wait_for(asyncio.to_thread(lambda: "free"), WAIT) == "free"
            model.release.set()
            assert (await search)[0]["name"] == "rag.md"
        finally:
            model.release.set()

    asyncio.run(run())


def test_cheap_rerankers_are_unchanged_and_start_no_rerank_thread(settings):
    retriever = Retriever(library(settings), settings)
    assert isinstance(retriever.reranker, CoverageReranker)
    assert not hasattr(retriever.reranker, "arerank")
    before = set(threading.enumerate())
    assert asyncio.run(retriever.search("RAG"))[0]["name"] == "rag.md"
    started = set(threading.enumerate()) - before
    assert not any(thread.name.startswith("zhiyu-rerank") for thread in started)


def test_retrieval_error_keeps_its_default_status():
    assert RetrievalError("x").status_code == 502


@pytest.mark.parametrize(
    "mode,model",
    [("search", None), ("rag", ScriptedAnswer()), ("agent", ScriptedSearches())],
)
def test_api_reports_rerank_timeout_and_overload_in_every_mode(
    settings, fake_models, monkeypatch, mode, model
):
    app, gate = chat_app(settings, monkeypatch, model)
    request = {"message": "RAG", "mode": mode}
    with TestClient(app) as client:
        ok = client.post("/api/chat", json=request)
        assert ok.status_code == 200 and ok.json()["sources"]
        fake = fake_models[0].block()
        try:
            with deadline_after(fake.started):
                late = client.post("/api/chat", json=request)
                assert late.status_code == 504 and RUNNING in late.json()["detail"]
                queued = client.post("/api/chat", json=request)
                assert queued.status_code == 504 and QUEUED in queued.json()["detail"]
            busy = client.post("/api/chat", json=request)
            assert busy.status_code == 429 and "排队已满" in busy.json()["detail"]
            assert "重启服务" in busy.json()["detail"]
            fake.release.set()
            settle(lambda: gate.pending == 0)
            assert len(fake.calls) == 1
            again = client.post("/api/chat", json=request)
            assert again.status_code == 200 and again.json()["sources"]
        finally:
            fake.release.set()


def test_api_reports_a_missing_extra_as_502(settings, monkeypatch):
    app, _ = chat_app(settings, monkeypatch)
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with TestClient(app) as client:
        missing = client.post("/api/chat", json={"message": "RAG"})
    assert missing.status_code == 502
    assert "sentence-transformers" in missing.json()["detail"]


def test_api_request_deadline_is_the_generic_504_and_the_seat_stays_held(
    settings, fake_models, monkeypatch
):
    app, gate = chat_app(settings, monkeypatch)
    with TestClient(app) as client:
        assert client.post("/api/chat", json={"message": "RAG"}).status_code == 200
        fake = fake_models[0].block()

        @asynccontextmanager
        async def request_timeout(_seconds):
            # REQUEST_TIMEOUT, made to expire once the fake is inside predict.
            async with asyncio.timeout(None) as scope:

                async def expire():
                    await until(fake.started.is_set)
                    scope.reschedule(asyncio.get_running_loop().time())

                watcher = asyncio.create_task(expire())
                try:
                    yield
                finally:
                    watcher.cancel()

        monkeypatch.setattr(main_module, "asyncio", Patched(asyncio, timeout=request_timeout))
        try:
            late = client.post("/api/chat", json={"message": "RAG"})
            assert late.status_code == 504 and "请求超时" in late.json()["detail"]
            assert "重排" not in late.json()["detail"]
            assert gate.pending == 1  # the cancelled request did not free the thread
            fake.release.set()
            settle(lambda: gate.pending == 0)
        finally:
            fake.release.set()


def test_agent_turn_with_parallel_searches_reranks_them_one_at_a_time(
    settings, fake_models, monkeypatch
):
    app, gate = chat_app(settings, monkeypatch, ScriptedSearches(searches=3), max_tool_calls=3)
    seen = {}
    with TestClient(app) as client:
        assert client.post("/api/chat", json={"message": "RAG"}).status_code == 200
        fake = fake_models[0].block()

        def observe():
            try:
                # All three searches of the one turn are admitted while the first runs.
                settle(lambda: fake.started.is_set() and gate.pending == 3)
                time.sleep(0.05)  # room for a second thread to show up, were there one
                seen.update(pending=gate.pending, active=fake.active)
            finally:
                fake.release.set()

        observer = threading.Thread(target=observe)
        observer.start()
        try:
            response = client.post("/api/chat", json={"message": "RAG", "mode": "agent"})
        finally:
            fake.release.set()
            observer.join(WAIT)
    assert response.status_code == 200 and response.json()["sources"]
    assert seen == {"pending": 3, "active": 1}
    assert fake.peak == 1 and len(fake.calls) == 3


def test_agent_turn_refused_by_a_stuck_worker_abandons_its_admitted_searches(
    settings, fake_models, monkeypatch
):
    # Four seats: one running and three waiting.
    app, gate = chat_app(settings, monkeypatch, ScriptedSearches(searches=3), max_tool_calls=3)
    with TestClient(app) as client:
        assert client.post("/api/chat", json={"message": "RAG"}).status_code == 200
        fake = fake_models[0].block()
        try:
            with deadline_after(fake.started):
                # Two abandoned jobs: one stuck in predict, one waiting behind it.
                assert client.post("/api/chat", json={"message": "RAG"}).status_code == 504
                assert client.post("/api/chat", json={"message": "RAG"}).status_code == 504
            assert gate.pending == 2
            # Two of the three parallel searches get the last seats, the third is refused,
            # and the whole request fails.
            busy = client.post("/api/chat", json={"message": "RAG", "mode": "agent"})
            assert busy.status_code == 429 and "排队已满" in busy.json()["detail"]
            assert gate.pending == 4
            fake.release.set()
            settle(lambda: gate.pending == 0)
            # Its two admitted searches were abandoned with it: no inference ran for them.
            assert len(fake.calls) == 1
        finally:
            fake.release.set()
