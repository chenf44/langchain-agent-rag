"""Metadata filter: a narrowing that is resolved once on the server and applied everywhere.

The properties held here: no mode, tool or context read sees a document outside the
resolved scope; an empty scope stays empty at every layer; a malformed filter is
rejected instead of being ignored; facets follow the same sign-in rules as documents.
"""

import asyncio
import inspect
import json
import sqlite3
from urllib.parse import quote

import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings

import app.engine as engine_module
from app import facets
from app.auth import AuthStore
from app.config import Settings
from app.engine import (
    EMPTY_SCOPE_ANSWER,
    EMPTY_SCOPE_WARNING,
    ChatEngine,
    RunEvidence,
    make_tools,
    resolve_scope,
)
from app.facets import FilterError, document_facets, fold_filter, matches, parse_filter, summarize
from app.ingest import parse_document
from app.main import create_app
from app.reindex import reindex_all
from app.retrieval import Retriever
from app.schemas import ChatRequest
from app.store import KnowledgeStore
from scripts.reindex import run as reindex_cli
from tests.test_engine import ScriptedToolModel
from tests.test_reindex import LEGACY_META, legacy_md

INVALID = {"detail": "参数格式或范围不正确：metadata_filter"}

AGENT = """---
subtopic: Agent Loops
domain: Agent Architecture
exam_weight: 15%
objective: Explain the agent loop
tags: [agents, Loops, 3]
weight_num: 15
published: 2026-01-02
draft: false
nested: {owner: {team: core}}
_raw: internal
empty:
---
# Agent loop

The agent loop calls tools until done. keywordalpha RAG 检索
"""
RAG = """---
domain: Retrieval
exam_weight: 20%
tags: [rag, agents]
weight_num: "15"
draft: "False"
---
# RAG

Retrieval augmented generation. keywordalpha RAG 检索
"""
PLAIN = "# Plain\n\nNo metadata here. keywordalpha RAG 检索\n"
DOCUMENTS = (("agent.md", AGENT), ("rag.md", RAG), ("plain.md", PLAIN))


def upload(client, name, content):
    response = client.post(
        "/api/documents", files={"file": (name, content.encode("utf-8"), "text/plain")}
    )
    assert response.status_code == 200
    return response.json()["document"]["id"]


@pytest.fixture
def library(client):
    return {name.removesuffix(".md"): upload(client, name, content) for name, content in DOCUMENTS}


def chat(client, mode="search", **body):
    return client.post(
        "/api/chat", json={"message": "keywordalpha", "mode": mode, "top_k": 8, **body}
    )


def source_documents(response):
    return {source["document_id"] for source in response.json()["sources"]}


def configured(settings, **overrides) -> Settings:
    return Settings(_env_file=None, **{**settings.model_dump(), **overrides})


def forbid(monkeypatch, *targets):
    """Make each named callable fail the test when it is reached."""

    def forbidden(*args, **kwargs):
        raise AssertionError("must not be called for an empty scope")

    for target in targets:
        monkeypatch.setattr(target, forbidden)


# --- pure filter model -------------------------------------------------------------


def test_only_top_level_scalars_and_scalar_lists_are_filterable():
    found = document_facets(
        {
            "domain": " Agent  Architecture ",
            "tags": ["agents", 3, {"no": 1}, ["no"], None],
            "weight": 15.0,
            "draft": False,
            "nested": {"a": 1},
            "empty": None,
            "_raw": "internal",
            "long": "x" * 121,
            "ctl": "a‮b",
            "k" * 65: "too long a key",
        }
    )
    assert {key: sorted(values) for key, (_, values) in found.items()} == {
        "domain": ["agent architecture"],
        "tags": ["3", "agents"],
        "weight": ["15"],
        "draft": ["false"],
    }
    assert found["domain"][1]["agent architecture"] == "Agent Architecture"
    assert document_facets(None) == document_facets([1]) == document_facets("x") == {}


@pytest.mark.parametrize(
    "stored,wanted,expected",
    [
        ("15%", "15%", True),
        ("15%", "15", False),  # exact text, never a numeric or substring comparison
        ("15%", "１５％", True),  # full-width input folds to half-width
        (15, "15", True),
        (15.0, 15, True),
        ("15", 15, True),
        (0.15, "0.15", True),
        (True, "TRUE", True),
        ("False", False, True),
        ("Agent Architecture", "agent  architecture", True),
        ("Agent Architecture", "Agent", False),
        ("2026-01-02", "2026-01-02", True),
        ("领域", "领域", True),
    ],
)
def test_value_matching_is_exact_after_folding(stored, wanted, expected):
    wanted = fold_filter(parse_filter({"K": [wanted]}))
    assert matches(document_facets({"k": stored}), wanted) is expected


def test_filter_is_and_across_keys_or_within_a_key():
    metadata = {"domain": "Retrieval", "tags": ["rag", "agents"]}

    def hit(raw):
        return matches(document_facets(metadata), fold_filter(parse_filter(raw)))

    assert hit({"domain": ["Agent Architecture", "retrieval"]})
    assert hit({"domain": ["Retrieval"], "tags": ["rag"]})
    assert not hit({"domain": ["Retrieval"], "tags": ["missing"]})
    assert not hit({"domain": ["Retrieval"], "absent": ["x"]})
    assert not matches(document_facets({}), fold_filter(parse_filter({"domain": ["Retrieval"]})))


@pytest.mark.parametrize(
    "raw",
    [
        [],
        "domain=x",
        7,
        {"domain": "Retrieval"},  # a bare value is not a list of values
        {"domain": 15},
        {"domain": {"nested": 1}},
        {"_raw": ["x"]},
        {" _raw": ["x"]},
        {"＿raw": ["x"]},  # full-width underscore folds to "_"
        {"": ["x"]},
        {"   ": ["x"]},
        {7: ["x"]},
        {"k" * 65: ["x"]},
        {"a\nb\x00": ["x"]},
        {"domain": []},
        {"domain": ["x"] * 21},
        {"domain": [""]},
        {"domain": ["   "]},
        {"domain": ["x" * 121]},
        {"domain": [None]},
        {"domain": [{"nested": 1}]},
        {"domain": [["nested"]]},
        {"domain": [float("nan")]},
        {"domain": [float("inf")]},
        {"domain": [10**5000]},
        {"domain": ["a‮b"]},
        {"domain": ["zero‍width"]},
        {"Domain": ["x"], "domain": ["y"]},  # the same key after folding
        {"ｄｏｍａｉｎ": ["x"], "domain": ["y"]},
        {f"k{index}": ["x"] for index in range(9)},
    ],
)
def test_invalid_filters_are_rejected_not_ignored(raw):
    with pytest.raises(FilterError):
        parse_filter(raw)


def test_parse_filter_keeps_display_text_and_accepts_the_limits():
    assert parse_filter(None) == {} == parse_filter({})
    assert parse_filter({" Domain ": [" Agent  Architecture "], "n": [15, 15.0, "15", True]}) == {
        "Domain": ["Agent Architecture"],
        "n": ["15", "true"],  # values equal after folding are the same value
    }
    widest = {f"k{index}": [f"v{value}" for value in range(20)] for index in range(8)}
    assert parse_filter(widest) == widest
    assert parse_filter({"k" * 64: ["x" * 120]}) == {"k" * 64: ["x" * 120]}


def test_one_document_contributes_a_bounded_number_of_facets():
    found = document_facets({f"k{index}": [f"v{index}", "shared"] for index in range(500)})
    assert sum(len(values) for _, values in found.values()) == facets.MAX_DOCUMENT_FACETS
    assert list(found)[:2] == ["k0", "k1"]  # front matter order decides what is kept


def test_summary_is_bounded_and_counts_documents(monkeypatch):
    monkeypatch.setattr(facets, "MAX_FACET_KEYS", 2)
    monkeypatch.setattr(facets, "MAX_FACET_VALUES", 2)
    rows = [
        document_facets({"domain": "A", "tags": ["x", "y", "z"], "rare": 1}),
        document_facets({"Domain": "a", "tags": ["x", "x"]}),
        document_facets({"domain": "B", "tags": "x"}),
        document_facets({}),
        document_facets({"_raw": "x", "nested": {"a": 1}}),
    ]
    result = summarize(rows)
    assert set(result) == {"facets", "total_keys", "documents", "without_metadata"}
    assert (result["documents"], result["without_metadata"], result["total_keys"]) == (5, 2, 3)
    assert [facet["key"] for facet in result["facets"]] == ["domain", "tags"]
    domain, tags = result["facets"]
    assert domain["documents"] == 3
    assert domain["values"] == [{"value": "A", "count": 2}, {"value": "B", "count": 1}]
    assert tags["values"][0] == {"value": "x", "count": 3}
    assert len(tags["values"]) == 2 and tags["total_values"] == 3


def test_keys_whose_values_never_repeat_are_listed_last():
    # "area" is free text (one value per document); "zone" groups documents.
    rows = [
        document_facets({"area": f"goal {index}", "zone": "A" if index else "B"})
        for index in range(3)
    ]
    assert [facet["key"] for facet in summarize(rows)["facets"]] == ["zone", "area"]


def test_rows_from_the_old_flat_parser_match_only_their_literal_text():
    # The first parser stored every value as the text after the colon.
    old = document_facets(
        {"tags": "[agents, loops]", "domain": "Agent # note", "ratio": "15.0", "draft": "yes"}
    )
    assert {key: list(values.values()) for key, (_, values) in old.items()} == {
        "tags": ["[agents, loops]"],
        "domain": ["Agent # note"],
        "ratio": ["15.0"],
        "draft": ["yes"],
    }
    for wanted in ({"tags": ["agents"]}, {"ratio": [15]}, {"draft": [True]}, {"domain": ["Agent"]}):
        assert not matches(old, fold_filter(parse_filter(wanted)))
    assert matches(old, fold_filter(parse_filter({"tags": ["[agents, loops]"]})))
    assert matches(old, fold_filter(parse_filter({"ratio": ["15.0"]})))


def test_keys_fold_together_and_folded_underscore_keys_stay_hidden():
    found = document_facets({"Domain": "A", "domain": "B", "＿raw": "x", "ｔａｇ": "t"})
    assert set(found) == {"domain", "tag"}
    assert found["domain"] == ("Domain", {"a": "A", "b": "B"})
    assert matches(found, fold_filter(parse_filter({"DOMAIN": ["b"]})))


# --- store and retriever: an empty scope is nothing, never everything -------------


def test_empty_scope_is_empty_at_every_layer(client, library, app, settings):
    store = app.state.store
    chunk = store.chunks([library["agent"]])[0]
    assert len(store.list_documents()) == len(store.list_documents(None)) == 3
    assert store.list_documents([]) == []
    assert store.chunks([]) == []
    assert len(store.chunks()) == len(store.chunks(None)) == 3
    assert store.chunk_context(chunk["id"], []) == []
    assert store.chunk_context(chunk["id"], [library["rag"]]) == []
    assert len(store.chunk_context(chunk["id"])) == 1
    assert len(store.chunk_context(chunk["id"], [library["agent"]])) == 1
    retriever = Retriever(store, settings)
    assert asyncio.run(retriever.search("keywordalpha", top_k=8, document_ids=[])) == []
    assert len(asyncio.run(retriever.search("keywordalpha", top_k=8))) == 3
    assert len(asyncio.run(retriever.search("keywordalpha", top_k=8, document_ids=None))) == 3


def test_list_documents_batches_large_scopes_in_library_order(client, library, app, monkeypatch):
    store = app.state.store
    monkeypatch.setattr("app.store._ID_BATCH", 2)
    everything = [doc["id"] for doc in store.list_documents()]
    listed = store.list_documents(list(reversed(everything)) + everything[:1] + ["f" * 32])
    assert [doc["id"] for doc in listed] == everything
    assert [doc["chunks"] for doc in listed] == [1, 1, 1]


class CountingEmbeddings(Embeddings):
    def __init__(self):
        self.queries = 0
        self.documents: list[str] = []

    def embed_documents(self, texts):
        self.documents.extend(texts)
        return [[1.0, 0.2] for _ in texts]

    def embed_query(self, text):
        self.queries += 1
        return [1.0, 0.1]


@pytest.mark.parametrize("mode", ["vector", "hybrid"])
def test_dense_search_embeds_only_the_scope_and_nothing_for_an_empty_one(settings, mode):
    store = KnowledgeStore(settings.data_dir)
    ids = [
        store.add_document(parse_document(name, content.encode(), settings))[0]["id"]
        for name, content in DOCUMENTS
    ]
    embeddings = CountingEmbeddings()
    vector_settings = settings.model_copy(update={"embedding_provider": "ollama"})
    retriever = Retriever(store, vector_settings, embeddings)

    async def run():
        assert await retriever.search("keywordalpha", mode=mode, document_ids=[]) == []
        assert embeddings.queries == 0 and embeddings.documents == []
        scoped = await retriever.search("keywordalpha", mode=mode, top_k=8, document_ids=ids[1:2])
        assert {chunk["document_id"] for chunk in scoped} == {ids[1]}
        assert len(embeddings.documents) == 1 and "Retrieval augmented" in embeddings.documents[0]
        # Once every chunk has a vector the cached matrix is used; the scope still holds.
        await retriever.search("keywordalpha", mode=mode, top_k=8)
        again = await retriever.search("keywordalpha", mode=mode, top_k=8, document_ids=ids[:1])
        assert {chunk["document_id"] for chunk in again} == {ids[0]}
        assert await retriever.search("keywordalpha", mode=mode, document_ids=[]) == []

    asyncio.run(run())


def test_store_filter_follows_writes_from_any_store_instance(client, library, app, settings):
    store = app.state.store
    assert store.filter_documents({"domain": ["Retrieval"]}) == [library["rag"]]
    with pytest.raises(ValueError):
        store.filter_documents({})
    # A second instance on the same file stands in for the re-index CLI process.
    other = KnowledgeStore(settings.data_dir)
    chunks = [{"index": 0, "text": "keywordalpha", "page": None, "section": ""}]
    other.replace_index(library["plain"], {"domain": "Retrieval"}, "keywordalpha", chunks)
    assert store.filter_documents({"domain": ["Retrieval"]}) == [library["rag"], library["plain"]]
    assert client.get("/api/facets").json()["without_metadata"] == 0
    other.delete_document(library["rag"])
    assert store.filter_documents({"domain": ["Retrieval"]}) == [library["plain"]]
    listed = client.get("/api/facets").json()
    assert listed["documents"] == 2
    assert {"value": "Retrieval", "count": 1} in listed["facets"][0]["values"]


def test_legacy_database_is_readable_unchanged_and_fails_closed(tmp_path):
    data_dir = tmp_path / "legacy"
    data_dir.mkdir()
    conn = sqlite3.connect(data_dir / "knowledge.sqlite3")
    conn.executescript(
        """
        CREATE TABLE documents (id TEXT PRIMARY KEY, digest TEXT NOT NULL UNIQUE,
            name TEXT NOT NULL, title TEXT NOT NULL, type TEXT NOT NULL, size INTEGER NOT NULL,
            created_at TEXT NOT NULL, is_sample INTEGER NOT NULL DEFAULT 0);
        CREATE TABLE chunks (id TEXT PRIMARY KEY,
            document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            position INTEGER NOT NULL, text TEXT NOT NULL, page INTEGER,
            UNIQUE(document_id, position));
        CREATE TABLE embeddings (chunk_id TEXT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
            fingerprint TEXT NOT NULL, vector TEXT NOT NULL, PRIMARY KEY(chunk_id, fingerprint));
        """
    )
    for number in range(4):
        doc, chunk = f"{number:032x}", f"{number + 16:032x}"
        conn.execute(
            "INSERT INTO documents VALUES (?,?,?,?,?,?,?,0)",
            (
                doc,
                f"digest{number}",
                f"old{number}.pdf",
                "Old",
                "pdf",
                10,
                f"2026-01-0{number + 1}",
            ),
        )
        conn.execute(
            "INSERT INTO chunks VALUES (?,?,0,?,?)", (chunk, doc, "legacy keywordalpha", 7)
        )
        conn.execute("INSERT INTO embeddings VALUES (?, 'ollama:x:bge-m3', '[0.1, 0.2]')", (chunk,))
    conn.commit()
    conn.close()

    def snapshot():
        with sqlite3.connect(data_dir / "knowledge.sqlite3") as check:
            return (
                check.execute(
                    "SELECT id, name, metadata, content FROM documents ORDER BY id"
                ).fetchall(),
                check.execute(
                    "SELECT id, document_id, text, page FROM chunks ORDER BY id"
                ).fetchall(),
                check.execute("SELECT * FROM embeddings ORDER BY chunk_id").fetchall(),
            )

    store = KnowledgeStore(data_dir)
    assert [found for _, found in store.document_facets()] == [{}, {}, {}, {}]
    assert store.filter_documents({"domain": ["Retrieval"]}) == []
    # Rows written by older versions: flat strings, an internal key, unreadable values.
    with store.connect() as conn:
        conn.execute(
            "UPDATE documents SET metadata=? WHERE id=?",
            (json.dumps({"domain": "Retrieval", "exam_weight": "15%", "_raw": "x"}), f"{0:032x}"),
        )
        conn.execute("UPDATE documents SET metadata='{not json' WHERE id=?", (f"{1:032x}",))
        conn.execute("UPDATE documents SET metadata='[1, 2]' WHERE id=?", (f"{2:032x}",))
        conn.execute("UPDATE documents SET metadata='' WHERE id=?", (f"{3:032x}",))
    before = snapshot()
    for _ in range(2):  # safe to run twice: reads never write
        again = KnowledgeStore(data_dir)
        assert again.filter_documents({"exam_weight": ["15%"]}) == [f"{0:032x}"]
        summary = summarize(found for _, found in again.document_facets())
        assert [facet["key"] for facet in summary["facets"]] == ["domain", "exam_weight"]
        assert (summary["documents"], summary["without_metadata"]) == (4, 3)
    assert snapshot() == before
    assert len(before[2]) == 4 and before[1][0][3] == 7  # vectors and page numbers intact


def test_reindex_fills_metadata_and_the_filter_follows(tmp_path, capsys):
    from tests.test_reindex import make_settings

    small = make_settings(tmp_path, chunk_size=200, chunk_overlap=20, auth_required=False)
    store = KnowledgeStore(small.data_dir)
    first = legacy_md(store, small)
    second = legacy_md(
        store, small, name="second.md", text="---\ndomain: Other\n---\n# 第二篇\n\n正文。"
    )
    wanted = {"domain": ["legacy"]}
    assert store.filter_documents(wanted) == []
    with TestClient(create_app(small)) as client:
        assert client.get("/api/facets").json() == {
            "facets": [],
            "total_keys": 0,
            "documents": 2,
            "without_metadata": 2,
        }
        assert chat(client, message="old chunk", metadata_filter=wanted).json()["sources"] == []

        assert reindex_all(store, small, dry_run=True)["reindexed"] == 2
        assert store.filter_documents(wanted) == []  # a preview writes nothing
        assert reindex_cli([], small) == 0  # the command-line tool, on the same file
        capsys.readouterr()

        assert store.raw_document(first["id"])["metadata"] == LEGACY_META
        assert store.filter_documents(wanted) == [first["id"]]
        assert store.filter_documents({"domain": ["other"]}) == [second["id"]]
        assert client.get("/api/facets").json()["without_metadata"] == 0
        filtered = chat(client, message="old chunk", metadata_filter=wanted)
        assert source_documents(filtered) == {first["id"]}
        # Every per-document read the rebuild relies on still sees exactly its document.
        assert {c["document_id"] for c in store.chunks([first["id"]])} == {first["id"]}
        assert reindex_all(store, small)["reindexed"] == 0


# --- API ----------------------------------------------------------------------------


def test_facets_endpoint_lists_filterable_metadata_only(client, library):
    result = client.get("/api/facets").json()
    assert set(result) == {"facets", "total_keys", "documents", "without_metadata"}
    by_key = {facet["key"]: facet for facet in result["facets"]}
    assert set(by_key) == {
        "domain",
        "exam_weight",
        "tags",
        "weight_num",
        "draft",
        "subtopic",
        "objective",
        "published",
    }
    assert by_key["tags"]["values"][0] == {"value": "agents", "count": 2}
    assert by_key["weight_num"]["values"] == [{"value": "15", "count": 2}]
    assert by_key["draft"]["values"] == [{"value": "false", "count": 2}]
    assert by_key["published"]["values"] == [{"value": "2026-01-02", "count": 1}]
    assert "_raw" not in json.dumps(result) and "nested" not in by_key and "empty" not in by_key
    assert result["total_keys"] == 8
    assert (result["documents"], result["without_metadata"]) == (3, 1)
    # Keys with a value shared by several documents come first.
    assert {facet["key"] for facet in result["facets"][:3]} == {"tags", "weight_num", "draft"}


def test_facets_endpoint_counts_documents_a_filter_cannot_reach(client, app):
    empty = {"facets": [], "total_keys": 0, "documents": 0, "without_metadata": 0}
    assert client.get("/api/facets").json() == empty
    plain = upload(client, "plain.md", PLAIN)
    assert client.get("/api/facets").json() == {**empty, "documents": 1, "without_metadata": 1}
    rag = upload(client, "rag.md", RAG)
    agent = upload(client, "agent.md", AGENT)
    with app.state.store.connect() as conn:  # an older import: the row has no metadata
        conn.execute("UPDATE documents SET metadata='{}' WHERE id=?", (rag,))
    result = client.get("/api/facets").json()
    assert (result["documents"], result["without_metadata"]) == (3, 2)
    assert chat(client, metadata_filter={"domain": ["Retrieval"]}).json()["scope_documents"] == 0
    assert source_documents(chat(client)) == {plain, rag, agent}


def listed(client, raw):
    response = client.get("/api/documents", params={"metadata_filter": json.dumps(raw)})
    assert response.status_code == 200, response.text
    return [doc["id"] for doc in response.json()["documents"]]


def test_document_listing_accepts_an_optional_filter(client, library):
    assert len(client.get("/api/documents").json()["documents"]) == 3
    assert listed(client, {}) == [library["agent"], library["rag"], library["plain"]]
    assert listed(client, None) == [library["agent"], library["rag"], library["plain"]]
    assert listed(client, {"domain": ["Retrieval"]}) == [library["rag"]]
    assert listed(client, {"tags": ["agents"]}) == [library["agent"], library["rag"]]
    assert listed(client, {"tags": ["agents"], "exam_weight": ["20%"]}) == [library["rag"]]
    assert listed(client, {"domain": ["nothing"]}) == []
    assert listed(client, {"draft": [False]}) == [library["agent"], library["rag"]]
    # The unfiltered shape is unchanged, including metadata returned as before.
    first = client.get("/api/documents").json()["documents"][0]
    assert first["metadata"]["nested"] == {"owner": {"team": "core"}}
    assert first["metadata"]["_raw"] == "internal"


@pytest.mark.parametrize(
    "value",
    [
        "not json",
        "",
        "[1]",
        '"domain"',
        '{"_raw": ["x"]}',
        '{"domain": []}',
        '{"domain": "Retrieval"}',
        '{"domain": ["a"], "domain": ["b"]}',  # a repeated JSON key is not silently merged
        '{"domain": ["a"], "Domain": ["b"]}',
        '{"domain": [NaN]}',
        '{"domain": [' + "9" * 5000 + "]}",
        "[" * 3000,
        '{"a": ["' + "x" * 6000 + '"]}',
    ],
)
def test_document_listing_rejects_invalid_filters(client, library, value):
    response = client.get("/api/documents", params={"metadata_filter": value})
    assert response.status_code == 422
    assert response.json() == INVALID


def test_document_listing_rejects_a_repeated_parameter(client, library):
    one = quote(json.dumps({"domain": ["Retrieval"]}))
    response = client.get(f"/api/documents?metadata_filter={one}&metadata_filter=%7B%7D")
    assert response.status_code == 422 and response.json() == INVALID


def test_listing_filter_limit_is_measured_on_the_encoded_query(client, library):
    def query(values):
        raw = {"领域": ["检" * 119 + str(index) for index in range(values)]}
        return raw, "metadata_filter=" + quote(json.dumps(raw, ensure_ascii=False))

    _, short = query(5)
    assert len(short) <= facets.MAX_FILTER_QUERY_BYTES == 6000
    assert client.get(f"/api/documents?{short}").json() == {"documents": []}
    # One more value is still a valid chat filter (under 800 characters of JSON), but its
    # percent-encoded form no longer fits in a URL.
    raw, long = query(6)
    assert len(json.dumps(raw, ensure_ascii=False)) < 800 and len(long) > 6000
    response = client.get(f"/api/documents?{long}")
    assert response.status_code == 422 and response.json() == INVALID
    assert chat(client, metadata_filter=raw).json()["scope_documents"] == 0


def test_chat_filter_is_enforced_on_the_server(client, library):
    everything = chat(client)
    assert source_documents(everything) == set(library.values())
    assert everything.json()["scope_documents"] is None

    filtered = chat(client, metadata_filter={"domain": ["retrieval"]})
    assert filtered.status_code == 200
    assert source_documents(filtered) == {library["rag"]}
    assert filtered.json()["scope_documents"] == 1

    either = chat(client, metadata_filter={"exam_weight": ["15%", "20%"]})
    assert source_documents(either) == {library["agent"], library["rag"]}
    assert either.json()["scope_documents"] == 2

    selected = chat(client, document_ids=[library["agent"], library["plain"]])
    assert source_documents(selected) == {library["agent"], library["plain"]}
    assert selected.json()["scope_documents"] == 2


def test_filter_only_narrows_the_selected_documents(client, library):
    both = chat(
        client,
        document_ids=[library["agent"], library["plain"]],
        metadata_filter={"tags": ["agents"]},
    )
    assert source_documents(both) == {library["agent"]}
    assert both.json()["scope_documents"] == 1
    # No selection plus a filter is the filter alone.
    alone = chat(client, document_ids=[], metadata_filter={"tags": ["agents"]})
    assert source_documents(alone) == {library["agent"], library["rag"]}


@pytest.mark.parametrize(
    "body",
    [
        {"metadata_filter": {"domain": ["no such value"]}},
        {"metadata_filter": {"no_such_key": ["x"]}},
        {"metadata_filter": {"domain": ["Retrieval"], "exam_weight": ["15%"]}},
        {"metadata_filter": {"exam_weight": ["15"]}},
        {"metadata_filter": {"nested": ["core"]}},
        {"metadata_filter": {"domain": ["Retrieval"]}, "document_ids": "plain"},
    ],
)
@pytest.mark.parametrize("mode", ["search", "retrieve"])
def test_empty_intersection_returns_no_evidence(client, library, monkeypatch, body, mode):
    if body.get("document_ids") == "plain":
        body = {**body, "document_ids": [library["plain"]]}
    forbid(monkeypatch, "app.retrieval.Retriever.search")
    response = chat(client, mode=mode, **body)
    assert response.status_code == 200
    result = response.json()
    assert result["sources"] == [] and result["steps"] == []
    assert result["scope_documents"] == 0
    assert result["answer"] == EMPTY_SCOPE_ANSWER
    assert result["warnings"] == [EMPTY_SCOPE_WARNING] and "不会自动扩大" in EMPTY_SCOPE_WARNING
    assert result["model"] is None and result["browser_prompt"] is None
    assert result["mode"] == mode


def test_deleted_selection_still_fails_with_a_filter(client, library):
    response = chat(client, document_ids=["a" * 32], metadata_filter={"domain": ["Retrieval"]})
    assert response.status_code == 400
    mixed = chat(
        client, document_ids=[library["rag"], "a" * 32], metadata_filter={"domain": ["Retrieval"]}
    )
    assert mixed.status_code == 400


@pytest.mark.parametrize(
    "value",
    [
        [],
        "x",
        7,
        {"_raw": ["x"]},
        {"domain": []},
        {"domain": [None]},
        {"domain": {"a": 1}},
        {"domain": "Retrieval"},
        {"<script>alert(1)</script>": []},
        {"Domain": ["x"], "domain": ["x"]},
        {"domain": ["x" * 121]},
        {"domain": ["x"] * 21},
        {f"k{index}": ["x"] for index in range(9)},
    ],
)
@pytest.mark.parametrize("mode", ["search", "rag", "agent", "retrieve"])
def test_chat_rejects_invalid_filters_without_echoing_them(client, library, value, mode):
    response = chat(client, mode=mode, metadata_filter=value)
    assert response.status_code == 422
    assert response.json() == INVALID


def test_a_number_too_large_to_parse_is_a_client_error(client, library):
    body = '{"message": "keywordalpha", "metadata_filter": {"domain": [' + "9" * 5000 + "]}}"
    response = client.post("/api/chat", content=body, headers={"content-type": "application/json"})
    assert response.status_code in {400, 422}
    assert "9999" not in response.text


def test_null_or_empty_filter_means_no_filter(client, library):
    plain = chat(client).json()
    assert set(plain) == {
        "answer",
        "mode",
        "model",
        "sources",
        "steps",
        "warnings",
        "duration_ms",
        "usage",
        "browser_prompt",
        "scope_documents",
    }
    for value in (None, {}):
        response = chat(client, metadata_filter=value)
        assert source_documents(response) == set(library.values())
        assert response.json()["scope_documents"] is None


# --- every mode goes through the one resolved scope ---------------------------------


@pytest.fixture
def answering(settings, monkeypatch):
    """A client whose server model is the scripted one, plus the uploaded ids."""
    config = configured(settings, deepseek_api_key="server-test-only")
    built = []

    def scripted(server_settings):
        built.append(ScriptedToolModel(scenario="context"))
        return built[-1]

    monkeypatch.setattr("app.engine.build_model", scripted)
    with TestClient(create_app(config)) as client:
        ids = {name.removesuffix(".md"): upload(client, name, text) for name, text in DOCUMENTS}
        yield client, ids, built


@pytest.mark.parametrize("mode", ["search", "rag", "agent", "retrieve"])
def test_every_mode_only_sees_the_filtered_documents(answering, mode):
    client, ids, built = answering
    unfiltered = chat(client, mode=mode)
    assert source_documents(unfiltered) == set(ids.values())

    response = chat(client, mode=mode, metadata_filter={"domain": ["Retrieval"]})
    assert response.status_code == 200, response.text
    result = response.json()
    assert source_documents(response) == {ids["rag"]}
    assert result["scope_documents"] == 1
    assert len(built) == (2 if mode in {"rag", "agent"} else 0)
    if mode == "agent":
        assert [step["name"] for step in result["steps"]] == ["search_knowledge", "read_chunk"]
    if mode == "retrieve":
        prompt = result["browser_prompt"]["messages"][1]["content"]
        assert "Retrieval augmented" in prompt and "agent loop" not in prompt

    narrowed = chat(
        client,
        mode=mode,
        document_ids=[ids["agent"], ids["plain"]],
        metadata_filter={"tags": ["agents"]},
    )
    assert source_documents(narrowed) == {ids["agent"]}
    assert narrowed.json()["scope_documents"] == 1


@pytest.mark.parametrize("mode", ["search", "rag", "agent", "retrieve"])
@pytest.mark.parametrize("history", [False, True])
def test_an_empty_scope_reaches_neither_retrieval_nor_a_model(
    answering, monkeypatch, mode, history
):
    client, ids, built = answering
    forbid(
        monkeypatch,
        "app.retrieval.Retriever.search",
        "app.engine.build_model",
        "app.engine.make_tools",
        "app.engine.create_agent",
        "app.engine.invoke_model",
    )
    turns = [
        {"role": "user", "content": "之前的问题"},
        {"role": "assistant", "content": "之前的回答"},
    ]
    response = chat(
        client,
        mode=mode,
        document_ids=[ids["plain"]],
        metadata_filter={"domain": ["Retrieval"]},
        history=turns if history else [],
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["answer"] == EMPTY_SCOPE_ANSWER and result["warnings"] == [EMPTY_SCOPE_WARNING]
    assert result["sources"] == [] and result["steps"] == [] and result["usage"] == {}
    assert result["model"] is None and result["scope_documents"] == 0 and built == []


# --- engine: one resolved scope for retrieval and every tool ------------------------


@pytest.fixture
def system(settings):
    store = KnowledgeStore(settings.data_dir)
    ids = {}
    for name, content in DOCUMENTS:
        ids[name] = store.add_document(parse_document(name, content.encode(), settings))[0]["id"]
    config = configured(settings, deepseek_api_key="not-a-real-key")
    retriever = Retriever(store, config)
    return store, retriever, config, ChatEngine(store, retriever, config), ids


def test_resolve_scope(system):
    store, _, _, _, ids = system
    assert resolve_scope(store, ChatRequest(message="x")) is None
    assert resolve_scope(store, ChatRequest(message="x", document_ids=[ids["rag.md"]])) == [
        ids["rag.md"]
    ]
    request = ChatRequest(message="x", metadata_filter={"tags": ["agents"]})
    assert resolve_scope(store, request) == [ids["agent.md"], ids["rag.md"]]
    request = ChatRequest(
        message="x", document_ids=[ids["plain.md"]], metadata_filter={"tags": ["agents"]}
    )
    assert resolve_scope(store, request) == []
    assert resolve_scope(store, ChatRequest(message="x", metadata_filter={"no": ["x"]})) == []
    with pytest.raises(ValueError):
        resolve_scope(store, ChatRequest(message="x", document_ids=["a" * 32]))
    with pytest.raises(ValueError):
        gone = ChatRequest(message="x", document_ids=["a" * 32], metadata_filter={"no": ["x"]})
        resolve_scope(store, gone)


def test_the_request_scope_is_read_in_one_place_only():
    """The engine must not consult the request's selection or filter outside resolve_scope."""
    source = inspect.getsource(engine_module)
    resolver = inspect.getsource(resolve_scope)
    for field in ("request.document_ids", "request.metadata_filter"):
        assert field in resolver
        assert source.count(field) == resolver.count(field), field
    assert "document_ids=scope" in source and "scope" in inspect.signature(make_tools).parameters
    # A scope has no default: tools cannot be built without saying what they may read.
    parameter = inspect.signature(make_tools).parameters["scope"]
    assert parameter.default is inspect.Parameter.empty


def test_agent_tools_share_the_filtered_scope(system):
    store, retriever, settings, _, ids = system
    request = ChatRequest(
        message="keywordalpha", mode="agent", top_k=8, metadata_filter={"domain": ["Retrieval"]}
    )
    evidence = RunEvidence()
    scope = resolve_scope(store, request)
    tools = {
        tool.name: tool for tool in make_tools(store, retriever, settings, request, evidence, scope)
    }

    async def run():
        listing = json.loads(await tools["list_documents"].ainvoke({}))
        assert [doc["id"] for doc in listing["documents"]] == [ids["rag.md"]]
        assert listing["total"] == 1
        await tools["search_knowledge"].ainvoke({"query": "keywordalpha"})
        assert {source.document_id for source in evidence.sources.values()} == {ids["rag.md"]}
        outside = store.chunks([ids["agent.md"]])[0]
        assert "只能读取" in await tools["read_chunk"].ainvoke({"chunk_id": outside["id"]})
        inside = next(iter(evidence.sources))
        context = json.loads(await tools["read_chunk"].ainvoke({"chunk_id": inside}))
        assert {item["document_id"] for item in context["untrusted_evidence"]} == {ids["rag.md"]}
        # Even a chunk that somehow became a source cannot be read outside the scope.
        evidence.register([{**outside, "score": 1.0}])
        assert await tools["read_chunk"].ainvoke({"chunk_id": outside["id"]}) == json.dumps(
            {"untrusted_evidence": []}
        )

    asyncio.run(run())


def test_agent_tools_with_an_empty_scope_return_nothing(system):
    store, retriever, settings, _, _ = system
    request = ChatRequest(message="keywordalpha", mode="agent", top_k=8)
    evidence = RunEvidence()
    tools = {
        tool.name: tool for tool in make_tools(store, retriever, settings, request, evidence, [])
    }

    async def run():
        listing = json.loads(await tools["list_documents"].ainvoke({}))
        assert listing["total"] == 0 and listing["documents"] == []
        assert "没有找到" in await tools["search_knowledge"].ainvoke({"query": "keywordalpha"})
        assert evidence.sources == {}

    asyncio.run(run())


def test_rag_evidence_is_limited_to_the_filter(system, monkeypatch):
    _, _, _, engine, ids = system
    models = []

    def scripted(settings):
        models.append(ScriptedToolModel(scenario="rag"))
        return models[-1]

    monkeypatch.setattr("app.engine.build_model", scripted)
    request = ChatRequest(
        message="keywordalpha", mode="rag", top_k=8, metadata_filter={"exam_weight": ["15%"]}
    )
    result = asyncio.run(engine.answer(request))
    assert {source.document_id for source in result.sources} == {ids["agent.md"]}
    assert result.scope_documents == 1
    sent = json.dumps([str(message.content) for message in models[0]._observed[0]])
    assert "agent loop" in sent and "Retrieval augmented" not in sent and "No metadata" not in sent


def test_a_document_deleted_after_the_scope_was_resolved_is_simply_absent(system, monkeypatch):
    store, _, _, engine, ids = system
    real = engine_module.resolve_scope

    def resolve_then_delete(store, request):
        scope = real(store, request)
        store.delete_document(ids["rag.md"])
        return scope

    monkeypatch.setattr("app.engine.resolve_scope", resolve_then_delete)
    request = ChatRequest(message="keywordalpha", metadata_filter={"domain": ["Retrieval"]})
    result = asyncio.run(engine.answer(request))
    assert result.sources == [] and result.scope_documents == 1
    assert "没有找到匹配片段" in result.answer


# --- accounts: same access rules as the document list -------------------------------


def test_facets_and_filters_follow_the_existing_auth_rules(settings):
    team_settings = settings.model_copy(update={"auth_required": True})
    auth = AuthStore(KnowledgeStore(team_settings.data_dir))
    auth.create_user("alice", "correct horse 1", "admin")
    auth.create_user("bob", "correct horse 1", "member")
    with TestClient(create_app(team_settings)) as team:
        assert team.get("/api/facets").status_code == 401
        listing = team.get("/api/documents", params={"metadata_filter": "{}"})
        assert listing.status_code == 401
        # Not even the validity of a filter is revealed before sign-in.
        assert team.get("/api/documents", params={"metadata_filter": "x"}).status_code == 401
        team.post("/api/auth/login", json={"username": "alice", "password": "correct horse 1"})
        rag = upload(team, "rag.md", RAG)
        team.post("/api/auth/logout")
        assert team.get("/api/facets").status_code == 401
        team.post("/api/auth/login", json={"username": "bob", "password": "correct horse 1"})
        assert [facet["key"] for facet in team.get("/api/facets").json()["facets"]][0] == "domain"
        assert listed(team, {"domain": ["Retrieval"]}) == [rag]
        response = chat(team, metadata_filter={"domain": ["Retrieval"]})
        assert response.status_code == 200 and response.json()["scope_documents"] == 1


def test_an_open_read_only_instance_serves_facets_to_its_visitor(settings):
    store = KnowledgeStore(settings.data_dir)
    store.add_document(parse_document("rag.md", RAG.encode(), settings))
    demo = settings.model_copy(update={"auth_required": False, "open_access_role": "member"})
    with TestClient(create_app(demo)) as client:
        assert client.get("/api/facets").json()["documents"] == 1
        assert (
            chat(client, metadata_filter={"domain": ["Retrieval"]}).json()["scope_documents"] == 1
        )
        # Narrowing only: the same visitor still reads everything without the filter.
        assert len(client.get("/api/documents").json()["documents"]) == 1
