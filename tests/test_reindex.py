"""Re-indexing must not lose text, pages, metadata, chunk ids or cached vectors."""

import asyncio
import hashlib
import io
import json
import os
import shutil
import sqlite3
import stat
import uuid
from contextlib import closing
from datetime import datetime

import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

import app.reindex as reindex_module
import app.store as store_module
from app.auth import AuthStore
from app.config import PROJECT_ROOT, Settings
from app.ingest import (
    DocumentError,
    ParsedDocument,
    chunk_markdown,
    chunk_plain,
    chunk_segments,
    join_segments,
    locate_pages,
    parse_document,
    parse_front_matter,
    reconstruct_content,
    split_markdown_sections,
    split_segments,
    strip_heading_paths,
)
from app.main import create_app
from app.reindex import (
    apply_plan,
    find_originals,
    plan_reindex,
    reindex_all,
    reindex_document,
)
from app.retrieval import Retriever
from app.store import KnowledgeStore
from scripts.reindex import run

FINGERPRINT = "test-fingerprint"
FRONT = '---\nexam_weight: "20%"\ndomain: "Legacy"\n---\n'
LEGACY_BODY = "\n# Legacy Doc\n\n" + "old chunk text. " * 30
LEGACY_MD = FRONT + LEGACY_BODY
LEGACY_META = {"exam_weight": "20%", "domain": "Legacy"}
HANDBOOK = (
    "# 员工手册\n\n## 差旅报销\n\n"
    + "".join(
        f"第{i}条：住宿标准按城市分级执行，超出部分需要部门负责人书面批准。\n" for i in range(1, 30)
    )
    + "\n## 考勤\n\n迟到三次按旷工半天处理。\n"
)
PDF_PAGES = [
    [f"Page one line {i} keeps citations grounded" for i in range(12)],
    [f"Page two row {i} lists travel expense rules" for i in range(12)],
    [f"Page three item {i} covers attendance policy" for i in range(12)],
]
SMALL_PDF = [["Page one alpha"], ["Page two beta"], ["Page three gamma"]]


def make_settings(tmp_path, **overrides):
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "kb",
        sample_dir=PROJECT_ROOT / "sample_docs",
        seed_samples=False,
        deepseek_api_key="",
        embedding_provider="none",
        default_retrieval="bm25",
        **overrides,
    )


def make_pdf(pages: list[list[str]]) -> bytes:
    """A text PDF with one extracted line per entry of each page."""
    writer = PdfWriter()
    for lines in pages:
        page = writer.add_blank_page(width=300, height=300)
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
        stream = DecodedStreamObject()
        body = "BT /F1 12 Tf 20 280 Td 14 TL " + " ".join(f"({line}) Tj T*" for line in lines)
        stream.set_data((body + " ET").encode())
        page[NameObject("/Contents")] = writer._add_object(stream)
    data = io.BytesIO()
    writer.write(data)
    return data.getvalue()


def page_texts(data: bytes) -> list[str]:
    """What the PDF library extracts per page, independently of the code under test."""
    return [
        (page.extract_text() or "").replace("\r\n", "\n").replace("\r", "\n")
        for page in PdfReader(io.BytesIO(data)).pages
    ]


def add(store, settings, name, data):
    payload = data if isinstance(data, bytes) else data.encode()
    return store.add_document(parse_document(name, payload, settings))[0]


def cache_all(store):
    store.cache_vectors(FINGERPRINT, {chunk["id"]: [1.0, 0.0] for chunk in store.chunks()})


def state(store):
    """Everything a rebuild could damage, as plain comparable rows."""
    queries = {
        "documents": "SELECT * FROM documents ORDER BY id",
        "chunks": "SELECT id, document_id, position, text, page, section FROM chunks"
        " ORDER BY document_id, position",
        "embeddings": "SELECT chunk_id, fingerprint, vector FROM embeddings"
        " ORDER BY chunk_id, fingerprint",
        "sources": "SELECT * FROM document_sources ORDER BY document_id",
        "version": "SELECT value FROM meta WHERE key='index_version'",
    }
    with store.connect() as conn:
        return {name: [tuple(row) for row in conn.execute(sql)] for name, sql in queries.items()}


def source_row(store, document_id):
    with store.connect() as conn:
        row = conn.execute(
            "SELECT origin, pages FROM document_sources WHERE document_id=?", (document_id,)
        ).fetchone()
    return None if row is None else (row["origin"], [tuple(span) for span in json.loads(row[1])])


def vector_ids(store):
    return set(store.cached_vectors(FINGERPRINT))


def legacy_rows(store, document_id, chunks, pages=None, content="", metadata=None):
    """Rewrite a document the way a version without source records stored it.

    `chunks` are texts, or (section, text) pairs for rows written after sections existed.
    """
    pairs = [("", item) if isinstance(item, str) else item for item in chunks]
    pages = pages or [None] * len(pairs)
    with store.connect() as conn:
        conn.execute("DELETE FROM document_sources WHERE document_id=?", (document_id,))
        conn.execute("DELETE FROM chunks WHERE document_id=?", (document_id,))
        conn.executemany(
            "INSERT INTO chunks(id, document_id, position, text, page, terms, section)"
            " VALUES (?,?,?,?,?,NULL,?)",
            [
                (uuid.uuid4().hex, document_id, index, text, page, section)
                for index, ((section, text), page) in enumerate(zip(pairs, pages, strict=True))
            ],
        )
        conn.execute(
            "UPDATE documents SET metadata=?, content=? WHERE id=?",
            (json.dumps(metadata or {}, ensure_ascii=False), content, document_id),
        )


def forget_source(store, document_id=None):
    """Make a document look as if it was uploaded before source records existed."""
    with store.connect() as conn:
        if document_id is None:
            conn.execute("DELETE FROM document_sources")
        else:
            conn.execute("DELETE FROM document_sources WHERE document_id=?", (document_id,))


def v030_chunks(text, settings):
    """Chunks as version 0.3.0 cut them: separators lead a piece, heading path inline."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", "。", "！", "？", "；", " ", ""],
        keep_separator=True,
        strip_whitespace=True,
    )
    chunks = []
    for path, raw in split_markdown_sections(text):
        if len(raw) <= settings.chunk_size:
            chunks.append(raw.strip())
            continue
        for index, part in enumerate(part for part in splitter.split_text(raw) if part.strip()):
            chunks.append(part.strip() if index == 0 else f"{path}\n\n{part}".strip())
    return [chunk for chunk in chunks if chunk]


def legacy_md(store, settings, name="legacy.md", text=LEGACY_MD):
    """A row from before stored text and metadata: one coarse chunk holding everything."""
    doc = add(store, settings, name, text)
    legacy_rows(store, doc["id"], [text])
    return doc


def leftover(store, settings, front, metadata, body=LEGACY_BODY, name="left.md"):
    """What the earlier rebuild left: front matter still in content, chunks cut without it."""
    doc = add(store, settings, name, body)
    legacy_rows(
        store, doc["id"], chunk_markdown(body, settings), content=front + body, metadata=metadata
    )
    return doc


def by_name(result):
    return {doc["name"]: doc for doc in result["documents"]}


@pytest.fixture
def small(tmp_path):
    return make_settings(tmp_path, chunk_size=200, chunk_overlap=20)


@pytest.fixture
def store(small):
    return KnowledgeStore(small.data_dir)


# ---- a run with nothing to do writes nothing -------------------------------


def test_default_run_leaves_an_ordinary_document_alone(tmp_path):
    settings = make_settings(tmp_path)
    store = KnowledgeStore(settings.data_dir)
    add(store, settings, "plain.md", "# 制度\n\n报销需要在三十天内提交。\n\n## 考勤\n\n迟到扣款。")
    cache_all(store)
    before = state(store)

    result = reindex_all(store, settings)

    assert result["reindexed"] == 0 and result["skipped"] == 1
    assert state(store) == before
    assert not (settings.data_dir / "backups").exists()


def test_uploads_are_reproduced_exactly_so_repeated_runs_write_nothing(small, store):
    add(store, small, "front.md", FRONT + "\n# 手册\n\n" + "报销需要在三十天内提交。" * 30)
    add(store, small, "plain.txt", "第一段文字。\n\n" + "第二段比较长。" * 60)
    add(store, small, "three.pdf", make_pdf(PDF_PAGES))
    cache_all(store)
    before = state(store)

    for force in (False, True, False):
        result = reindex_all(store, small, force=force)
        assert [doc["status"] for doc in result["documents"]] == ["unchanged"] * 3
        assert result["backup"] is None
        assert state(store) == before
    assert not (small.data_dir / "backups").exists()


def test_stored_text_and_spans_reproduce_the_upload_chunks(small):
    data = make_pdf(PDF_PAGES)
    texts = page_texts(data)
    for name, payload in (
        ("front.md", (FRONT + HANDBOOK).encode()),
        ("plain.txt", ("第一段。\n\n" + "第二段比较长。" * 60).encode()),
        ("three.pdf", data),
    ):
        parsed = parse_document(name, payload, small)
        segments = split_segments(parsed.content, parsed.pages)
        assert chunk_segments(parsed.kind, segments, small) == parsed.chunks
    assert parsed.content == "\n\n".join(texts)
    assert [parsed.content[start:end] for _, start, end in parsed.pages] == texts
    assert [page for page, _, _ in parsed.pages] == [1, 2, 3]


def test_unchanged_rebuild_embeds_nothing_again(tmp_path):
    settings = make_settings(tmp_path, chunk_size=200, chunk_overlap=20).model_copy(
        update={"embedding_provider": "ollama", "rerank_provider": "none"}
    )

    class Counting(Embeddings):
        def __init__(self):
            self.documents = 0

        def embed_documents(self, texts):
            self.documents += len(texts)
            return [[1.0, float(len(text) % 7), 0.5] for text in texts]

        def embed_query(self, text):
            return [1.0, 1.0, 0.5]

    store = KnowledgeStore(settings.data_dir)
    add(store, settings, "handbook.md", HANDBOOK)

    async def search(retriever):
        return [item["id"] for item in await retriever.search("住宿标准", mode="vector", top_k=4)]

    first = Retriever(store, settings, Counting())
    ids = asyncio.run(search(first))
    assert first.embeddings.documents == len(store.chunks())

    assert reindex_all(store, settings, force=True)["reindexed"] == 0
    again = Retriever(store, settings, Counting())
    assert asyncio.run(search(again)) == ids
    assert again.embeddings.documents == 0


# ---- rows without stored text: stitched, labelled, then stable --------------


def test_legacy_markdown_is_rebuilt_once_and_then_left_alone(small, store):
    doc = legacy_md(store, small)

    first = reindex_all(store, small)

    summary = first["documents"][0]
    assert (summary["status"], summary["origin"]) == ("changed", "reconstructed")
    assert summary["stitched"] == (len(LEGACY_MD), len(LEGACY_BODY))
    raw = store.raw_document(doc["id"])
    assert raw["metadata"] == LEGACY_META == summary["metadata"]
    assert raw["content"] == LEGACY_BODY
    chunks = store.chunks([doc["id"]])
    assert len(chunks) > 1 and all("exam_weight" not in chunk["text"] for chunk in chunks)
    assert store.text_origin(doc["id"]) == "reconstructed"

    cache_all(store)
    settled = state(store)
    assert reindex_all(store, small)["reindexed"] == 0
    assert reindex_all(store, small, force=True)["reindexed"] == 0
    assert state(store) == settled


def test_front_matter_never_returns_to_the_body(small, store):
    doc = legacy_md(store, small)

    reindex_document(store, small, doc["id"])
    reindex_document(store, small, doc["id"], force=True)

    raw = store.raw_document(doc["id"])
    assert raw["metadata"] == LEGACY_META
    assert "exam_weight" not in raw["content"]
    assert all("exam_weight" not in chunk["text"] for chunk in store.chunks([doc["id"]]))


def test_stitched_markdown_with_a_block_yaml_rejects_keeps_it_and_says_so(small, store):
    text = "---\ntitle: RAG: 基础\n---\n\n# 文档\n\n正文内容。"
    doc = legacy_md(store, small, text=text)

    summary = reindex_all(store, small)["documents"][0]

    assert summary["status"] == "changed" and summary["metadata"] == {}
    assert any("不是合法的 YAML" in note for note in summary["notes"])
    # Exactly what an upload of the same file does today: the block stays body text.
    assert (
        store.raw_document(doc["id"])["content"]
        == parse_document("x.md", text.encode(), small).content
    )


def test_inline_heading_paths_of_old_chunks_do_not_become_body_text(tmp_path):
    settings = make_settings(tmp_path, chunk_size=300, chunk_overlap=60)
    store = KnowledgeStore(settings.data_dir)
    doc = add(store, settings, "handbook.md", HANDBOOK)
    old = v030_chunks(HANDBOOK, settings)
    assert sum(chunk.startswith("员工手册 › 差旅报销\n\n") for chunk in old) >= 2
    legacy_rows(store, doc["id"], old)

    summary = reindex_all(store, settings)["documents"][0]

    content = store.raw_document(doc["id"])["content"]
    assert summary["origin"] == "reconstructed"
    assert any("标题路径" in note for note in summary["notes"])
    assert " › " not in content
    assert all(content.count(f"第{i}条：") == 1 for i in range(1, 30))
    assert "".join(content.split()) == "".join(HANDBOOK.split())
    assert summary["stitched"] == (sum(len(chunk) for chunk in old), len(content))


def test_strip_heading_paths_only_removes_real_paths():
    chunks = [
        {"index": 0, "text": "## 差旅 ##\n\n第一段。", "section": ""},
        {"index": 1, "text": "手册 › 差旅 ##\n\n第二段。", "section": ""},
        {"index": 2, "text": "手册 › 差旅 ##\n\n第三段。", "section": ""},
        {"index": 3, "text": "差旅\n\n只是恰好以这个词开头的一段。", "section": ""},
        {"index": 4, "text": "## 考勤\n\n迟到。", "section": ""},
        {"index": 5, "text": "无关的一行\n\n正文。", "section": ""},
    ]
    stripped, removed = strip_heading_paths(chunks)
    assert removed == ["手册 › 差旅 ##", "手册 › 差旅 ##"]
    assert [chunk["text"] for chunk in stripped] == [
        "## 差旅 ##\n\n第一段。",
        "第二段。",
        "第三段。",
        "差旅\n\n只是恰好以这个词开头的一段。",
        "## 考勤\n\n迟到。",
        "无关的一行\n\n正文。",
    ]
    assert chunks[1]["text"].startswith("手册")  # the input is not modified


def test_reconstruct_content_joins_without_gluing_or_swallowing():
    def stitch(*texts):
        return reconstruct_content([{"index": i, "text": text} for i, text in enumerate(texts)])

    assert stitch("alpha beta gamma", "gamma delta epsilon") == "alpha beta gamma delta epsilon"
    joined = stitch("# A\n\nfirst section ends here.", "# B\n\nsecond section.")
    assert "\n# B" in joined and "here.# B" not in joined
    assert stitch("we saw the cat", "tiger was asleep") == "we saw the cat\n\ntiger was asleep"
    assert stitch("A total of", "official records") == "A total of\n\nofficial records"
    assert stitch("第一句。第二句", "。第三句") == "第一句。第二句。第三句"
    assert stitch("first", "  \n ", "second") == "first\n\nsecond"
    assert stitch(" \n") == "" and reconstruct_content([]) == ""


def test_stitching_removes_an_overlap_larger_than_the_current_setting(tmp_path):
    indexed = make_settings(tmp_path, chunk_size=1000, chunk_overlap=400)
    text = "".join(f"第{i}条规定：报销单据需要在三十天内提交给财务部门审核。\n" for i in range(120))
    chunks = [
        {"index": i, "text": piece} for i, (_, piece) in enumerate(chunk_plain(text, indexed))
    ]
    shared = [
        max(n for n in range(len(b["text"])) if a["text"].endswith(b["text"][:n]))
        for a, b in zip(chunks, chunks[1:], strict=False)
    ]
    assert len(chunks) > 3 and min(shared) > 200  # beyond the old CHUNK_OVERLAP + 200 limit

    assert reconstruct_content(chunks, max_overlap=0) == text.strip()


# ---- stored text with a leading `---` block ----------------------------------


def test_leftover_front_matter_is_removed_from_content_without_touching_chunks(small, store):
    doc = leftover(store, small, FRONT, LEGACY_META)
    cache_all(store)
    before = state(store)

    summary = reindex_all(store, small)["documents"][0]

    after = state(store)
    assert (summary["status"], summary["origin"]) == ("changed", "reconstructed")
    assert (summary["kept"], summary["added"], summary["removed"]) == (len(before["chunks"]), 0, 0)
    assert any("front matter" in note for note in summary["notes"])
    raw = store.raw_document(doc["id"])
    assert raw["content"] == LEGACY_BODY and raw["metadata"] == LEGACY_META
    assert after["chunks"] == before["chunks"] and after["embeddings"] == before["embeddings"]
    assert after["version"] == before["version"]
    assert all("exam_weight" not in chunk["text"] for chunk in store.chunks())
    assert reindex_all(store, small, force=True)["documents"][0]["status"] == "unchanged"
    assert state(store) == after


def test_front_matter_in_the_chunks_needs_the_original_to_be_removed(small, store, tmp_path):
    # What the earlier forced rebuild left: the front matter as chunk 0, metadata equal to
    # it. A file with the same block twice looks exactly like this, so nothing is guessed.
    doc = add(store, small, "left.md", FRONT + LEGACY_BODY)
    with_front = chunk_markdown(FRONT + LEGACY_BODY, small)
    assert with_front[0][1].startswith("---")
    legacy_rows(store, doc["id"], with_front, content=FRONT + LEGACY_BODY, metadata=LEGACY_META)
    cache_all(store)
    before = state(store)
    old = {chunk["text"]: chunk["id"] for chunk in store.chunks()}

    summary = reindex_all(store, small)["documents"][0]

    assert summary["status"] == "untouched"
    assert any("无法区分" in note and "--originals" in note for note in summary["notes"])
    assert state(store) == before

    (tmp_path / "originals").mkdir()
    (tmp_path / "originals" / "left.md").write_text(FRONT + LEGACY_BODY, encoding="utf-8")
    summary = reindex_all(store, small, originals=find_originals([tmp_path / "originals"], small))[
        "documents"
    ][0]

    chunks = store.chunks([doc["id"]])
    assert (summary["origin"], summary["removed"], summary["added"]) == ("extracted", 1, 0)
    assert [chunk["index"] for chunk in chunks] == list(range(len(chunks)))
    assert all(not chunk["text"].startswith("---") for chunk in chunks)
    assert all(old[chunk["text"]] == chunk["id"] for chunk in chunks)
    assert vector_ids(store) == {chunk["id"] for chunk in chunks}
    assert store.raw_document(doc["id"])["content"] == LEGACY_BODY


@pytest.mark.parametrize(
    "front,metadata",
    [
        # Each block is fine for the 0.3.0 line parser and rejected or read differently today.
        (
            '---\ntitle: RAG: 基础\nexam_weight: "20%"\n---\n',
            {"title": "RAG: 基础", "exam_weight": "20%"},
        ),
        ("---\ndomain:Legacy\n---\n", {"domain": "Legacy"}),
        (
            '---\n"exam weight": "20%"\ndomain: Legacy\n---\n',
            {'"exam weight"': "20%", "domain": "Legacy"},
        ),
        ("---\non: call\ndomain: Legacy\n---\n", {"on": "call", "domain": "Legacy"}),
        ("---\nweight: %20\ndomain: Legacy\n---\n", {"weight": "%20", "domain": "Legacy"}),
        # Metadata no parser here reproduces: the chunks still show the block was left out.
        ("---\ntitle: RAG: 基础\n---\n", {"title": "edited by hand"}),
    ],
)
def test_leftover_blocks_from_the_old_line_parser_never_reach_the_chunks(
    small, store, front, metadata
):
    doc = leftover(store, small, front, metadata)
    cache_all(store)
    before = state(store)

    first = reindex_all(store, small)["documents"][0]

    assert first["status"] == "changed" and first["notes"]  # a seen block is always reported
    raw = store.raw_document(doc["id"])
    assert raw["content"] == LEGACY_BODY and raw["metadata"] == metadata
    assert state(store)["chunks"] == before["chunks"]
    assert state(store)["embeddings"] == before["embeddings"]
    assert not any(chunk["text"].startswith("---") for chunk in store.chunks())
    settled = state(store)
    assert reindex_all(store, small)["documents"][0]["status"] == "unchanged"
    assert state(store) == settled


def test_a_block_the_chunks_already_contain_is_body_text_and_stays(small, store):
    # Uploaded before source records existed: YAML rejected the block, so it was chunked.
    text = "---\ntitle: RAG: 基础\n---\n\n# 文档\n\n" + "正文内容比较长。" * 40
    doc = add(store, small, "body.md", text)
    forget_source(store)
    cache_all(store)
    before = state(store)

    summary = reindex_all(store, small)["documents"][0]

    after = state(store)
    assert (summary["status"], summary["origin"]) == ("changed", "legacy")
    assert (summary["added"], summary["removed"]) == (0, 0)
    assert any("按正文保留" in note for note in summary["notes"])
    assert store.raw_document(doc["id"])["content"] == text
    assert after["chunks"] == before["chunks"] and after["embeddings"] == before["embeddings"]


def test_a_block_that_cannot_be_classified_leaves_the_document_untouched(small, store):
    # Metadata that is not this block, and a first chunk that fits both readings.
    body = "\n---\n\n# 文档\n\n" + "正文内容比较长。" * 40
    doc = add(store, small, "odd.md", body)
    legacy_rows(
        store,
        doc["id"],
        [text for _, text in chunk_markdown(body, small)],
        content="---\nkey: value\n---" + body,
        metadata={"other": "1"},
    )
    assert store.chunks()[0]["text"] == "---"
    cache_all(store)
    before = state(store)

    for _ in range(2):
        summary = reindex_all(store, small)["documents"][0]
        assert summary["status"] == "untouched" and summary["origin"] == ""
        assert any("无法判断" in note for note in summary["notes"])
        assert state(store) == before
    assert not (small.data_dir / "backups").exists()
    assert store.text_origin(doc["id"]) == "legacy"


def test_unparsed_block_missing_from_chunks_and_metadata_is_not_dropped(small, store):
    doc = leftover(store, small, "---\ntitle: RAG: 基础\n---\n", {})
    before = state(store)

    summary = reindex_all(store, small)["documents"][0]

    assert summary["status"] == "untouched"
    assert state(store) == before
    assert store.raw_document(doc["id"])["content"].startswith("---\ntitle: RAG")


def test_valid_block_missing_from_chunks_moves_into_empty_metadata(small, store):
    doc = leftover(store, small, FRONT, {})

    summary = reindex_all(store, small)["documents"][0]

    raw = store.raw_document(doc["id"])
    assert summary["origin"] == "reconstructed" and summary["added"] == 0
    assert raw["metadata"] == LEGACY_META and raw["content"] == LEGACY_BODY


def test_a_tracked_body_that_starts_with_a_block_is_never_scanned(small, store):
    text = "---\ntitle: 元数据\n---\n---\ntitle: 元数据\n---\n\n# 正文\n\n这一块是正文的一部分。"
    doc = add(store, small, "twice.md", text)
    assert store.raw_document(doc["id"])["content"].startswith("---\ntitle: 元数据\n---")
    before = state(store)

    assert reindex_all(store, small, force=True)["documents"][0]["status"] == "unchanged"
    assert state(store) == before


# ---- stored text without a source record --------------------------------------


def test_only_the_chunk_that_differs_is_replaced(small, store):
    doc = add(store, small, "handbook.md", HANDBOOK)
    forget_source(store)
    chunks = store.chunks([doc["id"]])
    assert len(chunks) > 3
    victim = chunks[2]
    # Cut differently, as another splitter would: still text of the document, not the chunk
    # the current rules produce. (Text the stored content lacks is a different case.)
    with store.connect() as conn:
        conn.execute("UPDATE chunks SET text=? WHERE id=?", (victim["text"][:-7], victim["id"]))
    cache_all(store)

    summary = reindex_all(store, small)["documents"][0]

    after = store.chunks([doc["id"]])
    assert (summary["kept"], summary["added"], summary["removed"]) == (len(chunks) - 1, 1, 1)
    assert [chunk["text"] for chunk in after] == [chunk["text"] for chunk in chunks]
    kept = {chunk["id"] for chunk in chunks} - {victim["id"]}
    assert {chunk["id"] for chunk in after if chunk["index"] != 2} == kept
    assert after[2]["id"] != victim["id"]
    assert vector_ids(store) == kept


def test_old_chunks_with_inline_paths_are_rebuilt_from_stored_text(tmp_path):
    settings = make_settings(tmp_path, chunk_size=300, chunk_overlap=60)
    store = KnowledgeStore(settings.data_dir)
    doc = add(store, settings, "handbook.md", HANDBOOK)
    old = v030_chunks(HANDBOOK, settings)
    legacy_rows(store, doc["id"], old, content=HANDBOOK)
    cache_all(store)
    whole = {chunk["text"]: chunk["id"] for chunk in store.chunks() if " › " not in chunk["text"]}

    summary = reindex_all(store, settings)["documents"][0]

    chunks = store.chunks([doc["id"]])
    assert (summary["status"], summary["origin"]) == ("changed", "legacy")
    assert store.raw_document(doc["id"])["content"] == HANDBOOK
    assert all(chunk["text"] in HANDBOOK for chunk in chunks)
    survivors = {chunk["text"]: chunk["id"] for chunk in chunks if chunk["text"] in whole}
    assert "## 考勤\n\n迟到三次按旷工半天处理。" in survivors
    assert all(whole[text] == chunk_id for text, chunk_id in survivors.items())
    assert set(survivors.values()) <= vector_ids(store)


def test_a_record_whose_text_changed_behind_it_is_not_trusted(small, store):
    doc = add(store, small, "note.md", "# 标题\n\n原来的正文。")
    assert store.text_origin(doc["id"]) == "extracted"
    extended = "# 标题\n\n原来的正文。\n\n## 补充\n\n后来加进全文的一段。"
    with store.connect() as conn:
        conn.execute("UPDATE documents SET content=? WHERE id=?", (extended, doc["id"]))

    assert store.text_origin(doc["id"]) == "legacy"
    summary = reindex_all(store, small)["documents"][0]

    assert (summary["status"], summary["origin"]) == ("changed", "legacy")
    assert (summary["kept"], summary["added"], summary["removed"]) == (1, 1, 0)
    assert [chunk["text"] for chunk in store.chunks()] == [
        "# 标题\n\n原来的正文。",
        "## 补充\n\n后来加进全文的一段。",
    ]
    assert source_row(store, doc["id"]) == ("legacy", [])


def test_text_replaced_behind_a_record_does_not_cost_the_chunks_their_words(small, store):
    doc = add(store, small, "note.md", "# 标题\n\n原来的正文。")
    with store.connect() as conn:
        conn.execute(
            "UPDATE documents SET content=? WHERE id=?", ("# 标题\n\n改过的正文。", doc["id"])
        )
    before = state(store)

    summary = reindex_all(store, small)["documents"][0]

    assert summary["status"] == "untouched"
    assert any("原来的正文" in note for note in summary["notes"])
    assert state(store) == before and store.text_origin(doc["id"]) == "legacy"


def test_replace_index_drops_the_source_record(small, store):
    doc = add(store, small, "note.md", "# 标题\n\n正文。")
    raw = store.raw_document(doc["id"])

    store.replace_index(
        doc["id"], raw["metadata"], raw["content"], [{"index": 0, "text": "正文。", "page": None}]
    )

    assert source_row(store, doc["id"]) is None
    assert store.text_origin(doc["id"]) == "legacy"


def test_deleting_a_document_removes_its_source_record(small, store):
    doc = add(store, small, "note.md", "# 标题\n\n正文。")
    assert source_row(store, doc["id"]) == ("extracted", [])

    store.delete_document(doc["id"])

    assert state(store)["sources"] == []


# ---- PDF pages ---------------------------------------------------------------


def test_forced_rebuild_keeps_pdf_pages(tmp_path):
    settings = make_settings(tmp_path)
    store = KnowledgeStore(settings.data_dir)
    doc = add(store, settings, "three.pdf", make_pdf(SMALL_PDF))
    cache_all(store)
    before = state(store)

    assert reindex_document(store, settings, doc["id"], force=True) is None

    assert [chunk["page"] for chunk in store.chunks([doc["id"]])] == [1, 2, 3]
    assert state(store) == before


def test_rechunking_a_pdf_with_other_settings_keeps_every_chunk_on_its_page(tmp_path):
    data = make_pdf(PDF_PAGES)
    texts = page_texts(data)
    store = KnowledgeStore(make_settings(tmp_path).data_dir)
    doc = add(store, make_settings(tmp_path), "three.pdf", data)
    assert len(store.chunks()) == 3
    smaller = make_settings(tmp_path, chunk_size=200, chunk_overlap=20)

    summary = reindex_all(store, smaller)["documents"][0]

    chunks = store.chunks([doc["id"]])
    assert summary["status"] == "changed" and len(chunks) > 3
    assert {chunk["page"] for chunk in chunks} == {1, 2, 3}
    assert all(chunk["text"] in texts[chunk["page"] - 1] for chunk in chunks)
    assert store.text_origin(doc["id"]) == "extracted"


def test_pdf_from_before_page_spans_is_adopted_without_rewriting_anything(small, store):
    data = make_pdf(PDF_PAGES)
    texts = page_texts(data)
    doc = add(store, small, "three.pdf", data)
    forget_source(store)
    cache_all(store)
    before = state(store)

    summary = reindex_all(store, small)["documents"][0]

    after = state(store)
    assert (summary["status"], summary["origin"]) == ("changed", "legacy")
    assert (summary["added"], summary["removed"]) == (0, 0)
    assert {key: after[key] for key in ("documents", "chunks", "embeddings", "version")} == {
        key: before[key] for key in ("documents", "chunks", "embeddings", "version")
    }
    origin, spans = source_row(store, doc["id"])
    content = store.raw_document(doc["id"])["content"]
    assert origin == "legacy"
    assert [(page, content[start:end].strip()) for page, start, end in spans] == [
        (number, text.strip()) for number, text in enumerate(texts, start=1)
    ]

    other = make_settings(small.data_dir.parent, chunk_size=300, chunk_overlap=0)
    assert reindex_all(store, other)["documents"][0]["status"] == "changed"
    chunks = store.chunks([doc["id"]])
    assert {chunk["page"] for chunk in chunks} == {1, 2, 3}
    assert all(chunk["text"] in texts[chunk["page"] - 1] for chunk in chunks)


def test_untracked_pdf_whose_pages_start_or_end_with_whitespace_keeps_its_chunks(tmp_path):
    settings = make_settings(tmp_path, chunk_size=400, chunk_overlap=80)
    pages = [[" ", *lines, " "] for lines in PDF_PAGES]
    data = make_pdf(pages)
    texts = page_texts(data)
    assert all(text != text.strip() for text in texts)
    store = KnowledgeStore(settings.data_dir)
    doc = add(store, settings, "padded.pdf", data)
    forget_source(store)
    cache_all(store)
    before = state(store)

    summary = reindex_all(store, settings)["documents"][0]

    after = state(store)
    assert summary["status"] == "changed" and (summary["added"], summary["removed"]) == (0, 0)
    assert after["documents"] == before["documents"]
    assert after["chunks"] == before["chunks"] and after["embeddings"] == before["embeddings"]
    assert reindex_all(store, settings)["documents"][0]["status"] == "unchanged"
    assert source_row(store, doc["id"])[0] == "legacy"


def test_legacy_pdf_without_stored_text_is_stitched_page_by_page(small, store):
    data = make_pdf(PDF_PAGES)
    texts = page_texts(data)
    doc = add(store, small, "three.pdf", data)
    old = store.chunks([doc["id"]])
    legacy_rows(store, doc["id"], [c["text"] for c in old], pages=[c["page"] for c in old])

    summary = reindex_all(store, small)["documents"][0]

    chunks = store.chunks([doc["id"]])
    content = store.raw_document(doc["id"])["content"]
    origin, spans = source_row(store, doc["id"])
    assert summary["origin"] == origin == "reconstructed"
    assert {chunk["page"] for chunk in chunks} == {1, 2, 3}
    assert all(chunk["text"] in texts[chunk["page"] - 1] for chunk in chunks)
    assert content == "\n\n".join(content[start:end] for _, start, end in spans)
    assert ["".join(content[start:end].split()) for _, start, end in spans] == [
        "".join(text.split()) for text in texts
    ]


def test_pdf_whose_pages_cannot_be_located_is_left_untouched(small, store):
    doc = add(store, small, "repeat.pdf", make_pdf([["the same line again"] * 40] * 2))
    forget_source(store)
    cache_all(store)
    before = state(store)
    assert len(before["chunks"]) > 4

    for _ in range(2):
        summary = reindex_all(store, small)["documents"][0]
        assert summary["status"] == "untouched"
        assert any("无法从现有片段确定各页" in note for note in summary["notes"])
        assert state(store) == before
    assert source_row(store, doc["id"]) is None


def test_pdf_with_partly_paged_chunks_is_left_untouched(small, store):
    doc = add(store, small, "three.pdf", make_pdf(SMALL_PDF))
    forget_source(store)
    with store.connect() as conn:
        conn.execute("UPDATE chunks SET page=NULL WHERE position=1")
    before = state(store)

    for content in (None, ""):
        if content is not None:
            with store.connect() as conn:
                conn.execute("UPDATE documents SET content=''")
            before = state(store)
        summary = reindex_all(store, small)["documents"][0]
        assert summary["status"] == "untouched"
        assert any("页码不完整" in note for note in summary["notes"])
        assert state(store) == before
    assert source_row(store, doc["id"]) is None


def test_pdf_whose_pages_an_old_rebuild_destroyed_is_recorded_as_such(small, store):
    doc = add(store, small, "three.pdf", make_pdf(SMALL_PDF))
    content = store.raw_document(doc["id"])["content"]
    legacy_rows(store, doc["id"], [t for _, t in chunk_plain(content, small)], content=content)
    cache_all(store)
    before = state(store)

    summary = reindex_all(store, small)["documents"][0]

    assert (summary["status"], summary["origin"]) == ("changed", "legacy")
    assert (summary["added"], summary["removed"]) == (0, 0)
    assert any("没有页码记录" in note for note in summary["notes"])
    assert state(store)["chunks"] == before["chunks"]
    again = reindex_all(store, small)["documents"][0]
    assert again["status"] == "unchanged" and any("没有页码记录" in n for n in again["notes"])


def test_pages_destroyed_behind_a_valid_record_are_restored(small, store):
    doc = add(store, small, "three.pdf", make_pdf(SMALL_PDF))
    content = store.raw_document(doc["id"])["content"]
    record = source_row(store, doc["id"])
    # What the previous rebuild did: same content written back, one chunk, page NULL.
    with store.connect() as conn:
        conn.execute("DELETE FROM chunks")
        conn.execute(
            "INSERT INTO chunks(id, document_id, position, text, page, terms, section)"
            " VALUES (?,?,0,?,NULL,NULL,'')",
            (uuid.uuid4().hex, doc["id"], content),
        )
    assert source_row(store, doc["id"]) == record

    summary = reindex_all(store, small)["documents"][0]

    assert summary["status"] == "changed"
    assert [(c["page"], c["text"]) for c in store.chunks()] == [
        (1, "Page one alpha"),
        (2, "Page two beta"),
        (3, "Page three gamma"),
    ]


def test_a_plan_that_would_take_page_numbers_away_is_refused(small, store):
    doc = add(store, small, "three.pdf", make_pdf(SMALL_PDF))
    with store.connect() as conn:
        conn.execute("UPDATE document_sources SET pages='[]'")
    cache_all(store)
    before = state(store)

    summary = reindex_all(store, small, force=True)["documents"][0]

    assert summary["status"] == "untouched"
    assert any("失去页码" in note for note in summary["notes"])
    assert state(store) == before
    assert [chunk["page"] for chunk in store.chunks([doc["id"]])] == [1, 2, 3]


def test_add_document_refuses_paged_chunks_without_page_spans(small, store):
    parsed = parse_document("three.pdf", make_pdf(SMALL_PDF), small)
    broken = ParsedDocument(
        name=parsed.name,
        title=parsed.title,
        kind=parsed.kind,
        size=parsed.size,
        digest=parsed.digest,
        chunks=parsed.chunks,
        content=parsed.content,
    )

    with pytest.raises(ValueError, match="page span"):
        store.add_document(broken)
    assert store.stats() == {"documents": 0, "chunks": 0}


def test_locate_pages_is_exact_or_refuses(tmp_path):
    samples = [path.read_text() for path in sorted((PROJECT_ROOT / "sample_docs").glob("*.md"))]
    assert len(samples) == 6
    texts = [samples[0], samples[1], " \n\n ", *samples[2:]]
    segments = [(number, text) for number, text in enumerate(texts, start=1)]
    content, _ = join_segments(segments)
    for size, overlap in ((850, 120), (400, 80), (200, 0)):
        settings = make_settings(tmp_path, chunk_size=size, chunk_overlap=overlap)
        chunks = chunk_segments("pdf", segments, settings)
        spans = locate_pages(content, chunks)
        assert [(page, content[start:end]) for page, start, end in spans] == [
            (number, text.strip()) for number, text in segments if text.strip()
        ]
        altered = [dict(chunk) for chunk in chunks]
        altered[len(altered) // 2]["text"] += " 多出来的字"
        assert locate_pages(content, altered) is None
    assert locate_pages(content, [{**chunk, "page": None} for chunk in chunks]) is None
    assert locate_pages(content, []) is None


# ---- originals ---------------------------------------------------------------


def test_original_file_with_the_same_digest_rebuilds_losslessly(small, store, tmp_path):
    text = FRONT + HANDBOOK
    doc = add(store, small, "handbook.md", text)
    legacy_rows(store, doc["id"], v030_chunks(text, small))
    folder = tmp_path / "originals"
    (folder / "nested").mkdir(parents=True)
    (folder / "renamed copy.md").write_text(text, encoding="utf-8")
    (folder / "unrelated.md").write_text("# 无关\n\n别的内容。", encoding="utf-8")
    (folder / "nested" / "deep.md").write_text("# 子目录\n\n不会被查找。", encoding="utf-8")
    originals = find_originals([folder, tmp_path / "missing"], small)
    assert sorted(path.name for path in originals.values()) == ["renamed copy.md", "unrelated.md"]

    result = reindex_all(store, small, originals=originals)

    fresh = parse_document("handbook.md", text.encode(), small)
    summary = result["documents"][0]
    assert (summary["status"], summary["origin"]) == ("changed", "extracted")
    assert any("原件" in note for note in summary["notes"])
    raw = store.raw_document(doc["id"])
    assert raw["content"] == fresh.content and raw["metadata"] == fresh.metadata
    assert [(c["section"], c["text"]) for c in store.chunks()] == [
        (c["section"], c["text"]) for c in fresh.chunks
    ]
    assert store.stats()["documents"] == 1
    settled = state(store)
    assert reindex_all(store, small, originals=originals)["reindexed"] == 0
    assert state(store) == settled


def test_original_restores_pdf_pages_an_old_rebuild_destroyed(small, store, tmp_path):
    data = make_pdf(SMALL_PDF)
    doc = add(store, small, "three.pdf", data)
    content = store.raw_document(doc["id"])["content"]
    legacy_rows(store, doc["id"], [t for _, t in chunk_plain(content, small)], content=content)
    assert [chunk["page"] for chunk in store.chunks()] == [None]
    (tmp_path / "originals").mkdir()
    (tmp_path / "originals" / "scan-copy.pdf").write_bytes(data)

    summary = reindex_all(store, small, originals=find_originals([tmp_path / "originals"], small))[
        "documents"
    ][0]

    assert summary["origin"] == "extracted"
    assert [chunk["page"] for chunk in store.chunks([doc["id"]])] == [1, 2, 3]
    assert source_row(store, doc["id"])[1] == parse_document("a.pdf", data, small).pages


def test_original_that_no_longer_parses_falls_back_to_stored_text(small, store, tmp_path):
    data = make_pdf(SMALL_PDF)
    pdf = add(store, small, "three.pdf", data)
    forget_source(store)
    other = legacy_md(store, small)
    (tmp_path / "originals").mkdir()
    (tmp_path / "originals" / "three.pdf").write_bytes(data)
    strict = small.model_copy(update={"max_pdf_pages": 2})

    result = reindex_all(store, strict, originals=find_originals([tmp_path / "originals"], strict))

    summary = by_name(result)["three.pdf"]
    assert (summary["status"], summary["origin"]) == ("changed", "legacy")
    assert any("原件无法按当前设置解析" in note for note in summary["notes"])
    assert [chunk["page"] for chunk in store.chunks([pdf["id"]])] == [1, 2, 3]
    assert by_name(result)["legacy.md"]["status"] == "changed"
    assert store.raw_document(other["id"])["metadata"] == LEGACY_META


# ---- failures: all or nothing, and never fatal for the other documents ---------


def test_documents_that_cannot_be_planned_do_not_block_the_others(small, store, capsys):
    first = legacy_md(store, small)
    blank = add(store, small, "blank.txt", "some text")
    legacy_rows(store, blank["id"], [" \n "])
    orphan = add(store, small, "orphan.txt", "other text")
    legacy_rows(store, orphan["id"], [])
    untouched = state(store)

    assert run(["--dry-run"], small) == 1
    assert "未处理 2 篇" in capsys.readouterr().out and state(store) == untouched
    assert run([], small) == 1

    output = capsys.readouterr()
    assert "更新 1 篇，无变化 0 篇，未处理 2 篇" in output.out
    assert "有 2 篇文档未处理：blank.txt、orphan.txt" in output.err
    assert store.raw_document(first["id"])["metadata"] == LEGACY_META
    settled = state(store)
    assert [row[3] for row in settled["chunks"] if row[1] == blank["id"]] == [" \n "]
    assert {row[0] for row in settled["sources"]} == {first["id"]}

    assert run([], small) == 1
    again = capsys.readouterr()
    assert "更新 0 篇，无变化 1 篇，未处理 2 篇" in again.out and "备份：" not in again.out
    assert state(store) == settled
    assert len(list((small.data_dir / "backups").iterdir())) == 1


def test_library_run_reports_each_document(small, store):
    legacy_md(store, small)
    bad = add(store, small, "bad.txt", "some text")
    legacy_rows(store, bad["id"], [" \n "])

    result = reindex_all(store, small)

    statuses = {name: doc["status"] for name, doc in by_name(result).items()}
    assert statuses == {"legacy.md": "changed", "bad.txt": "untouched"}
    assert (result["changed"], result["unchanged"], result["untouched"]) == (1, 0, 1)
    assert any("没有文字" in note for note in by_name(result)["bad.txt"]["notes"])


def test_unknown_document_is_an_error(small, store):
    with pytest.raises(DocumentError, match="文档不存在"):
        reindex_document(store, small, "0" * 32)


def test_write_failure_in_the_middle_rolls_everything_back(small, store, monkeypatch):
    legacy_md(store, small, "one.md", LEGACY_MD)
    legacy_md(store, small, "two.md", LEGACY_MD + "more")
    cache_all(store)
    before = state(store)
    original = KnowledgeStore._write_source
    calls = []

    def failing(conn, *args):
        calls.append(1)
        if len(calls) == 2:
            raise sqlite3.OperationalError("disk I/O error")
        original(conn, *args)

    monkeypatch.setattr(KnowledgeStore, "_write_source", staticmethod(failing))

    with pytest.raises(DocumentError, match="disk I/O error.*备份已删除") as raised:
        reindex_all(store, small)

    assert isinstance(raised.value.__cause__, sqlite3.OperationalError)
    assert len(calls) == 2
    assert state(store) == before
    # The database is as it was, so the backup of this run would protect nothing.
    assert list((small.data_dir / "backups").iterdir()) == []


def test_library_changed_after_planning_aborts_before_the_backup(small, store):
    legacy_md(store, small)
    plan = plan_reindex(store, small)
    assert len(plan.changed) == 1
    add(KnowledgeStore(small.data_dir), small, "new.md", "# 新文档\n\n期间上传。")
    before = state(store)

    with pytest.raises(DocumentError, match="发生了变化") as raised:
        apply_plan(store, plan)

    assert "备份" not in str(raised.value)
    assert state(store) == before
    assert not (small.data_dir / "backups").exists()


def test_backup_is_taken_while_the_write_lock_is_held(small, store, monkeypatch):
    legacy_md(store, small)
    original = store_module._copy_database
    seen = []

    def copy_while_checking(source, target):
        with closing(sqlite3.connect(source, timeout=0)) as other:
            try:
                other.execute("BEGIN IMMEDIATE")
                seen.append("free")
            except sqlite3.OperationalError as exc:
                seen.append(str(exc))
            # Readers are not blocked, and they still see the state before the rebuild.
            seen.append(other.execute("SELECT content FROM documents").fetchone()[0])
        original(source, target)

    monkeypatch.setattr(store_module, "_copy_database", copy_while_checking)

    info = reindex_all(store, small)["backup"]

    assert seen == ["database is locked", ""]
    with closing(sqlite3.connect(info.path)) as copy:
        assert copy.execute("SELECT content FROM documents").fetchone()[0] == ""
    assert store.raw_document(store.list_documents()[0]["id"])["content"] == LEGACY_BODY


def test_vectors_cached_for_a_chunk_the_plan_removes_do_not_linger(small, store):
    doc = legacy_md(store, small)
    plan = plan_reindex(store, small)
    (removed,) = plan.changed[0].removed
    store.cache_vectors(FINGERPRINT, {removed: [1.0, 0.0]})
    assert vector_ids(store) == {removed}

    apply_plan(store, plan)

    assert vector_ids(store) == set()
    assert removed not in {chunk["id"] for chunk in store.chunks([doc["id"]])}
    with store.connect() as conn:
        assert conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0] == 0


def test_capacity_is_checked_before_anything_is_written(small):
    store = KnowledgeStore(small.data_dir, max_chunks=4)
    legacy_md(store, small)
    add(store, small, "other.md", "# 另一篇\n\n正文。")
    before = state(store)
    assert len(before["chunks"]) == 2  # the rebuild would make it five

    with pytest.raises(DocumentError, match="容量限制"):
        reindex_all(store, small)

    assert state(store) == before
    assert not (small.data_dir / "backups").exists()


def test_dry_run_reports_and_writes_nothing(small, store):
    legacy_md(store, small)
    add(store, small, "fine.md", "# 正常\n\n新上传的文档。")
    pdf = add(store, small, "repeat.pdf", make_pdf([["the same line again"] * 40] * 2))
    forget_source(store, pdf["id"])
    cache_all(store)
    before = state(store)

    result = reindex_all(store, small, dry_run=True)

    assert result["dry_run"] is True and result["backup"] is None
    assert (result["changed"], result["unchanged"], result["untouched"]) == (1, 1, 1)
    legacy = by_name(result)["legacy.md"]
    assert (legacy["origin"], legacy["kept"], legacy["removed"]) == ("reconstructed", 0, 1)
    assert legacy["added"] == legacy["chunks"] > 1
    assert state(store) == before
    assert not (small.data_dir / "backups").exists()


# ---- backup ------------------------------------------------------------------


def test_backup_is_one_verified_private_file_and_restores_the_old_state(small, store):
    doc = legacy_md(store, small)
    cache_all(store)
    before = state(store)
    # A reader that keeps the WAL from being folded into the main file.
    reader = sqlite3.connect(store.path)
    reader.execute("SELECT COUNT(*) FROM chunks").fetchone()

    result = reindex_all(store, small)

    info = result["backup"]
    folder = small.data_dir / "backups"
    assert [path.name for path in folder.iterdir()] == [info.path.name]
    assert info.path.name.startswith("knowledge-") and info.path.suffix == ".sqlite3"
    assert stat.S_IMODE(info.path.stat().st_mode) == 0o600
    assert stat.S_IMODE(folder.stat().st_mode) == 0o700
    assert (info.documents, info.chunks, info.embeddings) == (1, 1, 1)
    copy = sqlite3.connect(f"file:{info.path}?mode=ro", uri=True)
    assert copy.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
    assert copy.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
    assert copy.execute("SELECT id FROM chunks").fetchall() == [(before["chunks"][0][0],)]
    assert copy.execute("SELECT chunk_id FROM embeddings").fetchall() == [(before["chunks"][0][0],)]
    copy.close()
    assert state(store) != before

    # The printed restore steps: stop everything, replace the file, drop -wal and -shm.
    reader.close()
    shutil.copyfile(info.path, store.path)
    for tail in ("-wal", "-shm"):
        store.path.with_name(store.path.name + tail).unlink(missing_ok=True)
    restored = KnowledgeStore(small.data_dir)
    assert state(restored) == before
    assert restored.raw_document(doc["id"])["content"] == ""


def test_restore_steps_work_with_a_stale_wal_next_to_the_database(small, store, capsys):
    legacy_md(store, small)
    before = state(store)
    assert run([], small) == 0
    output = capsys.readouterr().out
    hint = next(line for line in output.splitlines() if line.startswith("恢复方法："))
    assert "knowledge.sqlite3-wal" in hint and "knowledge.sqlite3-shm" in hint
    assert str(store.path) in hint and "账号" in hint
    backup = next((small.data_dir / "backups").iterdir())
    # A server killed after the rebuild leaves its WAL behind; keep a copy of one.
    reader = sqlite3.connect(store.path)
    reader.execute("SELECT COUNT(*) FROM chunks").fetchone()
    add(store, small, "later.md", "# 之后\n\n重建之后上传的文档。")
    wal = store.path.with_name(store.path.name + "-wal")
    shm = store.path.with_name(store.path.name + "-shm")
    stale = (wal.read_bytes(), shm.read_bytes())
    assert len(stale[0]) > 0
    reader.close()

    shutil.copyfile(backup, store.path)
    wal.write_bytes(stale[0])
    shm.write_bytes(stale[1])
    # Replacing the file alone is not a restore: SQLite replays the stale WAL over it.
    with closing(sqlite3.connect(store.path)) as conn:
        names = {row[0] for row in conn.execute("SELECT name FROM documents")}
    assert "later.md" in names

    shutil.copyfile(backup, store.path)
    wal.write_bytes(stale[0])
    shm.write_bytes(stale[1])
    wal.unlink()
    shm.unlink()
    restored = KnowledgeStore(small.data_dir)
    assert state(restored) == before


@pytest.mark.parametrize("stage", ["_copy_database", "_verify_backup"])
def test_interrupted_backup_leaves_no_file_and_no_change(small, store, monkeypatch, stage):
    legacy_md(store, small)
    before = state(store)
    original = getattr(store_module, stage)

    def interrupted(*args):
        if stage == "_copy_database":
            original(*args)
        assert list((small.data_dir / "backups").glob("*.partial"))
        raise KeyboardInterrupt

    monkeypatch.setattr(store_module, stage, interrupted)

    with pytest.raises(KeyboardInterrupt):
        reindex_all(store, small)

    assert list((small.data_dir / "backups").iterdir()) == []
    assert state(store) == before


def test_backup_that_cannot_be_made_stops_the_run(small, store, monkeypatch):
    legacy_md(store, small)
    before = state(store)

    def broken(source, target):
        raise sqlite3.OperationalError("disk full")

    monkeypatch.setattr(store_module, "_copy_database", broken)

    with pytest.raises(DocumentError, match="备份未能创建或校验失败"):
        reindex_all(store, small)

    assert state(store) == before
    assert list((small.data_dir / "backups").iterdir()) == []


def test_backup_with_the_wrong_number_of_documents_is_rejected(small, store):
    legacy_md(store, small)

    with pytest.raises(DocumentError, match="备份未能创建或校验失败"):
        store.backup(expected_documents=2)

    assert list((small.data_dir / "backups").iterdir()) == []
    with pytest.raises(DocumentError):
        KnowledgeStore(small.data_dir.parent / "empty").backup()


def test_two_backups_in_the_same_second_get_different_names(small, store, monkeypatch):
    legacy_md(store, small)

    class Frozen(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 1, 2, 3, 4, 5, tzinfo=tz)

    monkeypatch.setattr(store_module, "datetime", Frozen)

    first = reindex_all(store, small)["backup"].path
    add(store, small, "broken.md", "# 待重建\n\n正文。")
    forget_source(store)
    second = reindex_all(store, small)["backup"].path
    third = store.backup().path

    assert first.name == "knowledge-20260102-030405.sqlite3"
    assert second.name == "knowledge-20260102-030405-2.sqlite3"
    assert third.name == "knowledge-20260102-030405-3.sqlite3"
    assert sorted(p.name for p in first.parent.iterdir()) == sorted(
        [first.name, second.name, third.name]
    )


# ---- databases from older versions ---------------------------------------------


def oldest_database(path, settings):
    """A file as the first schema wrote it: no metadata, content, terms or section."""
    pdf = parse_document("old.pdf", make_pdf(PDF_PAGES), settings)
    rows = [
        ("a" * 32, "legacy.md", "Legacy Doc", "md", [(LEGACY_MD, None)]),
        ("b" * 32, "notes.txt", "notes", "txt", [("第一段文字。", None), ("第二段文字。", None)]),
        ("c" * 32, "old.pdf", "old", "pdf", [(c["text"], c["page"]) for c in pdf.chunks]),
    ]
    conn = sqlite3.connect(path)
    conn.executescript(
        """CREATE TABLE documents (id TEXT PRIMARY KEY, digest TEXT NOT NULL UNIQUE,
               name TEXT NOT NULL, title TEXT NOT NULL, type TEXT NOT NULL, size INTEGER NOT NULL,
               created_at TEXT NOT NULL, is_sample INTEGER NOT NULL DEFAULT 0);
           CREATE TABLE chunks (id TEXT PRIMARY KEY,
               document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
               position INTEGER NOT NULL, text TEXT NOT NULL, page INTEGER,
               UNIQUE(document_id, position));
           CREATE TABLE embeddings (chunk_id TEXT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
               fingerprint TEXT NOT NULL, vector TEXT NOT NULL, PRIMARY KEY(chunk_id, fingerprint));"""
    )
    for number, (doc_id, name, title, kind, chunks) in enumerate(rows):
        conn.execute(
            "INSERT INTO documents VALUES (?,?,?,?,?,?,?,0)",
            (
                doc_id,
                hashlib.sha256(name.encode()).hexdigest(),
                name,
                title,
                kind,
                10,
                f"2025-01-0{number + 1}T00:00:00+00:00",
            ),
        )
        for position, (text, page) in enumerate(chunks):
            chunk_id = uuid.uuid4().hex
            conn.execute(
                "INSERT INTO chunks VALUES (?,?,?,?,?)", (chunk_id, doc_id, position, text, page)
            )
            conn.execute(
                "INSERT INTO embeddings VALUES (?,?,?)", (chunk_id, FINGERPRINT, "[1.0, 0.0]")
            )
    conn.commit()
    conn.close()
    return pdf


def test_oldest_schema_is_migrated_additively_then_rebuilt_and_stable(small):
    small.data_dir.mkdir(parents=True)
    path = small.data_dir / "knowledge.sqlite3"
    pdf = oldest_database(path, small)
    with closing(sqlite3.connect(path)) as conn:
        raw = {
            table: conn.execute(f"SELECT * FROM {table} ORDER BY 1, 2").fetchall()
            for table in ("documents", "chunks", "embeddings")
        }

    KnowledgeStore(small.data_dir)
    store = KnowledgeStore(small.data_dir)
    width = {"documents": 8, "chunks": 5, "embeddings": 3}
    with closing(sqlite3.connect(path)) as conn:
        for table, rows in raw.items():
            now = conn.execute(f"SELECT * FROM {table} ORDER BY 1, 2").fetchall()
            assert [row[: width[table]] for row in now] == rows
        columns = [row[1] for row in conn.execute("PRAGMA table_info(documents)")]
        assert conn.execute("SELECT COUNT(*) FROM document_sources").fetchone()[0] == 0
    assert columns[-2:] == ["metadata", "content"] and len(columns) == 10
    old_pdf_chunks = {c["text"]: c["id"] for c in store.chunks(["c" * 32])}

    result = reindex_all(store, small)

    assert (result["changed"], result["untouched"]) == (3, 0)
    assert {doc["origin"] for doc in result["documents"]} == {"reconstructed"}
    assert store.raw_document("a" * 32)["metadata"] == LEGACY_META
    after_pdf = store.chunks(["c" * 32])
    assert [(c["page"], c["text"]) for c in after_pdf] == [
        (c["page"], c["text"]) for c in pdf.chunks
    ]
    assert all(old_pdf_chunks[c["text"]] == c["id"] for c in after_pdf)
    assert {c["id"] for c in after_pdf} <= vector_ids(store)
    settled = state(store)
    assert reindex_all(store, small)["reindexed"] == 0
    assert reindex_all(KnowledgeStore(small.data_dir), small, force=True)["reindexed"] == 0
    assert state(store) == settled
    assert len(list((small.data_dir / "backups").iterdir())) == 1


def test_schema_change_is_only_a_new_table_older_code_can_ignore(small, store):
    legacy_md(store, small)
    reindex_all(store, small)
    with store.connect() as conn:
        tables = {
            name: [row[1] for row in conn.execute(f"PRAGMA table_info({name})")]
            for name in ("documents", "chunks", "embeddings", "document_sources")
        }
        # The statement every earlier version uses to add a document.
        conn.execute(
            "INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?,?)",
            ("f" * 32, "digest", "n.md", "n", "md", 1, "2026-01-01T00:00:00+00:00", 0, "{}", "x"),
        )
    assert tables == {
        "documents": [
            "id",
            "digest",
            "name",
            "title",
            "type",
            "size",
            "created_at",
            "is_sample",
            "metadata",
            "content",
        ],
        "chunks": ["id", "document_id", "position", "text", "page", "terms", "section"],
        "embeddings": ["chunk_id", "fingerprint", "vector"],
        "document_sources": ["document_id", "origin", "content_sha256", "pages", "updated_at"],
    }
    assert store.text_origin("f" * 32) == "legacy"


# ---- command line --------------------------------------------------------------


def test_cli_previews_applies_and_then_has_nothing_to_do(small, store, capsys, tmp_path):
    legacy_md(store, small)
    before = state(store)

    assert run(["--dry-run"], small) == 0
    preview = capsys.readouterr().out
    assert "预览，未写入" in preview and "更新 1 篇，无变化 0 篇，未处理 0 篇" in preview
    assert "legacy.md: 已更新 | 由旧片段拼接（有损：换行与分隔为推测）" in preview
    assert f"拼接：原有片段共 {len(LEGACY_MD)} 字 → 拼接后全文 {len(LEGACY_BODY)} 字" in preview
    assert "exam_weight=20%" in preview and "内置示例" in preview
    assert "备份：" not in preview
    assert state(store) == before and not (small.data_dir / "backups").exists()

    assert run([], small) == 0
    applied = capsys.readouterr().out
    assert "更新 1 篇" in applied and "预览" not in applied
    assert "备份：" in applied and "已校验：1 篇文档 / 1 个片段 / 0 条向量" in applied
    assert "恢复方法：" in applied and "重新向量化" in applied
    settled = state(store)

    for arguments in ([], ["--force"]):
        assert run(arguments, small) == 0
        idle = capsys.readouterr().out
        assert "更新 0 篇，无变化 1 篇，未处理 0 篇" in idle
        assert "备份：" not in idle and "legacy.md" not in idle
    assert state(store) == settled
    assert len(list((small.data_dir / "backups").iterdir())) == 1

    assert run(["--originals", str(tmp_path / "missing")], small) == 1
    assert "原件目录不存在" in capsys.readouterr().err


def test_cli_rebuilds_from_originals_and_names_the_directories(small, store, capsys, tmp_path):
    legacy_md(store, small)
    folder = tmp_path / "originals"
    folder.mkdir()
    (folder / "anything.md").write_text(LEGACY_MD, encoding="utf-8")

    assert run(["--originals", str(folder)], small) == 0

    output = capsys.readouterr().out
    assert str(folder) in output and f"{small.sample_dir}（内置示例）" in output
    assert "legacy.md: 已更新 | 提取的全文（无损）" in output and "已按原件重建" in output
    assert store.text_origin(store.list_documents()[0]["id"]) == "extracted"


def test_cli_reports_a_failed_run_without_a_traceback(small, store, capsys, monkeypatch):
    legacy_md(store, small)
    before = state(store)

    def broken(source, target):
        raise OSError("no space left")

    monkeypatch.setattr(store_module, "_copy_database", broken)

    assert run([], small) == 1
    assert "操作未完成：备份未能创建或校验失败，本次未做任何修改" in capsys.readouterr().err
    assert state(store) == before


# ---- API -----------------------------------------------------------------------


def test_api_reports_where_the_text_came_from(client, settings):
    uploaded = client.post(
        "/api/documents", files={"file": ("legacy.md", LEGACY_MD.encode(), "text/plain")}
    ).json()["document"]
    assert "text_origin" not in uploaded
    detail = client.get(f"/api/documents/{uploaded['id']}").json()
    assert detail["document"]["text_origin"] == "extracted"
    listed = client.get("/api/documents").json()["documents"]
    assert set(listed[0]) == set(uploaded) and "text_origin" not in listed[0]

    store = KnowledgeStore(settings.data_dir)
    forget_source(store)
    assert (
        client.get(f"/api/documents/{uploaded['id']}").json()["document"]["text_origin"] == "legacy"
    )

    legacy_rows(store, uploaded["id"], [LEGACY_MD])
    reindex_all(store, settings)
    detail = client.get(f"/api/documents/{uploaded['id']}").json()
    assert detail["document"]["text_origin"] == "reconstructed"
    assert detail["document"]["metadata"] == LEGACY_META

    with store.connect() as conn:
        conn.execute("UPDATE documents SET content='changed behind the record'")
    assert (
        client.get(f"/api/documents/{uploaded['id']}").json()["document"]["text_origin"] == "legacy"
    )


def test_a_member_can_read_the_text_origin(settings):
    team = settings.model_copy(update={"auth_required": True})
    store = KnowledgeStore(team.data_dir)
    AuthStore(store).create_user("bob", "correct horse 1", "member")
    doc = add(store, team, "note.md", "# 资料\n\n正文。")
    with TestClient(create_app(team)) as client:
        assert client.get(f"/api/documents/{doc['id']}").status_code == 401
        client.post("/api/auth/login", json={"username": "bob", "password": "correct horse 1"})
        detail = client.get(f"/api/documents/{doc['id']}").json()
        assert detail["document"]["text_origin"] == "extracted"
        assert all(
            "text_origin" not in item for item in client.get("/api/documents").json()["documents"]
        )


def test_backup_directory_is_not_world_readable_even_with_a_loose_umask(small, store):
    legacy_md(store, small)
    previous = os.umask(0)
    try:
        info = reindex_all(store, small)["backup"]
    finally:
        os.umask(previous)
    assert stat.S_IMODE(info.path.stat().st_mode) == 0o600
    assert stat.S_IMODE(info.path.parent.stat().st_mode) == 0o700


# ---- findings of the independent review -------------------------------------------


@pytest.mark.parametrize(
    "name,chunk,content",
    [
        ("stale.txt", "THIS TEXT EXISTS ONLY IN A CHUNK", "completely different stored content\n"),
        (
            "stale.md",
            "# X\n\nTHIS TEXT EXISTS ONLY IN A CHUNK",
            "# X\n\ncompletely different stored content\n",
        ),
    ],
)
def test_chunk_text_missing_from_the_stored_text_is_never_dropped(
    small, store, name, chunk, content
):
    doc = add(store, small, name, "placeholder for " + name)
    legacy_rows(store, doc["id"], [chunk], content=content)
    cache_all(store)
    before = state(store)

    for _ in range(2):
        summary = reindex_all(store, small)["documents"][0]
        assert summary["status"] == "untouched"
        assert any("THIS TEXT EXISTS ONLY IN A CHUNK" in note for note in summary["notes"])
        assert state(store) == before
    assert not (small.data_dir / "backups").exists()


def test_chunk_changed_behind_a_valid_record_is_not_dropped_either(small, store):
    doc = add(store, small, "handbook.md", HANDBOOK)
    with store.connect() as conn:
        conn.execute("UPDATE chunks SET text='只存在于片段里的一句话' WHERE position=1")
    before = state(store)

    summary = reindex_all(store, small)["documents"][0]

    assert summary["status"] == "untouched"
    assert any("只存在于片段里的一句话" in note for note in summary["notes"])
    assert state(store) == before
    assert store.text_origin(doc["id"]) == "extracted"


def test_uncovered_chunk_note_quotes_only_the_start_of_the_text(small, store):
    doc = add(store, small, "long.txt", "placeholder")
    legacy_rows(store, doc["id"], ["孤立的片段\n第二行" + "很长" * 200], content="别的内容\n")

    (note,) = reindex_all(store, small)["documents"][0]["notes"]

    assert "孤立的片段 第二行" in note and len(note) < 160


def test_deeply_nested_front_matter_is_kept_as_text_not_a_crash(client):
    block = "k: " + "[" * 400
    assert parse_front_matter(block) is None
    text = f"---\n{block}\n---\n# 标题\n\n正文。"

    response = client.post(
        "/api/documents", files={"file": ("deep.md", text.encode(), "text/plain")}
    )

    assert response.status_code == 200
    detail = client.get(f"/api/documents/{response.json()['document']['id']}").json()
    assert detail["document"]["metadata"] == {}
    assert detail["chunks"][0]["text"].startswith("---\nk: [[[")


def test_leftover_block_the_parser_cannot_even_read_does_not_abort_the_run(small, store, capsys):
    good = legacy_md(store, small)
    deep = "---\nk: " + "[" * 400 + "\n---\n"
    bad = leftover(store, small, deep, {}, name="deep.md")
    bad_rows = [row for row in state(store)["chunks"] if row[1] == bad["id"]]

    assert run([], small) == 1

    output = capsys.readouterr()
    assert "更新 1 篇，无变化 0 篇，未处理 1 篇" in output.out
    assert "有 1 篇文档未处理：deep.md" in output.err
    assert store.raw_document(good["id"])["metadata"] == LEGACY_META
    assert [row for row in state(store)["chunks"] if row[1] == bad["id"]] == bad_rows
    assert store.raw_document(bad["id"])["content"].startswith("---\nk: [[[")


def test_an_unexpected_error_while_planning_one_document_spares_the_rest(
    small, store, capsys, monkeypatch
):
    good = legacy_md(store, small)
    bad = add(store, small, "bad.md", "# 坏文档\n\nTRIGGER 正文。")
    forget_source(store, bad["id"])
    original = reindex_module.chunk_segments

    def exploding(kind, segments, settings):
        if any("TRIGGER" in text for _, text in segments):
            raise RuntimeError("secret detail from inside")
        return original(kind, segments, settings)

    monkeypatch.setattr(reindex_module, "chunk_segments", exploding)

    for arguments in (["--dry-run"], []):
        assert run(arguments, small) == 1
        output = capsys.readouterr()
        assert "bad.md: 未处理" in output.out and "RuntimeError" in output.out
        assert "secret detail" not in output.out + output.err
    assert store.raw_document(good["id"])["metadata"] == LEGACY_META
    assert source_row(store, bad["id"]) is None
    assert [chunk["text"] for chunk in store.chunks([bad["id"]])] == ["# 坏文档\n\nTRIGGER 正文。"]


@pytest.mark.parametrize("closing_line", ["---\n", "---suffix line\n"])
def test_block_equal_to_the_metadata_that_the_chunks_contain_is_not_deleted(
    small, store, tmp_path, closing_line
):
    # A file with two identical front matter blocks: the second one is body text.
    body = "---\ntitle: A\n" + closing_line + "body text here\n"
    original = "---\ntitle: A\n---\n" + body
    doc = add(store, small, "twice.md", original)
    assert store.raw_document(doc["id"])["content"] == body
    forget_source(store)
    cache_all(store)
    before = state(store)

    for _ in range(2):
        summary = reindex_all(store, small)["documents"][0]
        assert summary["status"] == "untouched"
        assert any("可能是正文" in note and "--originals" in note for note in summary["notes"])
        assert state(store) == before

    (tmp_path / "originals").mkdir()
    (tmp_path / "originals" / "the file.md").write_text(original, encoding="utf-8")
    resolved = reindex_all(store, small, originals=find_originals([tmp_path / "originals"], small))[
        "documents"
    ][0]

    after = state(store)
    assert (resolved["status"], resolved["origin"]) == ("changed", "extracted")
    assert store.raw_document(doc["id"])["content"] == body
    assert after["chunks"] == before["chunks"] and after["embeddings"] == before["embeddings"]


@pytest.mark.parametrize(
    "front,metadata",
    [
        (FRONT, LEGACY_META),
        ("---\n---\n", {}),
        ("---\n_private: 1\n---\n", {"_private": 1}),
    ],
)
def test_front_matter_moved_out_of_stitched_text_is_always_reported(small, store, front, metadata):
    doc = legacy_md(store, small, text=front + LEGACY_BODY)

    summary = reindex_all(store, small)["documents"][0]

    assert summary["metadata"] == metadata
    assert any(f"front matter（{len(front)} 字）已移入元数据" in note for note in summary["notes"])
    assert store.raw_document(doc["id"])["content"] == LEGACY_BODY


def test_removed_heading_path_lines_are_shown_so_a_wrong_guess_can_be_seen(small, store):
    doc = add(store, small, "guess.md", "placeholder")
    legacy_rows(
        store,
        doc["id"],
        ["# 概述\n\n本章介绍背景。", "概述\n\n这一行“概述”是正文里的独立段落，不是标题路径。"],
    )

    summary = reindex_all(store, small, dry_run=True)["documents"][0]

    assert any("已去掉 1 个" in note and "“概述”" in note for note in summary["notes"])


def test_removed_heading_path_lines_are_listed_but_bounded():
    chunks = []
    for number in range(8):
        title = f"第{number}节" + "很长的标题" * 30
        chunks.append({"index": 2 * number, "text": f"## {title}\n\n正文。", "section": ""})
        chunks.append({"index": 2 * number + 1, "text": f"手册 › {title}\n\n续。", "section": ""})

    stripped, lines = strip_heading_paths(chunks)
    note = reindex_module._heading_path_note(lines)

    assert len(lines) == 8 and lines[0].startswith("手册 › 第0节")
    assert [chunk["text"] for chunk in stripped][1::2] == ["续。"] * 8
    assert "已去掉 8 个" in note and "第0节" in note and "第7节" not in note
    assert "另有 3 种未列出" in note and len(note) < 500
    assert reindex_module._heading_path_note(["A › B"] * 4 + ["C"]).count("A › B") == 1
    assert "“A › B”（4 处）、“C”；" in reindex_module._heading_path_note(["A › B"] * 4 + ["C"])


def test_backup_is_removed_when_the_write_after_it_fails(small, store, capsys, monkeypatch):
    legacy_md(store, small)
    before = state(store)

    def failing(conn, *args):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(KnowledgeStore, "_write_source", staticmethod(failing))

    assert run([], small) == 1

    error = capsys.readouterr().err
    assert "操作未完成" in error and "备份已删除" in error and "disk I/O error" in error
    assert state(store) == before
    assert list((small.data_dir / "backups").iterdir()) == []


def test_stale_partial_backups_are_cleaned_up_and_finished_ones_kept(small, store):
    legacy_md(store, small)
    folder = small.data_dir / "backups"
    folder.mkdir(mode=0o700)
    for name in (
        "knowledge-20250101-000000.sqlite3.partial",
        "knowledge-20250101-000000.sqlite3.partial-journal",
    ):
        (folder / name).write_bytes(b"left by a killed run")
    finished = folder / "knowledge-20250101-000000.sqlite3"
    finished.write_bytes(b"an earlier backup")

    info = reindex_all(store, small)["backup"]

    assert sorted(path.name for path in folder.iterdir()) == sorted([finished.name, info.path.name])
    assert finished.read_bytes() == b"an earlier backup"


def test_backup_directory_entry_is_flushed_to_disk(small, store, monkeypatch):
    legacy_md(store, small)
    synced = []
    monkeypatch.setattr(store_module, "_sync_directory", synced.append)

    info = reindex_all(store, small)["backup"]

    assert synced == [info.path.parent]


def test_cli_dry_run_leaves_a_database_from_before_the_upgrade_byte_identical(small, capsys):
    small.data_dir.mkdir(parents=True)
    path = small.data_dir / "knowledge.sqlite3"
    oldest_database(path, small)
    raw = path.read_bytes()

    assert run(["--dry-run"], small) == 0

    preview = capsys.readouterr().out
    assert "预览，未写入" in preview and "更新 3 篇，无变化 0 篇，未处理 0 篇" in preview
    assert path.read_bytes() == raw
    assert [item.name for item in small.data_dir.iterdir()] == ["knowledge.sqlite3"]

    assert run([], small) == 0
    applied = capsys.readouterr().out
    # The preview was computed on a copy that went through the same start-up migration.
    assert [line for line in preview.splitlines() if line.startswith("  ")] == [
        line for line in applied.splitlines() if line.startswith("  ")
    ]


def test_cli_dry_run_without_a_database_creates_nothing(small, capsys):
    assert run(["--dry-run"], small) == 1
    assert "资料库不存在" in capsys.readouterr().err
    assert not small.data_dir.exists()


def test_rebuild_that_changes_chunks_or_metadata_bumps_the_index_version_once(small, store):
    legacy_md(store, small)
    version = store.index_version()
    reindex_all(store, small)
    assert store.index_version() == version + 1

    leftover(store, small, FRONT, {})  # metadata moves out of the content; chunks stay
    version = store.index_version()
    summary = by_name(reindex_all(store, small))["left.md"]
    assert (summary["added"], summary["removed"]) == (0, 0) and summary["metadata"] == LEGACY_META
    assert store.index_version() == version + 1


def test_a_running_retriever_sees_the_rebuilt_chunks(small, store):
    doc = legacy_md(store, small)
    retriever = Retriever(store, small)

    async def search():
        return {item["id"] for item in await retriever.search("old chunk text", top_k=8)}

    before = asyncio.run(search())
    reindex_all(store, small)
    after = asyncio.run(search())

    assert before and after and not before & after
    assert after <= {chunk["id"] for chunk in store.chunks([doc["id"]])}


def test_kept_chunks_get_their_page_numbers_back(small, store):
    doc = add(store, small, "three.pdf", make_pdf(SMALL_PDF))
    cache_all(store)
    ids = [chunk["id"] for chunk in store.chunks([doc["id"]])]
    with store.connect() as conn:
        conn.execute("UPDATE chunks SET page=NULL")

    summary = reindex_all(store, small)["documents"][0]

    chunks = store.chunks([doc["id"]])
    assert (summary["status"], summary["kept"], summary["added"]) == ("changed", 3, 0)
    assert [(chunk["id"], chunk["page"]) for chunk in chunks] == list(
        zip(ids, [1, 2, 3], strict=True)
    )
    assert vector_ids(store) == set(ids)


def test_page_span_is_widened_when_only_that_reproduces_the_stored_chunks(small, store):
    # The page text starts with a blank line; chunking it without that line cuts elsewhere.
    lines = [f"row {i} " + "word " * 8 + "end" for i in range(4)]
    data = make_pdf([[" ", *lines], ["tail page"]])
    doc = add(store, small, "padded.pdf", data)
    parsed = parse_document("padded.pdf", data, small)
    trimmed = locate_pages(parsed.content, parsed.chunks)
    rechunked = [
        text
        for _, start, end in trimmed
        for _, text in chunk_plain(parsed.content[start:end], small)
    ]
    assert rechunked != [chunk["text"] for chunk in parsed.chunks]  # the case that needs widening
    forget_source(store)
    cache_all(store)
    before = state(store)

    summary = reindex_all(store, small)["documents"][0]

    after = state(store)
    assert (summary["status"], summary["added"], summary["removed"]) == ("changed", 0, 0)
    assert after["chunks"] == before["chunks"] and after["embeddings"] == before["embeddings"]
    assert source_row(store, doc["id"])[1][0][:2] == (1, 0)


def test_backup_that_fails_the_integrity_check_is_rejected(small, store, monkeypatch):
    legacy_md(store, small)
    before = state(store)
    original = store_module._copy_database
    readable = []

    def corrupting(source, target):
        original(source, target)
        # Two b-trees sharing one root page: every table still reads, the file is not sound.
        with closing(sqlite3.connect(target)) as copy:
            copy.executescript(
                """CREATE TABLE extra(a); CREATE INDEX extra_a ON extra(a);
                   INSERT INTO extra VALUES (1), (2); PRAGMA writable_schema=ON;
                   UPDATE sqlite_master SET rootpage=(SELECT rootpage FROM sqlite_master
                       WHERE name='extra') WHERE name='extra_a';"""
            )
        with closing(sqlite3.connect(target)) as copy:
            readable.extend(
                copy.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                for table in ("documents", "chunks", "embeddings")
            )

    monkeypatch.setattr(store_module, "_copy_database", corrupting)

    with pytest.raises(DocumentError, match="备份未能创建或校验失败"):
        reindex_all(store, small)

    assert readable == [1, 1, 0]  # the counts alone would have accepted this copy
    assert state(store) == before
    assert list((small.data_dir / "backups").iterdir()) == []


def test_interrupt_during_the_write_also_removes_the_backup(small, store, monkeypatch):
    legacy_md(store, small)
    before = state(store)

    def interrupted(conn, *args):
        assert len(list((small.data_dir / "backups").iterdir())) == 1  # taken before writing
        raise KeyboardInterrupt

    monkeypatch.setattr(KnowledgeStore, "_write_source", staticmethod(interrupted))

    with pytest.raises(KeyboardInterrupt) as raised:
        reindex_all(store, small)

    assert any("backup of this run was removed" in note for note in raised.value.__notes__)
    assert state(store) == before
    assert list((small.data_dir / "backups").iterdir()) == []


def test_block_equal_to_the_metadata_with_no_chunks_to_judge_by_is_left_alone(small, store):
    doc = add(store, small, "orphan.md", "placeholder")
    legacy_rows(
        store, doc["id"], [], content="---\ntitle: A\n---\n# H\n\nbody\n", metadata={"title": "A"}
    )
    before = state(store)

    summary = reindex_all(store, small)["documents"][0]

    assert summary["status"] == "untouched"
    assert any("无法判断" in note for note in summary["notes"])
    assert state(store) == before


def test_untouched_document_does_not_report_changes_that_were_not_made(small, store):
    # A leftover whose block would be removed, but one chunk has words the text lacks.
    doc = add(store, small, "mixed.md", "placeholder")
    body = "# H\n\nbody text\n"
    legacy_rows(
        store,
        doc["id"],
        ["# H\n\nbody text", "ONLY HERE"],
        content="---\ntitle: A\n---\n" + body,
        metadata={"title": "A"},
    )
    before = state(store)

    summary = reindex_all(store, small)["documents"][0]

    assert summary["status"] == "untouched" and len(summary["notes"]) == 1
    assert "ONLY HERE" in summary["notes"][0] and "已移除" not in summary["notes"][0]
    assert state(store) == before
