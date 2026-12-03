"""Front matter is parsed as real YAML, and Markdown chunks quote only real source text."""

import asyncio

import pytest

from app.config import PROJECT_ROOT, Settings
from app.engine import RunEvidence, evidence_json
from app.ingest import (
    MAX_FRONT_MATTER_CHARS,
    chunk_markdown,
    extract_front_matter,
    markdown_headings,
    parse_document,
    split_markdown_sections,
)
from app.reindex import reindex_document
from app.retrieval import Retriever
from app.store import KnowledgeStore


def make_settings(tmp_path, **overrides):
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "kb",
        sample_dir=PROJECT_ROOT / "sample_docs",
        seed_samples=False,
        embedding_provider="none",
        default_retrieval="bm25",
        **overrides,
    )


# ---- Front matter (handoff issue 3) ---------------------------------------


def test_nested_lists_dates_and_booleans_keep_their_yaml_meaning():
    meta, body = extract_front_matter(
        "---\n"
        "owner:\n  team: 财务部\n  contact: finance@example.com\n"
        "tags: [报销, 差旅]\n"
        "effective: 2026-01-01\n"
        "draft: false\n"
        "version: 3\n"
        "summary: |\n  第一行\n  第二行\n"
        'quoted: "15%"\n'
        "---\n# 报销制度\n"
    )
    assert meta == {
        "owner": {"team": "财务部", "contact": "finance@example.com"},
        "tags": ["报销", "差旅"],
        "effective": "2026-01-01",
        "draft": False,
        "version": 3,
        "summary": "第一行\n第二行\n",
        "quoted": "15%",
    }
    assert body == "# 报销制度\n"


def test_closing_marker_must_be_a_whole_line():
    text = "---\ntitle: x\n---suffix\nstill body\n"
    assert extract_front_matter(text) == ({}, text)


def test_body_leading_blank_lines_and_spaces_are_kept():
    meta, body = extract_front_matter("---\na: 1\n---\n\n\n    indented code\n")
    assert meta == {"a": 1}
    assert body == "\n\n    indented code\n"


def test_windows_line_endings_and_closing_line_at_end_of_file():
    assert extract_front_matter("---\r\nkey: value\r\n---\r\nbody") == ({"key": "value"}, "body")
    assert extract_front_matter("---\nkey: value\n---") == ({"key": "value"}, "")


def test_empty_front_matter_is_removed():
    assert extract_front_matter("---\n---\n# Title\n") == ({}, "# Title\n")


@pytest.mark.parametrize(
    "text",
    [
        "---\nThis document starts with a rule.\n---\nMore text.\n",  # not a mapping
        "---\n- just\n- a list\n---\nbody\n",  # a list, not a mapping
        "---\nkey: [unclosed\n---\nbody\n",  # invalid YAML
        "---\nbase: &a [x, x]\ncopy: *a\n---\nbody\n",  # aliases refused
    ],
)
def test_anything_that_is_not_a_yaml_mapping_stays_as_content(text):
    assert extract_front_matter(text) == ({}, text)


def test_oversized_front_matter_stays_as_content():
    text = "---\nnote: " + "x" * MAX_FRONT_MATTER_CHARS + "\n---\nbody\n"
    assert extract_front_matter(text) == ({}, text)


@pytest.mark.parametrize(
    "number",
    [
        "9" * 4301,  # one digit past Python's limit for int <-> decimal text
        "-" + "9" * 5000,
        "0x" + "F" * 5000,  # built without error, but cannot be written as JSON
        "0b" + "1" * 15000,
    ],
)
def test_front_matter_with_an_unstorable_integer_stays_as_content(number):
    text = f"---\nweight: {number}\n---\nbody\n"
    assert extract_front_matter(text) == ({}, text)
    nested = f"---\ntags: [a, {{deep: {number}}}]\n---\nbody\n"
    assert extract_front_matter(nested) == ({}, nested)


def test_upload_with_a_huge_integer_in_front_matter_is_not_a_server_error(client):
    for name, number in (("dec.md", "9" * 5000), ("hex.md", "0x" + "F" * 5000)):
        text = f"---\nweight: {number}\n---\n# {name}\n\n正文 {name}。"
        response = client.post(
            "/api/documents", files={"file": (name, text.encode(), "text/plain")}
        )
        assert response.status_code == 200, name
        assert response.json()["document"]["metadata"] == {}
    # The largest integer that still fits is kept as a number and survives the listing.
    text = "---\nweight: " + "9" * 4300 + "\n---\n# 大数\n\n正文。"
    response = client.post(
        "/api/documents", files={"file": ("big.md", text.encode(), "text/plain")}
    )
    assert response.json()["document"]["metadata"] == {"weight": int("9" * 4300)}
    assert len(client.get("/api/documents").json()["documents"]) == 3


def test_alias_bomb_is_neither_expanded_nor_stored(tmp_path):
    bomb = "---\na: &a [x, x, x, x, x, x, x, x, x]\n"
    for level in "bcdefghij":
        previous = chr(ord(level) - 1)
        bomb += f"{level}: &{level} [*{previous}, *{previous}, *{previous}, *{previous}]\n"
    bomb += "---\n# 正文\n"
    document = parse_document("bomb.md", bomb.encode(), make_settings(tmp_path))
    assert document.metadata == {}


def test_metadata_with_dates_is_stored_as_json(tmp_path):
    settings = make_settings(tmp_path)
    store = KnowledgeStore(settings.data_dir)
    text = "---\neffective: 2026-03-01\nreviewers: [a, b]\n---\n# 制度\n\n正文。"
    stored, _ = store.add_document(parse_document("p.md", text.encode(), settings))
    assert stored["metadata"] == {"effective": "2026-03-01", "reviewers": ["a", "b"]}


# ---- Markdown structure (handoff issue 4) ----------------------------------


FENCED = """# 部署手册

## 安装

```bash
# 这只是 shell 注释，不是标题
pip install zhiyu
```

~~~~python
## 也不是标题
~~~
# 三个波浪号关不住四个波浪号的代码块
~~~~

## 配置

设置环境变量。
"""


def test_headings_inside_fenced_code_do_not_start_sections():
    titles = [title for _, _, title in markdown_headings(FENCED)]
    assert titles == ["部署手册", "安装", "配置"]
    paths = [path for path, _ in split_markdown_sections(FENCED)]
    assert paths == ["部署手册", "部署手册 › 安装", "部署手册 › 配置"]
    install = split_markdown_sections(FENCED)[1][1]
    assert "pip install zhiyu" in install and "三个波浪号" in install


def test_document_title_ignores_comments_in_code(tmp_path):
    text = "```bash\n# install first\n```\n\n# 真正的标题\n\n正文。"
    assert parse_document("a.md", text.encode(), make_settings(tmp_path)).title == "真正的标题"


def test_heading_rules_follow_markdown():
    text = "#\nnot a heading\n#NoSpace\n    # indented code\n## Closed ##\n### C#\n"
    assert [(level, title) for _, level, title in markdown_headings(text)] == [
        (2, "Closed"),
        (3, "C#"),
    ]


def test_every_chunk_is_a_verbatim_excerpt_within_the_size_limit(tmp_path):
    settings = make_settings(tmp_path, chunk_size=200, chunk_overlap=40)
    long_path = "一个非常非常长的章节标题，用来测试标题路径不会挤占片段长度" * 2
    text = "# 总则\n\n## 第一章\n\n### " + long_path + "\n\n" + "条款内容需要逐条执行。" * 60
    chunks = chunk_markdown(text, settings)
    assert len(chunks) > 2
    for section, piece in chunks:
        assert piece in text  # quoted evidence is always real source text
        assert len(section) + (2 if section else 0) + len(piece) <= settings.chunk_size
        assert len(section) <= settings.chunk_size // 4
    continuation = [section for section, _ in chunks if section]
    assert continuation and all(section.startswith("…") for section in continuation)
    assert all(section.endswith(long_path[-10:]) for section in continuation)


def test_section_is_stored_searched_and_shown_apart_from_the_quote(tmp_path):
    settings = make_settings(tmp_path, chunk_size=200, chunk_overlap=20, rerank_provider="none")
    store = KnowledgeStore(settings.data_dir)
    text = "# 员工手册\n\n## 差旅报销\n\n" + "住宿标准按城市分级执行。" * 40
    document, _ = store.add_document(parse_document("handbook.md", text.encode(), settings))
    chunks = store.chunks([document["id"]])
    continuation = [chunk for chunk in chunks if chunk["section"]]
    assert continuation and all(chunk["section"] == "员工手册 › 差旅报销" for chunk in continuation)
    assert all("差旅报销" not in chunk["text"] for chunk in continuation)

    # The heading word only appears in the section, yet BM25 still finds those chunks.
    results = asyncio.run(Retriever(store, settings).search("差旅报销", top_k=8))
    assert {item["id"] for item in continuation} <= {item["id"] for item in results}

    evidence = RunEvidence()
    sources = evidence.register(results)
    sourced = next(source for source in sources if source.section)
    assert sourced.section == "员工手册 › 差旅报销"
    assert '"section": "员工手册 › 差旅报销"' in evidence_json(sources)


def test_reindex_keeps_sections_apart_from_text(tmp_path):
    settings = make_settings(tmp_path, chunk_size=200, chunk_overlap=20)
    store = KnowledgeStore(settings.data_dir)
    text = "# 手册\n\n## 考勤\n\n" + "迟到三次按旷工半天处理。" * 40
    document, _ = store.add_document(parse_document("h.md", text.encode(), settings))
    reindex_document(store, settings, document["id"], force=True)
    chunks = store.chunks([document["id"]])
    assert any(chunk["section"] == "手册 › 考勤" for chunk in chunks)
    assert all(chunk["text"] in text for chunk in chunks)


def test_chunks_do_not_start_with_the_punctuation_that_ended_the_previous_one(tmp_path):
    settings = make_settings(tmp_path, chunk_size=200, chunk_overlap=0)
    text = "# 规定\n\n" + "".join(
        f"第{i}条：住宿标准按城市分级执行！其他按规定。" for i in range(40)
    )
    chunks = chunk_markdown(text, settings)
    assert len(chunks) > 2
    assert not [piece for _, piece in chunks if piece[0] in "。！？；"]
    assert all(piece in text for _, piece in chunks)
