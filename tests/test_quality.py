"""Quality improvements: YAML metadata, structure-aware chunking, reranking."""

import sys
import types

import pytest

from app.config import PROJECT_ROOT, Settings
from app.ingest import (
    chunk_markdown,
    extract_front_matter,
    parse_document,
    reconstruct_content,
)
from app.rerank import CoverageReranker, CrossEncoderReranker, NoReranker, create_reranker
from app.store import KnowledgeStore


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


# ---- 1. YAML metadata -------------------------------------------------


def test_front_matter_becomes_metadata_and_is_not_embedded(tmp_path):
    settings = make_settings(tmp_path)
    text = (
        '---\nsubtopic: "1.1"\ndomain: "Agent Architecture"\n'
        'exam_weight: "15%"\nobjective: "Design interfaces"\n---\n\n'
        "# Memory\n\nBody about memory."
    )
    doc = parse_document("a.md", text.encode(), settings)
    assert doc.metadata == {
        "subtopic": "1.1",
        "domain": "Agent Architecture",
        "exam_weight": "15%",
        "objective": "Design interfaces",
    }
    assert doc.title == "Memory"
    joined = "\n".join(chunk["text"] for chunk in doc.chunks)
    assert "exam_weight" not in joined  # front matter excluded from embedding text
    assert "Body about memory" in joined
    assert "Body about memory" in doc.content and "exam_weight" not in doc.content


def test_front_matter_without_quotes_and_missing(tmp_path):
    meta, body = extract_front_matter("---\nkey: value\n---\n\ntext")
    assert meta == {"key": "value"}
    assert body.strip() == "text"
    meta2, body2 = extract_front_matter("# No front matter\n\ntext")
    assert meta2 == {}
    assert body2.startswith("# No front matter")


# ---- 2. Structure-aware chunking --------------------------------------


def test_sections_stay_whole_and_heading_anchored(tmp_path):
    settings = make_settings(tmp_path, chunk_size=200, chunk_overlap=20)
    text = "# Doc\n\nIntro.\n\n## Section A\n\nA body here.\n\n## Section B\n\nB body here."
    chunks = chunk_markdown(text, settings)
    assert any(piece.startswith("## Section B") for _, piece in chunks)
    assert any(piece.startswith("## Section A") for _, piece in chunks)


def test_oversized_section_splits_with_heading_context(tmp_path):
    settings = make_settings(tmp_path, chunk_size=200, chunk_overlap=20)
    text = "## Big Section\n\n" + ("filler content sentence. " * 20)
    chunks = chunk_markdown(text, settings)
    assert len(chunks) > 1
    # First piece starts with the heading; later pieces carry the path as context only.
    assert chunks[0] == ("", chunks[0][1]) and chunks[0][1].startswith("## Big Section")
    for section, piece in chunks[1:]:
        assert section == "Big Section"
        assert "Big Section" not in piece  # no synthetic text inside the quoted evidence
        assert piece in text
        assert len(section) + 2 + len(piece) <= settings.chunk_size


def test_small_section_is_verbatim(tmp_path):
    settings = make_settings(tmp_path, chunk_size=500)
    text = "# 原文保真\n合同索引保留 [S42]。"
    chunks = chunk_markdown(text, settings)
    assert chunks[0] == ("", text)  # no reformatting when it fits


# ---- reconstruct + reindex -------------------------------------------


def test_reconstruct_content_removes_overlap():
    chunks = [
        {"index": 0, "text": "alpha beta gamma"},
        {"index": 1, "text": "gamma delta epsilon"},
    ]
    assert reconstruct_content(chunks, max_overlap=10) == "alpha beta gamma delta epsilon"


def test_reindex_extracts_metadata_and_rechunks(tmp_path):
    settings = make_settings(tmp_path, chunk_size=200, chunk_overlap=20)
    store = KnowledgeStore(settings.data_dir)
    # Simulate a legacy doc: metadata empty, content empty, old coarse chunks.
    legacy = '---\nexam_weight: "20%"\ndomain: "Legacy"\n---\n\n# Legacy Doc\n\n' + (
        "old chunk text. " * 30
    )
    parsed = parse_document("legacy.md", legacy.encode(), settings)
    doc, _ = store.add_document(parsed)
    doc_id = doc["id"]
    # Wipe content/metadata to emulate a pre-improvement row, keep coarse chunks.
    store.replace_index(
        doc_id,
        {},
        "",
        [
            {"index": 0, "text": legacy, "page": None},
        ],
    )
    from app.reindex import reindex_document

    summary = reindex_document(store, settings, doc_id)
    assert summary is not None
    assert summary["metadata"]["exam_weight"] == "20%"
    raw = store.raw_document(doc_id)
    assert raw["metadata"]["domain"] == "Legacy"
    assert raw["content"]  # reconstructed
    assert store.get_document(doc_id)["chunks"] > 1  # re-chunked into sections


# ---- 8. Reranking -----------------------------------------------------


def test_coverage_reranker_prefers_query_term_coverage(tmp_path):
    reranker = CoverageReranker()
    candidates = [
        {"id": "server", "text": "部署 扩容 与 服务器 可用性", "score": 0.95},
        {"id": "memory", "text": "记忆 上下文 保持 长期短期", "score": 0.50},
    ]
    result = reranker.rerank("记忆 上下文 保持", candidates, 2)
    assert result[0]["id"] == "memory"  # coverage beats raw score for same-language

    # An English passage is not comparable on Chinese terms: it keeps the rank it held.
    candidates[0]["text"] = "deployment scaling and server uptime"
    assert reranker.rerank("记忆 上下文 保持", candidates, 2)[0]["id"] == "server"


def test_coverage_reranker_is_neutral_for_cross_lingual(tmp_path):
    reranker = CoverageReranker()
    # Chinese query, English docs: zero coverage for all -> order preserved by score.
    candidates = [
        {"id": "a", "text": "memory context retention", "score": 0.6},
        {"id": "b", "text": "knowledge graph relations", "score": 0.5},
    ]
    result = reranker.rerank("记忆 上下文", candidates, 2)
    assert [c["id"] for c in result] == ["a", "b"]


def test_no_reranker_is_passthrough(tmp_path):
    candidates = [{"id": str(i), "text": "x", "score": 1 - i} for i in range(3)]
    assert [c["id"] for c in NoReranker().rerank("q", candidates, 2)] == ["0", "1"]


def test_cross_encoder_reranker_reorders(tmp_path, monkeypatch):
    class FakeCrossEncoder:
        def __init__(self, model_name, max_length=None):
            self.model_name = model_name

        def predict(self, pairs, batch_size=32, show_progress_bar=None):
            return [0.1, 0.9]  # second candidate is more relevant

    # A stand-in module, so the test runs whether or not the optional extra is installed.
    fake_module = types.ModuleType("sentence_transformers")
    fake_module.CrossEncoder = FakeCrossEncoder
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)
    reranker = CrossEncoderReranker("fake-model")
    candidates = [{"id": "low", "text": "a"}, {"id": "high", "text": "b"}]
    result = reranker.rerank("q", candidates, 2)
    assert result[0]["id"] == "high"
    assert reranker._model.model_name == "fake-model"


def test_cross_encoder_without_the_extra_explains_how_to_install(monkeypatch):
    # None in sys.modules makes `import sentence_transformers` raise ImportError.
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(RuntimeError, match="sentence-transformers"):
        CrossEncoderReranker("fake-model").rerank("q", [{"id": "a", "text": "a"}], 1)


def test_create_reranker_selects_provider(tmp_path):
    assert isinstance(create_reranker(make_settings(tmp_path, rerank_provider="none")), NoReranker)
    assert isinstance(
        create_reranker(make_settings(tmp_path, rerank_provider="coverage")), CoverageReranker
    )
    assert isinstance(
        create_reranker(make_settings(tmp_path, rerank_provider="cross_encoder")),
        CrossEncoderReranker,
    )
