"""The evaluation dataset is well formed, and bm25 retrieval has not regressed on it."""

import json
from collections import Counter

import pytest

from app.config import PROJECT_ROOT
from app.ingest import parse_document
from scripts.evaluate import (
    BASELINE,
    TYPES,
    collapse,
    compare_to_baseline,
    evaluation_settings,
    load_questions,
    run_retrieval,
)

SAMPLES = PROJECT_ROOT / "sample_docs"


@pytest.fixture(scope="module")
def questions():
    return load_questions()


def test_dataset_shape(questions):
    assert 60 <= len(questions) <= 80
    assert len({item["id"] for item in questions}) == len(questions)
    counts = Counter(item["type"] for item in questions)
    assert set(counts) == set(TYPES)
    english = sum(item["language"] == "en" for item in questions)
    assert 0.2 <= english / len(questions) <= 0.3
    for item in questions:
        assert item["language"] in {"zh", "en"}
        if item["type"] == "unanswerable":
            assert item["gold"] == [] and item["facts"] == []
            continue
        assert 1 <= len(item["facts"]) <= 3, item["id"]
        documents = {gold["document"] for gold in item["gold"]}
        assert len(documents) >= (2 if item["type"] == "multi_doc" else 1), item["id"]


def test_every_gold_passage_occurs_in_its_document_and_in_one_chunk(questions, tmp_path):
    settings = evaluation_settings(tmp_path, offline=True)
    texts = {path.name: path.read_text(encoding="utf-8") for path in SAMPLES.glob("*.md")}
    chunks = {
        name: [
            collapse(chunk["text"])
            for chunk in parse_document(name, (SAMPLES / name).read_bytes(), settings).chunks
        ]
        for name in texts
    }
    for item in questions:
        for gold in item["gold"]:
            passage = gold["passage"]
            assert 20 <= len(passage) <= 120, (item["id"], passage)
            assert passage in texts[gold["document"]], (item["id"], passage)
            # Otherwise the passage straddles a chunk boundary and can never be a hit.
            assert any(collapse(passage) in chunk for chunk in chunks[gold["document"]]), (
                item["id"],
                passage,
            )


def test_bm25_retrieval_does_not_regress(questions):
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    report = run_retrieval(questions, offline=True, modes=["bm25"])
    problems = compare_to_baseline(report, baseline, tolerance=0.02)
    assert not problems, (
        "bm25 retrieval fell more than 0.02 below eval/baseline.json: "
        + "; ".join(problems)
        + ". Inspect per-question hits with "
        "`uv run python -m scripts.evaluate --output report.json` (see per_question); "
        "if the change is intended, regenerate the baseline with "
        "`uv run python -m scripts.evaluate --write-baseline` and commit it."
    )
