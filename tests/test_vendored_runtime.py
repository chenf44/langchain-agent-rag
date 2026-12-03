"""The self-hosted WebLLM runtime is the published file, byte for byte."""

import hashlib
import re

from app.answer_models import BROWSER_MODEL
from app.main import STATIC_DIR

VENDORED = STATIC_DIR / "vendor" / "web-llm"


def test_vendored_files_match_their_recorded_checksums():
    recorded = {}
    for line in (VENDORED / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        recorded[name] = digest
    assert set(recorded) == {"index.js", "LICENSE"}
    for name, digest in recorded.items():
        assert hashlib.sha256((VENDORED / name).read_bytes()).hexdigest() == digest, name
    assert "Apache License" in (VENDORED / "LICENSE").read_text()
    version = (VENDORED / "VERSION").read_text().splitlines()[0]
    assert version == f"@mlc-ai/web-llm@{BROWSER_MODEL['runtime_version']}"


def test_advertised_models_exist_in_the_runtime_with_the_assumed_context_window():
    source = (VENDORED / "index.js").read_text(encoding="utf-8")
    for key in ("model_id", "fallback_model_id"):
        record = re.search(
            rf'model_id: "{re.escape(BROWSER_MODEL[key])}",.*?context_window_size: (\d+)',
            source,
            re.DOTALL,
        )
        assert record, BROWSER_MODEL[key]
        assert int(record.group(1)) == BROWSER_MODEL["context_window"]
        # The match must stay inside one model record.
        assert record.group(0).count("model_id:") == 1


def test_runtime_is_served_as_a_same_origin_module(client):
    response = client.get(BROWSER_MODEL["runtime"])
    assert response.status_code == 200
    assert "javascript" in response.headers["content-type"]
    assert len(response.content) == (VENDORED / "index.js").stat().st_size
    # Nothing in the page pulls it in up front: it is imported on demand only.
    assert "vendor/web-llm" not in client.get("/").text
