from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import PROJECT_ROOT, Settings
from app.main import create_app


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    # Explicit inputs prevent real credentials/environment from reaching offline tests.
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "knowledge",
        sample_dir=PROJECT_ROOT / "sample_docs",
        seed_samples=False,
        chat_provider="deepseek",
        openai_api_key="",
        openai_base_url="https://api.openai.com/v1",
        openai_model="gpt-6.1-terra",
        openai_reasoning_effort="low",
        deepseek_api_key="",
        embedding_api_key="",
        embedding_provider="none",
        default_retrieval="bm25",
        # Pre-team tests exercise single-user behaviour; tests/test_auth.py covers sign-in.
        auth_required=False,
    )


@pytest.fixture
def app(settings):
    return create_app(settings)


@pytest.fixture
def client(app):
    with TestClient(app) as client:
        yield client
