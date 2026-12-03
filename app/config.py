"""Server-only configuration. Secrets are never serialized for the browser."""

import re
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    # Preserve v0.1 configurations; new OpenAI setups explicitly select the provider.
    chat_provider: Literal["deepseek", "openai"] = "deepseek"
    openai_api_key: SecretStr = SecretStr("")
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-6.1-terra"
    openai_reasoning_effort: Literal[
        "auto", "none", "minimal", "low", "medium", "high", "xhigh", "max"
    ] = "low"
    openai_max_output_tokens: int = Field(default=8192, ge=256, le=32_768)

    deepseek_api_key: SecretStr = SecretStr("")
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-flash"
    # Use non-thinking mode for a simpler, bounded tool-calling baseline.
    deepseek_thinking: Literal["disabled", "enabled"] = "disabled"
    # Claude is offered to visitors who bring their own Anthropic key (see
    # ALLOW_VISITOR_KEYS); it is not a CHAT_PROVIDER for the server's own key.
    anthropic_model: str = "claude-opus-5-5"
    anthropic_max_output_tokens: int = Field(default=16_000, ge=1024, le=64_000)
    model_timeout: float = Field(default=45, ge=1, le=180)
    request_timeout: float = Field(default=120, ge=10, le=300)
    max_agent_steps: int = Field(default=16, ge=4, le=40)
    max_tool_calls: int = Field(default=8, ge=1, le=20)

    embedding_provider: Literal["none", "openai", "ollama"] = "none"
    embedding_api_key: SecretStr = SecretStr("")
    embedding_base_url: str = "https://api.openai.com/v1"
    embedding_model: str = "text-embedding-3-small"
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_embedding_model: str = "bge-m3"
    default_retrieval: Literal["bm25", "vector", "hybrid"] = "bm25"
    vector_min_score: float = Field(default=0.25, ge=-1, le=1)

    rerank_provider: Literal["none", "coverage", "cross_encoder"] = "coverage"
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_top_n: int = Field(default=20, ge=1, le=200)
    # Cross-encoder budget. Inference runs on one dedicated thread; the deadline covers
    # the wait for that thread, the model load and the inference. A late rerank is an
    # error, never a fallback to the un-reranked order.
    rerank_timeout: float = Field(default=90, ge=1, le=300)
    rerank_batch_size: int = Field(default=8, ge=1, le=64)
    # Tokens per (query, passage) pair; text beyond it is not scored. Memory grows with
    # batch_size * max_length**2. 1024 fits the default model and the default CHUNK_SIZE;
    # a model with 512 positions needs 512.
    rerank_max_length: int = Field(default=1024, ge=64, le=8192)

    data_dir: Path = PROJECT_ROOT / "data"
    sample_dir: Path = PROJECT_ROOT / "sample_docs"
    seed_samples: bool = True
    chunk_size: int = Field(default=850, ge=200, le=2000)
    chunk_overlap: int = Field(default=120, ge=0, le=500)
    max_upload_mb: int = Field(default=10, ge=1, le=50)
    max_document_chars: int = Field(default=500_000, ge=1000, le=2_000_000)
    max_total_chunks: int = Field(default=10_000, ge=10, le=100_000)
    max_documents: int = Field(default=500, ge=1, le=5000)
    max_pdf_pages: int = Field(default=300, ge=1, le=1000)
    max_concurrent_chats: int = Field(default=4, ge=1, le=16)
    allowed_hosts: str = "127.0.0.1,localhost,[::1],testserver"

    # Team edition: every API call except sign-in needs an account session.
    # Set AUTH_REQUIRED=false only for a single-user instance bound to localhost.
    auth_required: bool = True
    # What the anonymous visitor may do when AUTH_REQUIRED=false. "admin" is the
    # single-user default; "member" makes an open instance read-only (search and
    # ask, no import, seed or delete), which is what a public demo needs.
    open_access_role: Literal["admin", "member"] = "admin"
    session_days: int = Field(default=7, ge=1, le=90)
    # Turn on when the site is served over HTTPS so the cookie is never sent in clear text.
    session_cookie_secure: bool = False

    # Let a visitor answer with their own OpenAI, DeepSeek or Anthropic key, sent with each chat
    # request and never stored. Turn off on an instance whose documents must only ever
    # reach the provider the operator configured.
    allow_visitor_keys: bool = True
    # Offer a small open model that runs in the visitor's browser (WebGPU). The server
    # then only retrieves. While on, the page's Content-Security-Policy additionally
    # allows WebAssembly compilation and downloads from the hosts below.
    allow_browser_model: bool = True
    # Where the browser may fetch the model from: weights and tokenizer (Hugging Face and
    # the CDN hosts its downloads redirect to) and the compiled model library (GitHub).
    browser_model_connect_src: str = (
        "https://huggingface.co https://*.huggingface.co https://*.hf.co "
        "https://raw.githubusercontent.com"
    )
    # Let a visitor pick an OpenAI embedding model and pay for it with their own key, which
    # enables vector and hybrid retrieval for their requests. The first such search sends
    # every chunk in the selected scope to OpenAI and caches the vectors here. Unset, it
    # follows ALLOW_VISITOR_KEYS, so an instance that already refuses visitor keys stays
    # closed; set it to turn this on or off by itself.
    allow_visitor_embeddings: bool | None = None

    @field_validator("data_dir", "sample_dir")
    @classmethod
    def resolve_paths(cls, value: Path) -> Path:
        return (value if value.is_absolute() else PROJECT_ROOT / value).resolve()

    @field_validator(
        "deepseek_base_url", "openai_base_url", "embedding_base_url", "ollama_base_url"
    )
    @classmethod
    def validate_endpoint(cls, value: str) -> str:
        parsed = urlparse(value)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("API 地址必须是 http(s) URL")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("API 地址不能包含认证信息、查询参数或片段")
        if parsed.scheme == "http" and parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("非本地 API 必须使用 HTTPS，以免明文传输密钥和文档")
        return value.rstrip("/")

    @field_validator("browser_model_connect_src")
    @classmethod
    def validate_connect_sources(cls, value: str) -> str:
        # Becomes part of a response header: only plain https host sources, nothing that
        # could add a directive or a blanket wildcard.
        sources = value.split()
        host = r"(\*\.)?[a-z0-9]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)+"
        if not sources or any(not re.fullmatch(f"https://{host}", item) for item in sources):
            raise ValueError("BROWSER_MODEL_CONNECT_SRC 只能是以空格分隔的 https://主机 来源")
        return " ".join(sources)

    @field_validator("openai_model", "deepseek_model", "anthropic_model")
    @classmethod
    def validate_model_name(cls, value: str) -> str:
        if not value.strip() or len(value) > 160 or any(character.isspace() for character in value):
            raise ValueError("模型名称不能为空，且不能包含空白字符")
        return value

    @model_validator(mode="after")
    def validate_configuration(self) -> "Settings":
        if self.chat_provider == "openai" and self.openai_base_url != "https://api.openai.com/v1":
            raise ValueError(
                "OpenAI 官方模式仅允许 https://api.openai.com/v1；不会把密钥发送到第三方端点"
            )
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP 必须小于 CHUNK_SIZE")
        if self.embedding_provider == "none" and self.default_retrieval != "bm25":
            raise ValueError("向量或混合检索需要先配置 EMBEDDING_PROVIDER")
        if (
            self.embedding_provider == "openai"
            and not self.embedding_api_key.get_secret_value().strip()
        ):
            raise ValueError("OpenAI 兼容 Embedding 需要单独配置 EMBEDDING_API_KEY")
        return self

    @property
    def chat_model(self) -> str:
        return self.openai_model if self.chat_provider == "openai" else self.deepseek_model

    @property
    def chat_api_key(self) -> SecretStr:
        return self.openai_api_key if self.chat_provider == "openai" else self.deepseek_api_key

    @property
    def provider_label(self) -> str:
        return "OpenAI" if self.chat_provider == "openai" else "DeepSeek"

    @property
    def api_key_env(self) -> str:
        return "OPENAI_API_KEY" if self.chat_provider == "openai" else "DEEPSEEK_API_KEY"

    @property
    def model_configured(self) -> bool:
        return bool(self.chat_api_key.get_secret_value().strip())

    @property
    def retrieval_modes(self) -> list[str]:
        return ["bm25"] if self.embedding_provider == "none" else ["bm25", "vector", "hybrid"]

    @property
    def visitor_embeddings_allowed(self) -> bool:
        if self.allow_visitor_embeddings is None:
            return self.allow_visitor_keys
        return self.allow_visitor_embeddings

    @property
    def embedding_fingerprint(self) -> str:
        """Cache identity excludes secrets; changing model or endpoint invalidates vectors."""
        if self.embedding_provider == "ollama":
            return f"ollama:{self.ollama_base_url}:{self.ollama_embedding_model}"
        return f"{self.embedding_provider}:{self.embedding_base_url}:{self.embedding_model}"
