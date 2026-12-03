"""Embedding models a visitor can choose, using their own provider key.

The client names a provider and a model from the fixed table below and sends a key;
nothing else about the connection is theirs to choose. Endpoints are constants, so a
request can never steer the server (or the key) to another host, and the set of vector
caches a visitor can create is bounded by the rows of this table.
"""

import time
from dataclasses import dataclass, field

from pydantic import SecretStr

from app.config import Settings


@dataclass(frozen=True)
class EmbeddingProvider:
    name: str
    label: str
    # Always the provider's official endpoint, even when the server's own embedding
    # traffic uses a gateway: a visitor's key is only ever sent to its issuer.
    base_url: str
    models: tuple[str, ...]


# Every row speaks the OpenAI embeddings API, so adding a compatible provider is one row.
# DeepSeek and Anthropic are absent on purpose: neither has an embeddings endpoint.
VISITOR_EMBEDDING_PROVIDERS = {
    "openai": EmbeddingProvider(
        "openai",
        "OpenAI",
        "https://api.openai.com/v1",
        ("text-embedding-3-small", "text-embedding-3-large"),
    ),
}

# Share of REQUEST_TIMEOUT a request may spend embedding with a visitor's key. The rest
# is left for ranking and the answer, so a library too large for one request ends with a
# message that says how far it got instead of a bare timeout.
EMBEDDING_TIME_SHARE = 0.8


@dataclass(frozen=True)
class EmbeddingChoice:
    """The embedder one request searches with, resolved once and passed to the retriever.

    Lives for a single request: it holds the visitor's key (masked in every rendering)
    and the moment after which that request stops embedding.
    """

    provider: str
    model: str
    api_key: SecretStr = field(repr=False)
    deadline: float = field(repr=False, compare=False)  # time.monotonic()

    @classmethod
    def for_request(
        cls, settings: Settings, provider: str, model: str, api_key: SecretStr
    ) -> "EmbeddingChoice":
        budget = settings.request_timeout * EMBEDDING_TIME_SHARE
        return cls(provider, model, api_key, time.monotonic() + budget)

    @property
    def base_url(self) -> str:
        return VISITOR_EMBEDDING_PROVIDERS[self.provider].base_url

    @property
    def label(self) -> str:
        return VISITOR_EMBEDDING_PROVIDERS[self.provider].label

    @property
    def fingerprint(self) -> str:
        """Vector cache identity: provider, official endpoint and model, never the key.

        The format is the server's own (Settings.embedding_fingerprint), so a server
        configured with the same official model shares these vectors.
        """
        return f"{self.provider}:{self.base_url}:{self.model}"

    def remaining(self) -> float:
        return max(0.0, self.deadline - time.monotonic())


def embedding_status(settings: Settings, library_chars: int) -> dict:
    """Public description for /api/status: names and sizes, never endpoints or keys."""
    server = None
    if settings.embedding_provider != "none":
        ollama = settings.embedding_provider == "ollama"
        server = {
            "provider": settings.embedding_provider,
            "model": settings.ollama_embedding_model if ollama else settings.embedding_model,
        }
    visitor: dict = {"enabled": False}
    if settings.visitor_embeddings_allowed:
        visitor = {
            "enabled": True,
            "providers": [
                {"name": provider.name, "label": provider.label, "models": list(provider.models)}
                for provider in VISITOR_EMBEDDING_PROVIDERS.values()
            ],
        }
    # library_chars: how much text a first vector search over the whole library embeds.
    return {"server": server, "visitor": visitor, "library_chars": library_chars}


# One constant message per failure class. Upstream bodies can echo the key, so nothing
# from the provider's response is ever interpolated; the counts are the server's own.
_FAILURES = {
    "auth": (
        502,
        "向量模型：用于生成向量的 {label} API Key 未通过认证；"
        "请检查它是否完整、是否属于 {label}，以及账户状态。",
    ),
    "quota": (
        429,
        "向量模型：{label} 提示额度不足或请求过于频繁，向量没有全部生成；"
        "已完成的部分已缓存，请检查账户余额和速率限制后重试。",
    ),
    "model": (
        502,
        "向量模型：{label} 找不到 {model}，或你的 Key 无权使用它；请换一个向量模型，或改用 BM25。",
    ),
    "timeout": (
        504,
        "向量模型：{label} 的 Embedding 接口响应超时；已完成的部分已缓存，请稍后重试。",
    ),
    "other": (
        502,
        "向量模型：{label} 的 Embedding 接口未能完成这次请求；请稍后重试，或改用 BM25。"
        "服务商返回的详情不会转发到浏览器。",
    ),
    "budget": (
        504,
        "向量模型：资料较多，这次请求的时限内只为 {done} / {total} 个片段生成了向量（{label} "
        "{model}），已缓存；请再次发送同一问题继续，或在「检索范围」中少选几篇文档。",
    ),
}


def embedding_failure(kind: str, choice: EmbeddingChoice, done: int, total: int) -> tuple[int, str]:
    status, template = _FAILURES[kind]
    return status, template.format(label=choice.label, model=choice.model, done=done, total=total)
