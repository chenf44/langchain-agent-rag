"""Answer models a visitor can choose besides the one configured on the server.

A visitor key is a per-request secret. The client picks a provider from the fixed table
below and nothing else about the connection: endpoints are constants, so a request can
never steer the server (or the key) to another host.
"""

from dataclasses import dataclass

import anthropic
import httpx
from openai import (
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
)

from app.config import Settings


@dataclass(frozen=True)
class VisitorProvider:
    name: str
    label: str
    # Always the provider's official endpoint, even when the server's own traffic is
    # configured to use a gateway: a visitor's key is only ever sent to its issuer.
    base_url: str


VISITOR_PROVIDERS = {
    "openai": VisitorProvider("openai", "OpenAI", "https://api.openai.com/v1"),
    "deepseek": VisitorProvider("deepseek", "DeepSeek", "https://api.deepseek.com"),
    "anthropic": VisitorProvider("anthropic", "Claude", "https://api.anthropic.com"),
}


def visitor_default_model(settings: Settings, provider: str) -> str:
    return {
        "openai": settings.openai_model,
        "deepseek": settings.deepseek_model,
        "anthropic": settings.anthropic_model,
    }[provider]


def visitor_key_status(settings: Settings) -> dict:
    """Public description for /api/status: names and defaults, never endpoints or keys."""
    if not settings.allow_visitor_keys:
        return {"enabled": False}
    return {
        "enabled": True,
        "providers": [
            {
                "name": provider.name,
                "label": provider.label,
                "default_model": visitor_default_model(settings, provider.name),
            }
            for provider in VISITOR_PROVIDERS.values()
        ],
    }


# One constant message per failure class. Upstream bodies can echo the key, so nothing
# from the provider's response is ever interpolated here.
_FAILURES = {
    "auth": (
        502,
        "你填写的 {label} API Key 未通过认证；请检查密钥是否完整、是否属于 {label}，以及账户状态。",
    ),
    "quota": (
        429,
        "{label} 提示额度不足或请求过于频繁；请检查你的账户余额和速率限制后重试。",
    ),
    "model": (
        502,
        "{label} 找不到所填模型，或你的 Key 无权使用它；请检查模型名称，或留空使用默认模型。",
    ),
    "timeout": (504, "{label} 响应超时；请稍后重试，或缩小问题与资料范围。"),
    "other": (
        502,
        "{label} 未能完成这次请求；请稍后重试或更换模型。服务商返回的详情不会转发到浏览器。",
    ),
}


def visitor_failure_kind(error: BaseException) -> str:
    # The OpenAI and Anthropic SDKs have separate exception trees with the same names.
    if isinstance(
        error,
        AuthenticationError
        | PermissionDeniedError
        | anthropic.AuthenticationError
        | anthropic.PermissionDeniedError,
    ):
        return "auth"
    if isinstance(error, RateLimitError | anthropic.RateLimitError):
        return "quota"
    if isinstance(error, NotFoundError | anthropic.NotFoundError):
        return "model"
    if isinstance(
        error,
        APITimeoutError | anthropic.APITimeoutError | httpx.TimeoutException | TimeoutError,
    ):
        return "timeout"
    if isinstance(error, APIStatusError | anthropic.APIStatusError) and error.status_code == 402:
        return "quota"  # An exhausted balance is reported as 402.
    return "other"


class VisitorModelError(RuntimeError):
    """A call made with a visitor's key failed; carries only a fixed, key-free message."""

    def __init__(self, kind: str, provider: str):
        self.kind = kind
        self.status_code, template = _FAILURES[kind]
        super().__init__(template.format(label=VISITOR_PROVIDERS[provider].label))
