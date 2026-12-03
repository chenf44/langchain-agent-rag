"""Typed, bounded API inputs and source-grounded outputs."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator

from app.embedding_models import VISITOR_EMBEDDING_PROVIDERS
from app.facets import parse_filter

TOOL_INFO = [
    {
        "name": "search_knowledge",
        "label": "检索知识库",
        "description": "按问题检索相关片段",
        "required": True,
    },
    {
        "name": "read_chunk",
        "label": "阅读上下文",
        "description": "读取相邻片段以补足上下文",
        "required": False,
    },
    {
        "name": "list_documents",
        "label": "浏览文档目录",
        "description": "查看已导入的文档清单",
        "required": False,
    },
]
TOOL_NAMES = {item["name"] for item in TOOL_INFO}


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=16_000)


class VisitorKey(BaseModel):
    """A visitor's own provider key for one request; never stored, logged or echoed.

    Only the provider name is chosen by the client. Endpoints are server constants and
    unknown fields are rejected, so there is no way to supply a base URL.
    """

    model_config = ConfigDict(extra="forbid")

    provider: Literal["openai", "deepseek", "anthropic"]
    api_key: SecretStr
    model: str | None = Field(default=None, max_length=64, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]*$")

    @field_validator("api_key")
    @classmethod
    def validate_key(cls, value: SecretStr) -> SecretStr:
        key = value.get_secret_value()
        # Printable ASCII without spaces: the key becomes an HTTP header value.
        if not 8 <= len(key) <= 256 or any(not "!" <= character <= "~" for character in key):
            raise ValueError("API Key 格式不正确")
        return value


class VisitorEmbedding(BaseModel):
    """A visitor's own embedding key and model for one request; never stored or echoed.

    Provider and model must be a row of VISITOR_EMBEDDING_PROVIDERS. Unknown fields are
    rejected, so there is no way to supply a base URL, dimensions or any other option.
    """

    model_config = ConfigDict(extra="forbid")

    provider: str = Field(max_length=32)
    model: str = Field(max_length=64)
    api_key: SecretStr

    @field_validator("provider")
    @classmethod
    def validate_provider(cls, value: str) -> str:
        if value not in VISITOR_EMBEDDING_PROVIDERS:
            raise ValueError("未知的向量模型服务商")
        return value

    @field_validator("api_key")
    @classmethod
    def validate_key(cls, value: SecretStr) -> SecretStr:
        return VisitorKey.validate_key(value)

    @model_validator(mode="after")
    def validate_model(self) -> "VisitorEmbedding":
        if self.model not in VISITOR_EMBEDDING_PROVIDERS[self.provider].models:
            raise ValueError("未知的向量模型")
        return self


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    # "retrieve" is rag without the generation step: the browser model writes the answer.
    mode: Literal["agent", "rag", "search", "retrieve"] = "search"
    retrieval: Literal["bm25", "vector", "hybrid"] = "bm25"
    top_k: int = Field(default=4, ge=1, le=8)
    document_ids: list[str] = Field(default_factory=list, max_length=500)
    # {key: [value, ...]}: AND across keys, OR within a key. Narrows `document_ids`
    # further; it is not a permission, since the client may leave it out.
    metadata_filter: dict[str, list[str]] = Field(default_factory=dict)
    tools: list[str] = Field(default_factory=lambda: sorted(TOOL_NAMES), max_length=3)
    history: list[HistoryMessage] = Field(default_factory=list, max_length=12)
    # Optional alternative to the server's model key for rag/agent; ignored otherwise.
    visitor_key: VisitorKey | None = None
    # Optional embedder for vector/hybrid retrieval in any mode; unused with bm25.
    visitor_embedding: VisitorEmbedding | None = None

    @field_validator("message")
    @classmethod
    def trim_message(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("问题不能为空")
        return value.strip()

    @field_validator("tools")
    @classmethod
    def validate_tools(cls, values: list[str]) -> list[str]:
        if any(item not in TOOL_NAMES for item in values):
            raise ValueError("未知工具；仅允许知识库只读工具")
        return list(dict.fromkeys(values))

    @field_validator("document_ids")
    @classmethod
    def validate_ids(cls, values: list[str]) -> list[str]:
        if any(
            len(item) != 32 or any(c not in "0123456789abcdef" for c in item) for item in values
        ):
            raise ValueError("文档 ID 格式不正确")
        return list(dict.fromkeys(values))

    @field_validator("metadata_filter", mode="before")
    @classmethod
    def validate_metadata_filter(cls, value: object) -> dict[str, list[str]]:
        # Validated as a whole so error locations never echo client-supplied keys.
        return parse_filter(value)

    @model_validator(mode="after")
    def validate_budget(self) -> "ChatRequest":
        if self.mode == "agent" and "search_knowledge" not in self.tools:
            raise ValueError("Agent 模式必须启用 search_knowledge")
        if sum(len(message.content) for message in self.history) > 32_000:
            raise ValueError("对话历史过长，请新建对话")
        return self


class Source(BaseModel):
    id: str
    chunk_id: str
    document_id: str
    name: str
    title: str
    chunk_index: int
    page: int | None = None
    # Heading path of a continuation chunk; context only, not part of the quoted text.
    section: str = ""
    text: str
    score: float | None = None
    cited: bool = False


class Step(BaseModel):
    name: str
    label: str
    detail: str
    duration_ms: int
    count: int = 0


class PromptMessage(BaseModel):
    role: Literal["system", "user"]
    content: str


class BrowserPrompt(BaseModel):
    """What the in-browser model needs to answer from this turn's evidence.

    Prompt wording and the citation notes are written by the server so they exist in
    one place; the browser only generates and applies them.
    """

    messages: list[PromptMessage]
    max_tokens: int
    temperature: float
    context_window: int
    # Source IDs whose text is in the prompt; any other [Sx] in the answer is invalid.
    included_sources: list[str]
    truncated_sources: list[str]
    unverified_marker: str
    unknown_citation_warning: str
    uncited_warning: str


class ChatResponse(BaseModel):
    answer: str
    mode: str
    model: str | None = None
    sources: list[Source] = Field(default_factory=list)
    steps: list[Step] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    duration_ms: int = 0
    usage: dict[str, int] = Field(default_factory=dict)
    # Only for mode "retrieve" with evidence; then `answer` is empty.
    browser_prompt: BrowserPrompt | None = None
    # How many documents this turn could read (selection ∩ metadata filter); None when it
    # was the whole library. Lets a client see that a restriction was applied.
    scope_documents: int | None = None
