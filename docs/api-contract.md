# 知屿 · Agent + RAG API contract

Internal implementation contract for frontend/backend collaboration. All URLs are same-origin. No API keys are accepted by or returned to the browser. JSON errors use `{ "detail": "中文说明" }`. Bind the app to localhost by default.

## GET /api/status

```json
{
  "name": "知屿",
  "version": "0.2.0",
  "chat_provider": "openai",
  "provider_label": "OpenAI",
  "api_key_env": "OPENAI_API_KEY",
  "model": "gpt-6.1-terra",
  "model_configured": false,
  "embedding_provider": "none",
  "retrieval_modes": ["bm25"],
  "default_retrieval": "bm25",
  "documents": 6,
  "chunks": 24,
  "tools": [
    {"name":"search_knowledge","label":"检索知识库","description":"按问题检索相关片段","required":true},
    {"name":"read_chunk","label":"阅读上下文","description":"读取相邻片段以补足上下文","required":false},
    {"name":"list_documents","label":"浏览资料目录","description":"查看已导入的文档清单","required":false}
  ],
  "limits": {"upload_mb":10,"top_k":8},
  "notice": "未配置 OPENAI_API_KEY（OpenAI）；可先使用本地检索体验。"
}
```

The `chat_provider` selects `openai` or `deepseek`; `provider_label` and `api_key_env` are public display metadata, never credential values. A key for the inactive provider does not mark the selected provider configured, and no fallback occurs. With `embedding_provider` set to `openai` or `ollama`, retrieval_modes includes `vector` and `hybrid`. The `model_configured` flag only means a nonempty key for the selected provider exists; it is not a connectivity or balance check.

## GET /api/documents

Returns `{ "documents": [...] }`. Each document:

```json
{"id":"hex-id","name":"01-rag-basics.md","title":"RAG：让回答有据可查","type":"md","size":2800,"chunks":4,"created_at":"2026-12-02T03:00:00+00:00","is_sample":true}
```

## POST /api/documents

Multipart form with one `file`, accepted extensions `.md`, `.txt`, `.pdf` (text PDFs only), max 10 MB. Returns `{ "document": <document>, "duplicate": false }`. Duplicate contents return existing document with duplicate=true. User can upload multiple files sequentially from frontend; keep per-file results visible.

## POST /api/documents/seed

Idempotently imports bundled sample docs. Returns `{ "added": 6, "skipped": 0 }`.

## DELETE /api/documents/{id}

Returns `{ "deleted": true }`. Frontend must confirm first. Delete by id, not path.

## GET /api/documents/{id}

Returns `{ "document": <document>, "chunks": [...] }`, where each chunk has `id`, `document_id`, `index` (0-based), `text`, `page` (1-based or null) and `section`. `text` is always a verbatim excerpt; `section` is the heading path for later pieces of a long Markdown section (empty otherwise) and is context, not quoted text. Render text safely.

`document.text_origin` (this endpoint only, read-only) says where the stored text came from: `extracted` (parsed from the uploaded or original file), `reconstructed` (stitched from older chunks by re-indexing; line breaks and separators between chunks are guesses), or `legacy` (stored before provenance was recorded, or the record no longer matches the stored text). The list endpoint does not include it.

## POST /api/chat

```json
{
  "message":"Agentic RAG 和普通 RAG 有什么区别？",
  "mode":"agent",
  "retrieval":"bm25",
  "top_k":4,
  "document_ids":[],
  "tools":["search_knowledge","read_chunk","list_documents"],
  "history":[{"role":"user","content":"..."},{"role":"assistant","content":"..."}]
}
```

`mode` is `agent`, `rag`, or `search`. Search is genuinely offline BM25 by default and **does not pretend to be LLM output or Agent execution**. `rag`/`agent` require a configured server-side key for the selected OpenAI/DeepSeek provider, otherwise return 503 with a helpful detail. `retrieval` is `bm25`, `vector`, or `hybrid`. `document_ids: []` means all documents. `top_k`: 1–8. `history` optional, max 12 items; frontend only sends user/assistant messages (no fake tool calls). `tools` controls the Agent tool allowlist; search_knowledge is mandatory. Browser should give user a clear request-in-progress state and preserve their input on failure. Requests may take 1–2 minutes. No fake typewriter streaming.

Response:

```json
{
  "answer":"普通 RAG 按固定流程检索，而 Agent 可按需要调用检索工具。[S1]",
  "mode":"agent",
  "model":"gpt-6.1-terra",
  "sources":[
    {"id":"S1","chunk_id":"hex-id","document_id":"hex-id","name":"02-agentic-rag.md","title":"Agent 与工具调用","chunk_index":0,"page":null,"section":"","text":"原文片段...","score":0.73,"cited":true}
  ],
  "steps":[
    {"name":"search_knowledge","label":"检索知识库","detail":"Agentic RAG","duration_ms":12,"count":4}
  ],
  "warnings":[],
  "duration_ms":1240,
  "usage":{"input_tokens":780,"output_tokens":180}
}
```

`steps` is observable tool/retrieval activity, **not chain of thought**. Source scores are retriever-specific ranking scores, not confidence. `cited` reflects whether `[Sx]` was used in the answer, not proof that every claim is correct. Search responses have `model: null`, quote excerpts, and visibly say no language model was called. Each turn owns its source IDs; show references within that message, not from unrelated turns. Incomplete/invalid model outputs stop the run with a prominent answer prefix and warnings; partial text is not a completed answer. Provider failures return a redacted 502. Retrieval-stage failures use the status carried by the error, with the reason in `detail`: 502 by default, 504 when cross-encoder reranking misses `RERANK_TIMEOUT`, 429 when every rerank seat is held by unfinished work (after a timeout this means the rerank worker is stuck and the service needs a restart); the un-reranked order is never returned instead. Refusals preserve visible refusal text, not hidden reasoning.

## Interface direction

Chinese local single-user app, brand 知屿 / KNOWLEDGE STUDIO. Warm off-white workspace, deep teal/charcoal navigation rail, restrained mint accent, clear typography, roomy cards. Three functional views: 问答工作台, 文档资料库, 连接与设置. Main workspace: heading + honest model/local status; modes Agent / RAG / 本地检索; tool/retrieval config, real document stats; conversation and helpful starter prompts; source evidence panel or per-message source cards with readable original text; actual tool execution details. A header upload button opens real file picker. Settings explain local `.env`, never ask for API secrets in the browser. Empty/error/loading states, keyboard accessible forms/dialogs, mobile layout. All icons/assets local or inline. No npm/build process required for app UI.
