# 知屿 · Agent + RAG API contract

Internal implementation contract for frontend/backend collaboration. All URLs are same-origin. No API key is ever returned to the browser. The server's own keys are never accepted from it; the only key a request may carry is a visitor's own provider key in `visitor_key` (see POST /api/chat), used for that request and never stored, logged or echoed. JSON errors use `{ "detail": "中文说明" }`. Bind the app to localhost by default.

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
    {"name":"list_documents","label":"浏览文档目录","description":"查看已导入的文档清单","required":false}
  ],
  "limits": {"upload_mb":10,"top_k":8},
  "visitor_keys": {
    "enabled": true,
    "providers": [
      {"name":"openai","label":"OpenAI","default_model":"gpt-6.1-terra"},
      {"name":"deepseek","label":"DeepSeek","default_model":"deepseek-flash"},
      {"name":"anthropic","label":"Claude","default_model":"claude-opus-5-5"}
    ]
  },
  "browser_model": {
    "enabled": true,
    "label": "Qwen2.5 1.5B Instruct",
    "model_id": "Qwen2.5-1.5B-Instruct-q4f16_1-MLC",
    "fallback_model_id": "Qwen2.5-1.5B-Instruct-q4f32_1-MLC",
    "context_window": 4096,
    "runtime": "/static/vendor/web-llm/index.js",
    "runtime_version": "0.2.89",
    "max_question_chars": 600
  },
  "embedding_models": {
    "server": null,
    "visitor": {
      "enabled": true,
      "providers": [
        {"name":"openai","label":"OpenAI","models":["text-embedding-3-small","text-embedding-3-large"]}
      ]
    },
    "library_chars": 7644
  },
  "notice": "未配置 OPENAI_API_KEY（OpenAI）；可先使用本地检索体验。"
}
```

The `chat_provider` selects `openai` or `deepseek`; `provider_label` and `api_key_env` are public display metadata, never credential values. A key for the inactive provider does not mark the selected provider configured, and no fallback occurs. With `embedding_provider` set to `openai` or `ollama`, retrieval_modes includes `vector` and `hybrid`. The `model_configured` flag only means a nonempty key for the selected provider exists; it is not a connectivity or balance check.

`visitor_keys` and `browser_model` tell the page which answer models to offer besides the server's (`model_configured`). Either is exactly `{"enabled": false}` when its switch (`ALLOW_VISITOR_KEYS`, `ALLOW_BROWSER_MODEL`) is off. They carry names and public defaults only: no endpoint, no key. `fallback_model_id` is for a WebGPU adapter without `shader-f16`. When the server has no key, `notice` also mentions the enabled alternatives.

`embedding_models` tells the page what to offer under 向量模型. `server` is `null` when `embedding_provider` is `none`, otherwise `{"provider": "openai" | "ollama", "model": "<configured model name>"}`. `visitor` lists the provider and model ids a visitor may use with their own key, or is exactly `{"enabled": false}` when `ALLOW_VISITOR_EMBEDDINGS` is off (unset, it follows `ALLOW_VISITOR_KEYS`). `library_chars` is the number of characters of chunk text in the library, so the page can say roughly how much text a first vector search would embed. No endpoint and no key appears. `retrieval_modes` keeps its meaning: what the server can do without a visitor's key.

## GET /api/documents

Returns `{ "documents": [...] }` in library order (import time, then name). Each document:

```json
{"id":"hex-id","name":"01-rag-basics.md","title":"RAG：让回答有据可查","type":"md","size":2800,"chunks":4,"created_at":"2026-12-02T03:00:00+00:00","is_sample":true,"metadata":{"domain":"Retrieval","tags":["rag"]}}
```

`metadata` is the document's YAML front matter as stored, returned verbatim (nested maps, lists and keys starting with `_` included); `{}` for a document without any.

Optional query parameter `metadata_filter`: the URL-encoded JSON of the filter object described under [Metadata filter](#metadata-filter-metadata_filter-optional). The response then lists only the matching documents, in the same order and shape; it exists so a client can preview a filter with the server's own matching rules. `{}` and `null` mean no filter.

```text
GET /api/documents?metadata_filter=%7B%22domain%22%3A%5B%22Retrieval%22%5D%7D
```

- 422 `参数格式或范围不正确：metadata_filter` when the value is not JSON, is not a valid filter, contains a repeated JSON key, when the parameter is given more than once, or when the whole percent-encoded query string is longer than 6000 bytes. The limit is on the encoded form (a CJK character takes 9 bytes), so that the request line fits behind a reverse proxy; a filter too long for a URL can still be sent to POST /api/chat. The input is never echoed.
- The filter values are part of the URL and therefore appear in the server's access log. POST /api/chat carries them in the body.
- Same sign-in rule as the unfiltered listing (401 without a session when `AUTH_REQUIRED=true`). The parameter only narrows the listing: the same caller gets every document by leaving it out.

## GET /api/facets

What can be filtered on: the filterable metadata keys and values of the library, with document counts. Same sign-in rule as GET /api/documents (401 without a session when `AUTH_REQUIRED=true`; the anonymous visitor of an open instance may read it); it is an aggregate of the `metadata` that endpoint already returns to the same callers.

```json
{
  "facets": [
    {"key":"domain","documents":2,"values":[{"value":"Retrieval","count":2}],"total_values":1},
    {"key":"tags","documents":2,"values":[{"value":"rag","count":2},{"value":"agents","count":1}],"total_values":2}
  ],
  "total_keys": 2,
  "documents": 3,
  "without_metadata": 1
}
```

- `documents` is the size of the library and `without_metadata` the number of documents with no filterable metadata at all. **No filter can ever match those documents**, so a client that offers filtering should say how many there are. Documents imported before front matter was stored have none until they are re-indexed (`scripts/reindex.py`).
- Per key: `documents` is how many documents have the key, `values` its values by descending `count` (documents having that value), `total_values` the number of distinct values. At most 30 values are listed per key and at most 30 keys; `total_values` and `total_keys` show when the listing was cut. A value that is not listed can still be used in a filter.
- Keys that group documents (some value occurs in more than one document) come first, then keys where every document has its own value (titles, free text); within each group by descending `documents`, then by name.
- Filterable are top-level scalars (text, numbers, booleans) and scalars inside a top-level list. Not listed and not matchable: nested maps, `null`, lists inside lists, keys that start with `_` (also after folding, e.g. a full-width `＿`), keys longer than 64 characters, values longer than 120 characters, and text containing control or format characters (bidi overrides, zero-width joiners, so some emoji sequences and Persian or Indic words are not filterable). One document contributes at most 200 key/value pairs, in front matter order.
- Keys and values are shown in the spelling of the first document in library order. Spellings that differ only by case, full-/half-width form or whitespace are one key or one value; a number is listed by its text (`15` and `15.0` are `"15"`, `true` is `"true"`).
- Nothing is stored for this: it is computed from `documents.metadata` on every call, so an upload, delete or re-index from any process is reflected at once.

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
  "metadata_filter":{"domain":["Retrieval"]},
  "tools":["search_knowledge","read_chunk","list_documents"],
  "history":[{"role":"user","content":"..."},{"role":"assistant","content":"..."}]
}
```

`mode` is `agent`, `rag`, `search`, or `retrieve`. Search is genuinely offline BM25 by default and **does not pretend to be LLM output or Agent execution**. `rag`/`agent` require either a configured server-side key for the selected OpenAI/DeepSeek provider or a `visitor_key`; with neither they return 503 with a helpful detail. `retrieval` is `bm25`, `vector`, or `hybrid`; the last two need the server's embedder or a `visitor_embedding`. `document_ids: []` means all documents; a non-empty list restricts the turn to those documents, and an id that does not exist returns 400. `metadata_filter` is optional and narrows that scope further (see [Metadata filter](#metadata-filter-metadata_filter-optional)). `top_k`: 1–8. `history` optional, max 12 items; frontend only sends user/assistant messages (no fake tool calls). `tools` controls the Agent tool allowlist; search_knowledge is mandatory. Browser should give user a clear request-in-progress state and preserve their input on failure. Requests may take 1–2 minutes. No fake typewriter streaming: text appears early only through the real token stream of [POST /api/chat/stream](#post-apichatstream).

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
  "usage":{"input_tokens":780,"output_tokens":180},
  "browser_prompt":null,
  "scope_documents":2
}
```

`scope_documents` is the number of documents the turn was allowed to read (selected documents ∩ metadata filter), or `null` when it was the whole library. A client that sent a restriction can check here that it was applied: unknown request fields are ignored, so a misspelled `metadata_filter` would otherwise look like success.

`steps` is observable tool/retrieval activity, **not chain of thought**. Source scores are retriever-specific ranking scores, not confidence. `cited` reflects whether `[Sx]` was used in the answer, not proof that every claim is correct. Search responses have `model: null`, quote excerpts, and visibly say no language model was called. Each turn owns its source IDs; show references within that message, not from unrelated turns. Incomplete/invalid model outputs stop the run with a prominent answer prefix and warnings; partial text is not a completed answer. Provider failures return a redacted 502. Retrieval-stage failures use the status carried by the error, with the reason in `detail`: 502 by default, 504 when cross-encoder reranking misses `RERANK_TIMEOUT`, 429 when every rerank seat is held by unfinished work (after a timeout this means the rerank worker is stuck and the service needs a restart); the un-reranked order is never returned instead. Refusals preserve visible refusal text, not hidden reasoning.

### Metadata filter (`metadata_filter`, optional)

```json
{"message":"...","mode":"rag","document_ids":[],"metadata_filter":{"domain":["Retrieval","Agent"],"level":["基础"]}}
```

An object from metadata key to a list of values. A document matches when **every** key matches (AND) and, for each key, **any** of its values matches (OR). A document that lacks a key never matches, so a filter can only narrow. There is no negation, wildcard, range, substring or numeric comparison: `"15%"` does not match `"15"`.

- Matching is exact after folding keys and values: Unicode NFKC (full-/half-width), case, and runs of whitespace. Numbers and booleans in a document's metadata match by their text (`15`, `15.0` and `"15"` are the same value; `true` matches `"TRUE"`). A filter value may itself be a JSON number or boolean and is treated the same way. Which keys and values exist is listed by GET /api/facets; a key or value that exists nowhere is valid input and matches nothing.
- Limits: at most 8 keys; 1–20 values per key; key 1–64 characters, not starting with `_`; value text 1–120 characters; no control or format characters; finite numbers only. The value of a key must be a list (a bare value is rejected). Two keys that are the same after folding (`Domain` and `domain`) are rejected. Values that are the same after folding count as one.
- Anything outside these rules returns 422 `参数格式或范围不正确：metadata_filter`, in every mode. Nothing is partly applied or silently dropped, and the input is not echoed. `null` and `{}` mean no filter. (A JSON body that repeats a key is collapsed by the JSON parser before validation, last one wins, as for every other field.)
- **Resolved once, enforced everywhere.** The server computes the turn's scope once, `document_ids` (when non-empty) ∩ documents matching the filter, and that one list is what every part of the turn may read: the search of `search`, `rag` and `retrieve`, and in `agent` mode all three tools (`search_knowledge`, `read_chunk` and its neighbouring context, `list_documents`). With vector or hybrid retrieval only chunks of that scope are embedded, including with a visitor's embedding key.
- **An empty scope stays empty.** When no document is in the scope the response is 200 with the fixed `answer` `当前检索范围和元数据筛选条件下没有任何文档，本轮没有检索，也没有调用语言模型。请调整筛选条件或检索范围后重试。`, the single warning `所选检索范围内没有符合元数据筛选的文档；系统不会自动扩大到全部文档。`, `sources: []`, `steps: []`, `model: null`, `usage: {}`, `browser_prompt: null` and `scope_documents: 0`. Nothing is retrieved or embedded and no model is called (so no rewrite call and no Agent run either). It never falls back to the whole library. The checks that precede it still apply: 503 without an answer model in `rag`/`agent`, 400 for a selected id that does not exist.
- Documents without filterable metadata (see `without_metadata` in GET /api/facets) are outside every filter. Metadata written by the first, line-based front matter parser is matched by its literal stored text: an inline list stored as the text `[a, b]` is one value, `15.0` stays `"15.0"` and `yes` stays `"yes"`. Re-indexing keeps existing metadata; only a rebuild from the original file (`--originals`) re-parses it.
- **This is a narrowing, not access control.** The caller chooses the filter and may leave it out: every signed-in user, and the anonymous visitor of an open instance, can still list every document, read any document by id and search the whole library. There is no per-user, per-role or per-document rule.

### Visitor key (`visitor_key`, optional)

```json
{"message":"...","mode":"rag","visitor_key":{"provider":"openai","api_key":"sk-...","model":"gpt-6.1-terra"}}
```

- `provider`: `openai`, `deepseek` or `anthropic`. Nothing else about the connection comes from the client: endpoints are constants (`https://api.openai.com/v1`, `https://api.deepseek.com`, `https://api.anthropic.com`), independent of the server's own base-URL settings.
- `api_key`: 8–256 printable ASCII characters without spaces. Held as a secret string, used to build one model object for this request, then dropped.
- `model`: optional, `^[A-Za-z0-9][A-Za-z0-9._:-]*$`, at most 64 characters; omitted means the provider's `default_model` from `/api/status`.
- Any other field inside `visitor_key` is rejected. Invalid provider, key or model returns 422 whose `detail` names the field only, never the value.
- Used by `rag` and `agent`; ignored by `search` and `retrieve`. When present, the server's own key is not used for that request. The response's `model` is the model actually called.
- Login, the chat semaphore (429 when full), the request timeout (504), agent step and tool budgets and output-token limits apply unchanged. Reasoning and thinking options stay server-controlled.
- `ALLOW_VISITOR_KEYS=false`: any request carrying `visitor_key` returns 403 `此实例未开启“使用我的 API Key”；请改用服务器模型或本地检索`.

Failures of the call made with the visitor's key return one fixed message per class (`{label}` is `OpenAI`, `DeepSeek` or `Claude`); upstream text is never forwarded because it can quote the key. No class uses 401, which the page reserves for an expired sign-in.

| Class | Upstream | Status | `detail` |
|---|---|---|---|
| authentication | 401, 403 | 502 | `你填写的 {label} API Key 未通过认证；请检查密钥是否完整、是否属于 {label}，以及账户状态。` |
| quota or rate limit | 429, 402 | 429 | `{label} 提示额度不足或请求过于频繁；请检查你的账户余额和速率限制后重试。` |
| model not found | 404 | 502 | `{label} 找不到所填模型，或你的 API Key 无权使用它；请检查模型名称，或留空使用默认模型。` |
| timeout | provider timeout | 504 | `{label} 响应超时；请稍后重试，或缩小问题与检索范围。` |
| other | anything else, including connection errors | 502 | `{label} 未能完成这次请求；请稍后重试或更换模型。服务商返回的详情不会转发到浏览器。` |

A failure of the Embedding service during the same request is not attributed to the visitor's answer key: the server's embedder keeps the ordinary messages, and a visitor's embedding key has its own table below.

### Visitor embedding (`visitor_embedding`, optional)

```json
{"message":"...","mode":"search","retrieval":"hybrid","visitor_embedding":{"provider":"openai","model":"text-embedding-3-small","api_key":"sk-..."}}
```

Lets a visitor run `vector` / `hybrid` retrieval with their own embedding key, in every mode (`search`, `rag`, `agent` through the `search_knowledge` tool, and `retrieve`).

- `provider` and `model` must be a row of the fixed table in `app/embedding_models.py`: today `openai` with `text-embedding-3-small` or `text-embedding-3-large`. The endpoint is the constant `https://api.openai.com/v1`, independent of `EMBEDDING_BASE_URL`, `OPENAI_BASE_URL` or anything in the server's environment. DeepSeek and Anthropic have no embeddings endpoint and are not offered.
- `api_key`: same rule as `visitor_key.api_key` (8–256 printable ASCII characters without spaces). Held as a secret string for this request only; never stored, logged or returned.
- All three fields are required and any other field (`base_url`, `dimensions`, ...) is rejected. An unknown provider or model, a malformed key or an extra field returns 422 whose `detail` names `visitor_embedding` (or the field) only, never the value.
- Independent of `visitor_key`: a request may carry either, both or neither. The page sends the same OpenAI key in both objects when the visitor's answer provider is OpenAI; the server does not copy one into the other.
- With `retrieval: "bm25"` the object is accepted and not used: no embedder is built and no provider is contacted. The page only sends it with `vector` / `hybrid`.
- `vector` / `hybrid` without `visitor_embedding` use the server's embedder; when the server has none the request returns 400 `当前不能使用该检索方式；请改用关键词检索，或先在「向量模型」中选择一个向量模型`.
- `ALLOW_VISITOR_EMBEDDINGS=false` (or unset while `ALLOW_VISITOR_KEYS=false`): any request carrying `visitor_embedding`, in any mode and with any `retrieval`, returns 403 `此实例未开启“用我的 API Key 生成向量”；请把「向量模型」改为“不使用”或“服务器向量模型”`.
- Login, the chat semaphore (429 when full), the request timeout (504) and the agent budgets apply unchanged.

Vectors are cached per fingerprint `provider:official endpoint:model` (never the key), in the `embeddings` table and in one in-memory index per fingerprint, next to the server's own. A later visitor who picks the same model pays only for embedding the question; a server configured with the same official model shares the cache. The first search with a model embeds every chunk of the selected scope that has no vector yet, 32 chunks per call, storing each batch as it completes. That work may use at most 80% of `REQUEST_TIMEOUT`, counted from the start of the request; the query embedding itself is not held to it. Background embedding after an upload uses only the server's embedder.

Failures of the embedding call made with the visitor's key return one fixed message per class (`{label}` is `OpenAI`, `{model}` the chosen model); upstream text is never forwarded. Every message starts with `向量模型：` so it cannot be mistaken for a problem with the answer key, and none uses 401.

| Class | Upstream | Status | `detail` |
|---|---|---|---|
| authentication | 401, 403 | 502 | `向量模型：用于生成向量的 {label} API Key 未通过认证；请检查它是否完整、是否属于 {label}，以及账户状态。` |
| quota or rate limit | 429, 402 | 429 | `向量模型：{label} 提示额度不足或请求过于频繁，向量没有全部生成；已完成的部分已缓存，请检查账户余额和速率限制后重试。` |
| model not found | 404 | 502 | `向量模型：{label} 找不到 {model}，或你的 API Key 无权使用它；请换一个向量模型，或改用关键词检索。` |
| timeout | provider timeout | 504 | `向量模型：{label} 的向量接口响应超时；已完成的部分已缓存，请稍后重试。` |
| other | anything else, including connection errors | 502 | `向量模型：{label} 的向量接口未能完成这次请求；请稍后重试，或改用关键词检索。服务商返回的详情不会转发到浏览器。` |
| not finished in one request | embedding budget used up | 504 | `向量模型：文档较多，这次请求的时限内只为 {done} / {total} 个片段生成了向量（{label} {model}），已缓存；请再次发送同一问题继续，或在「检索范围」中少选几篇文档。` |

Vectors of a wrong count or dimension are refused and not cached (502 `Embedding 服务返回的向量数量或维度不一致`), as for the server's embedder. In `search` mode a successful vector search with a visitor's key adds the warning `未调用对话模型；本轮向量检索用你的 OpenAI Key 调用了 {model}。`.

### Retrieve-only mode (`mode: "retrieve"`)

For the model that runs in the visitor's browser. It is the retrieval step of `rag` and nothing else: same document-scope check (400 for a deleted or unknown id), same `metadata_filter` handling (an empty scope returns the fixed answer with `browser_prompt: null`, so nothing is generated), same `[S1]` numbering, same `steps` entry, same `retrieval`/`top_k` handling (including `visitor_embedding`) and the same route guards as every chat request. No chat model is built, `history` is not used (a warning says so when it is sent) and the question is limited to 600 characters (400 `浏览器模型的上下文很小，问题请控制在 600 个字符以内`). `ALLOW_BROWSER_MODEL=false` returns 403 `此实例未开启浏览器模型；请改用其他回答模型或本地检索`. It was made a mode of this endpoint rather than a second endpoint so that scope, limits and error mapping cannot drift apart.

Response: the usual shape with `mode: "retrieve"`, `model: null`, `usage: {}`, every source `cited: false`, and:

```json
{
  "answer": "",
  "browser_prompt": {
    "messages": [{"role":"system","content":"..."},{"role":"user","content":"资料：\n[S1] 标题\n原文...\n\n问题：...\n请只依据上面的资料回答，并在句子后标注来源编号。"}],
    "max_tokens": 640,
    "temperature": 0.2,
    "context_window": 4096,
    "included_sources": ["S1","S2"],
    "truncated_sources": [],
    "unverified_marker": "[来源未验证]",
    "unknown_citation_warning": "模型生成了不存在的引用编号，已标记为“来源未验证”。",
    "uncited_warning": "浏览器模型没有在回答中标注来源编号；请对照下方列出的检索片段核对，不能视为已验证的回答依据。"
  }
}
```

The prompt is plain text and is cut to an estimated 3200 tokens (the server has no tokenizer for the model, so the estimate is deliberately high: 1.2 per non-ASCII character, 0.35 per ASCII letter or space, 1 per other ASCII character), leaving room for `max_tokens` inside the 4096-token window. Passages enter in rank order; the first one that does not fit is truncated if a useful part fits, and the rest are left out. `sources` still lists every retrieved passage in full; `included_sources` says which ones the model saw, and a warning explains any omission. The browser passes `messages`, `max_tokens` and `temperature` to the runtime, then applies the citation check itself: an `[Sx]` outside `included_sources` becomes `unverified_marker` plus `unknown_citation_warning`, and an answer citing nothing gets `uncited_warning`. With no evidence, `browser_prompt` is `null` and `answer` is the same fixed text `rag` returns, so nothing is generated. Other modes always return `browser_prompt: null`.

## POST /api/chat/stream

The same turn as POST /api/chat, delivered as server-sent events while it is generated. Same request body, same route guards (sign-in, `ALLOW_VISITOR_KEYS`, `ALLOW_VISITOR_EMBEDDINGS`, `ALLOW_BROWSER_MODEL`, the chat semaphore, `REQUEST_TIMEOUT`, document scope, `metadata_filter`, validation) and the same code path in the engine; POST /api/chat is unchanged. The page uses this endpoint for `rag` and `agent` answered by the server model or a visitor key, and the browser model keeps using POST /api/chat with `mode: "retrieve"`.

Failures found before any work starts are plain JSON errors exactly as from POST /api/chat: 401, 403 (including a refused `visitor_embedding`), 422, 429 (no free slot), 400 (unknown document id, a retrieval mode without an embedder) and 503 (no server model). Otherwise the response is `200` with `Content-Type: text/event-stream`, `Cache-Control: no-store` and `X-Accel-Buffering: no`. Each event is `event: <name>` plus one `data:` line of JSON, followed by a blank line:

| Event | When | `data` |
|---|---|---|
| `sources` | `rag`, once, right after retrieval (before any text) | `{"sources": [Source, ...]}` as in the final response, all `cited: false` |
| `step` | `agent`, once per tool call as it completes | one entry of the final `steps` list |
| `delta` | as the model writes answer text | `{"text": "..."}`; text blocks only, never reasoning or tool arguments |
| `final` | the turn finished | exactly the JSON POST /api/chat returns (citations checked, warnings, usage) |
| `error` | the turn failed after streaming began | `{"status": <the status POST /api/chat would use>, "detail": "<the same fixed message>"}` |

The stream ends after `final` or `error`; exactly one of them is sent. `final` replaces everything shown so far: deltas are the raw model text, so an unknown `[S999]` is only marked `[来源未验证]` in `final`, and an incomplete or refused answer shows its partial text as deltas and then the fixed explanation in `final`. In `agent` mode a model may write a sentence before it calls a tool; that text is streamed too but is not part of the answer, so a client clears its draft on each `step` (the deltas after the last `step` are the answer). `search` and `retrieve`, and a turn whose scope is empty, send only `final`. While nothing else is sent, a comment line `: keep-alive` follows every 15 seconds. A visitor's key, the server's keys and provider error text never appear in the stream. When the client disconnects, the model call is cancelled and the chat slot is released; `REQUEST_TIMEOUT` covers the whole stream and then sends `error` with 504.

Without a listener the engine makes the same single non-streamed model request as before; with this endpoint the model is called in streaming mode (`astream` for `rag`, the LangGraph agent's message stream for `agent`). Only scripted fakes are tested here; the streaming behaviour of the real OpenAI, DeepSeek and Claude endpoints has not been verified against those services.

## Content-Security-Policy

Sent on every response the application serves. With `ALLOW_BROWSER_MODEL=false`:

```text
default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; font-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'; object-src 'none'
```

With `ALLOW_BROWSER_MODEL=true` (default) and the default `BROWSER_MODEL_CONNECT_SRC`:

```text
default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self' https://huggingface.co https://*.huggingface.co https://*.hf.co https://raw.githubusercontent.com; font-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'; object-src 'none'
```

`BROWSER_MODEL_CONNECT_SRC` must be space-separated `https://host` sources (a leading `*.` is allowed; no bare wildcard, path, scheme other than https, or keyword). On a host that serves `/static` from a CDN without application headers, the policy that governs the page is the one on the document returned by `/`; the model runtime is a same-origin module imported by that page and runs on its main thread, so it is governed by that policy too.

## Interface direction

Chinese knowledge-base app, brand 知屿; runs as a private team instance or a public read-only demo, so the page never claims that data is local. No taglines: each view has one plain title. Warm off-white workspace, deep teal/charcoal navigation rail, restrained mint accent, clear typography, roomy cards. Three functional views: 问答工作台, 文档资料库, 连接与设置. Main workspace: a one-line status of what answers this session; modes Agent / RAG / 本地检索; tool/retrieval config, real document stats; inside 检索范围 a metadata filter (one closed group per key, shown only when the library has filterable metadata; a chosen value is never removed by the page, and one that no longer exists stays ticked and blocks sending); conversation and helpful starter prompts; source evidence panel or per-message source cards with readable original text; actual tool execution details. A header upload button opens real file picker. Settings show what is in use to everyone and explain the server's `.env` to administrators only (collapsed), and never ask for API secrets; the only key input is the visitor's own key in the workbench's 回答模型 control (type=password, autocomplete off, kept in memory unless the visitor opts into `localStorage`). Empty/error/loading states, keyboard accessible forms/dialogs, mobile layout. All icons/assets local or inline. No npm/build process required for app UI.
