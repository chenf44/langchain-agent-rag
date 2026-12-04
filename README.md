# 知屿 · 用 LangChain 实现灵活的 Agents + RAG

> **2026-12-03 交接提示：**当前源码为 v0.3.0，部分早期安装、验证和能力描述尚未同步。请先读 [交接说明](<docs/HANDOFF.md>)，尤其是锁文件根版本、可选依赖测试、重建索引保真和数据外发边界；不要仅凭本页的“通过”记录判断企业就绪。

一个本地单用户知识库：导入资料，比较固定 RAG 与 Agent 自主检索，查看实际工具调用和原文依据。支持 **OpenAI 官方 API / DeepSeek** 切换；新配置模板选择 OpenAI，未配置密钥时可直接体验离线 BM25 检索。

> **边界先说清：**本地检索不是语言模型回答，也不是离线 Agent。Agent/RAG 已实现真实 LangChain 调用，但需要你所选提供方的有效 API Key。项目不附带密钥，不借用运行宿主的凭据，也不保证账户余额、端点可用或回答正确。

## 1. 启动

需要 Python 3.11–3.14（本次验证为 3.12），推荐 [uv](https://docs.astral.sh/uv/getting-started/installation/)。在项目目录执行：

```bash
uv sync --frozen
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
```

打开 **[http://127.0.0.1:8000](http://127.0.0.1:8000)**。首启自动导入六篇演示资料，无需 API Key、无需 Node 或前端构建。六篇资料保留首版编写内容，其中 DeepSeek 接入章节是该提供方的示例；OpenAI 的当前配置以本说明第 2 节和设置页为准。首次安装依赖需要网络，之后使用 BM25 不需要网络。

不用 uv 也可以：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

运行时数据存于项目的本地 SQLite 数据库，不保存上传文件的原始路径，也不执行文档中的代码。停止服务使用 `Ctrl+C`。8000 已占用时，指定其他端口并打开对应地址。不要用 `--host 0.0.0.0` 直接向公网暴露。

![知屿问答工作台](<docs/images/workspace-desktop.png>)

### 团队版：账号与权限（`team` 分支）

团队版默认**必须登录**才能使用。第一次启动前，在项目目录创建第一个管理员（密码在隐藏提示里输入，不会出现在命令历史中）：

```bash
uv run python -m scripts.manage_users add 你的用户名 --admin
```

| 角色 | 能做什么 |
|---|---|
| 管理员 `admin` | 提问、浏览和预览资料；导入、删除资料，载入示例 |
| 成员 `member` | 提问、浏览和预览资料（导入、删除按钮不显示，服务器也会拒绝） |

日常账号管理（目前只在服务器终端操作，网页端管理后续再加）：

```bash
uv run python -m scripts.manage_users add 张三              # 新建成员
uv run python -m scripts.manage_users list                  # 查看全部账号
uv run python -m scripts.manage_users role 张三 admin        # 改角色
uv run python -m scripts.manage_users passwd 张三            # 重置密码，并让其已有登录失效
uv run python -m scripts.manage_users disable 张三           # 停用，并让其立即退出
```

密码用 scrypt 加盐哈希保存；会话放在 HttpOnly Cookie 里，数据库只存令牌摘要，默认 7 天有效（`SESSION_DAYS`）。同一账号在同一来源连续输错 5 次密码会被锁定 10 分钟。系统会阻止停用或降级最后一个可用的管理员。通过 HTTPS 提供服务时，请设置 `SESSION_COOKIE_SECURE=true`。只给自己在本机用时，可以设 `AUTH_REQUIRED=false` 回到单用户模式。如果要把一个免登录的实例公开给访客，请同时设 `OPEN_ACCESS_ROLE=member`：访客可以检索和提问，但不能导入、载入示例或删除资料（见下文“部署到 Vercel”）。

## 2. 接入 OpenAI 官方 API

在 [OpenAI API 平台](https://platform.openai.com/api-keys) 创建你自己的 API Key，并在平台检查 API 计费与模型访问权限；不要把 ChatGPT 网页登录当作此项目的 API 凭据。

本次本机项目已创建不含密钥的 `.env`。下载源码的新环境若没有配置文件，可用下列命令从 [配置模板](<.env.example>) 安全创建（已有文件不会覆盖）：

```bash
python3 -c 'from pathlib import Path; p=Path(".env"); p.touch(mode=0o600, exist_ok=False); p.write_text(Path(".env.example").read_text())'
```

用本地编辑器设置：

```dotenv
CHAT_PROVIDER=openai
OPENAI_API_KEY=填写你自己的OpenAI密钥
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-6.1-terra
OPENAI_REASONING_EFFORT=low
OPENAI_MAX_OUTPUT_TOKENS=8192
EMBEDDING_PROVIDER=none
DEFAULT_RETRIEVAL=bm25
```

停止旧服务后按第 1 节命令重启，再选择 **普通 RAG** 或 **Agent**。只填 OpenAI Key 就能配合 BM25 使用生成问答，**不必先配置 Embedding**。

- 使用 LangChain `ChatOpenAI` + **Responses API**；不把 DeepSeek 的 `thinking` 参数发送给 OpenAI。
- 默认模型依据 [OpenAI GPT-6.1 Terra 文档](https://developers.openai.com/api/docs/models/gpt-6.1-terra)，可改为账户有权使用、支持 Responses 和工具调用的型号。不同型号的推理参数可能不同；`OPENAI_REASONING_EFFORT=auto` 表示不发送显式推理强度。
- 单次模型输出预算默认 8192，包含模型推理开销；预算不是保证的回答长度。模型调用可能产生费用，Agent 一轮可能多次调用。
- 此提供方仅允许官方 `https://api.openai.com/v1`，不自动使用其他 SDK 的 `OPENAI_API_BASE`，也不会把 OpenAI Key 转发给第三方。
- 设置 `store=false`、不依赖服务端 `previous_response_id`；工具循环所需的不透明加密状态仅在本轮回传给 OpenAI，不展示给浏览器。**这不等于服务商完全不留日志**，仍应核对平台数据保留政策。
- 服务器的 Key 只在服务端环境变量或本地 `.env` 中配置，不在聊天消息中输入。访客用自己的 Key 提问是另一条路径，见第 3 节“回答模型”。环境变量优先于配置文件，修改后须重启；浏览器“刷新配置”不会重载进程环境。
- “已配置”只表示所选提供方 Key 非空，不等于连接、模型权限或余额已验证。缺少 Key 不会自动切换到另一家服务。
- 问题、必要的对话历史和选中的片段会发送到所选模型服务；本应用显式关闭 LangSmith 外部追踪。

### 切回 DeepSeek（兼容原版）

```dotenv
CHAT_PROVIDER=deepseek
DEEPSEEK_API_KEY=填写你自己的DeepSeek密钥
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-flash
DEEPSEEK_THINKING=disabled
```

旧配置未设置 `CHAT_PROVIDER` 时仍默认 DeepSeek；新模板明确选择 OpenAI。两家使用各自的 Key，不互相回退。修改后重启服务即可，不影响现有文档索引。

## 3. 三种工作方式

| 模式 | 实际流程 | 需要什么 |
|---|---|---|
| 本地检索 | 问题 → 检索 → 展示原文摘录 | 默认 BM25 无 Key、无网络 |
| 普通 RAG | 可选历史问题改写 → 检索 → 所选模型回答 | OpenAI 或 DeepSeek Key |
| Agent | 所选模型选择工具 → 执行 → 返回证据 → 继续或回答 | 所选提供方 Key，支持 tool calling 的模型 |

Agent 的工具允许列表：

- `search_knowledge`：必选，检索用户选择范围内的资料。
- `read_chunk`：可关闭，补读本轮已检索片段的相邻上下文。
- `list_documents`：可关闭，只列出允许范围内的资料目录。

用户可以调整 top_k（1–8）、检索策略、资料范围和可选工具。模型不能任意注册工具、执行 Shell、读取文件路径或自行扩大资料范围。默认最多执行 8 次工具调用、16 个图步骤，总请求超时 120 秒。

RAG 和 Agent 由服务器模型或访客自己的 API Key 回答时，回答边生成边显示：页面请求 `POST /api/chat/stream`（server-sent events），先显示 RAG 检索到的来源和 Agent 的每次工具调用，再以纯文本逐段显示回答；生成结束后按原来的方式渲染（Markdown、引用编号、提示和来源）。“停止生成”会中断请求，服务器随之取消模型调用。流式接口在收到任何事件之前失败时，页面自动改用一次 `POST /api/chat`。事件格式见 [docs/api-contract.md](docs/api-contract.md)。

`[S1]` 等编号只指向**本轮**取得的片段。后端标记不存在的引用，界面提供完整原文；但它不会自动证明“某句话由这段原文严格支持”。检索得分也不是答案置信度。

### 回答模型：服务器、浏览器里的开源模型，或自己的 API Key

工作台“工作台配置”顶部的 **回答模型** 决定 Agent / RAG 的回答由谁生成；本地检索不调用模型，不受影响。

| 选项 | 回答在哪里生成 | 模式 | 需要什么 |
|---|---|---|---|
| 服务器模型 | 服务器 `.env` 里配置的 OpenAI / DeepSeek | Agent、RAG | 服务器已配置 Key 时才出现 |
| 浏览器模型 | 访客自己的浏览器（WebLLM + WebGPU），Qwen2.5 1.5B Instruct | 仅 RAG | 较新的桌面版 Chrome / Edge 和可用的 WebGPU；首次下载约 1 GB |
| 使用我的 API Key | OpenAI / DeepSeek / Claude 的官方接口，经本服务器转发 | Agent、RAG | 访客自己的 Key |

默认选中：服务器配置了模型时用服务器模型；否则浏览器支持 WebGPU 就选浏览器模型，再否则选“使用我的 API Key”。你选过之后页面不会替你换回去；只有服务器不再提供该选项时才会改选，并弹出提示。浏览器模型不会自动下载，必须点“下载并加载模型”。

**使用我的 API Key**

- 密钥放在每次 `/api/chat` 请求的正文里，服务器只为这一次请求构造模型对象，用完即弃：不写数据库、不写日志、不出现在任何响应或错误信息里。
- 浏览器只能选服务商（`openai` / `deepseek` / `anthropic`）和可选的模型名。接口地址是代码里的常量（`api.openai.com/v1`、`api.deepseek.com`、`api.anthropic.com`），`visitor_key` 里多出的任何字段都会被 422 拒绝；即使服务器自己的 `DEEPSEEK_BASE_URL` 指向网关，访客的 Key 也只发往官方地址。
- 服务商报错时，页面只会看到按类别固定的一句话（认证失败、额度或限流、模型不存在、超时、其他），不转发上游原文，因为上游可能回显密钥。
- 登录要求、并发上限、请求超时、Agent 步数与工具次数、输出上限照常生效；推理 / thinking 参数仍由服务器决定。OpenAI 路径沿用服务器的 Responses + 推理强度配置，访客填的模型若不支持这些参数会被服务商拒绝。
- 勾选“在这个浏览器记住密钥”才会写入 `localStorage` 的 `zhiyu.visitor-api-key` 一项；取消勾选、切换服务商、退出登录或服务器关闭此功能时立即删除。不勾选时密钥只在当前页面内存里，刷新即清除。
- 费用由密钥所属账户承担；问题、必要的历史和检索片段会发给所选服务商。

**浏览器模型**

- 服务器只做检索（`/api/chat` 的 `retrieve` 模式，与普通 RAG 的检索步骤、资料范围和 `[S1]` 编号完全相同），并把提示词一起返回；回答由浏览器里的模型生成，再按与服务器回答相同的方式以纯文本显示、核对引用编号。
- 模型是 `Qwen2.5-1.5B-Instruct-q4f16_1-MLC`；显卡不支持 `shader-f16` 时改用 `Qwen2.5-1.5B-Instruct-q4f32_1-MLC`。两个 ID 和 4096 token 的上下文窗口都取自所带运行时的模型清单（清单标注的显存需求约 1.6 GB / 1.9 GB）。
- 上下文很小，所以服务器按估算的 token 预算裁剪提示：片段按排名依次放入，放不下的只列在回答下方、不交给模型，并给出提示；问题限 600 个字符；不带对话历史，也不改写追问。
- **这是一个很弱的小模型**：只支持 RAG，可能答错、漏答，或者不标注 `[S#]`。请以回答下方列出的片段为准。
- 模型文件由浏览器直接从 `huggingface.co`（权重、分词器）和 `raw.githubusercontent.com`（编译好的模型库）下载，缓存在浏览器的 Cache Storage（`webllm/…`）里；运行时还会在 `localStorage` 写一项 `loglevel`（日志级别，不是敏感信息）。问题只发给本服务器检索，不发给这两个站点。
- 没有可用 WebGPU 时，该选项会说明原因并建议换用较新的桌面版 Chrome / Edge，或改用其他回答模型；不会被设为默认。

运行时是自带的，不走任何第三方脚本来源，并且只在访客点“下载并加载模型”时才 `import()`：

| 文件 | 来源 | 大小 | 许可 | SHA-256 |
|---|---|---|---|---|
| `app/static/vendor/web-llm/index.js` | npm `@mlc-ai/web-llm@0.2.89` 的 `lib/index.js`，未改动 | 6,822,309 字节（gzip 后约 2.3 MB） | Apache-2.0 | `2655840c7eb90cd8b310a3e3394a91fae30d20012fd8274e9291d688e88325b5` |
| `app/static/vendor/web-llm/LICENSE` | 同一个包的 `LICENSE`，未改动 | 11,726 字节 | | `87935f332472db09253871326ef23d5d6a45f4fd2e6c96772f72052866dfab0d` |

文件较大，是因为发布包把分词器和语法约束两个 WebAssembly 模块内嵌在同一个文件里，不经构建无法拆分；它只对选择浏览器模型的访客加载，相对约 1 GB 的模型可以忽略。`SHA256SUMS` 和 `VERSION` 与文件放在一起，测试会核对。

**开关与页面安全策略（CSP）**

| 变量 | 默认 | 作用 |
|---|---|---|
| `ALLOW_VISITOR_KEYS` | `true` | 是否接受访客自带 Key。关闭后带 `visitor_key` 的请求返回 403。 |
| `ALLOW_BROWSER_MODEL` | `true` | 是否提供浏览器模型和 `retrieve` 模式。关闭后返回 403，CSP 保持最严格。 |
| `BROWSER_MODEL_CONNECT_SRC` | `https://huggingface.co https://*.huggingface.co https://*.hf.co https://raw.githubusercontent.com` | 浏览器模型允许连接的下载来源。 |
| `ANTHROPIC_MODEL` / `ANTHROPIC_MAX_OUTPUT_TOKENS` | `claude-opus-5-5` / `16000` | 访客选 Claude 且未填模型名时的默认模型和输出上限。 |

两个开关默认开启，是为了让功能在新安装和公开演示上不用额外配置就能用。私有团队实例若不希望资料片段流向管理员没有选定的服务商，或想保持最严格的 CSP，请把对应开关设为 `false`。

`ALLOW_BROWSER_MODEL=false` 时的 CSP（与此前相同）：

```text
default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; font-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'; object-src 'none'
```

开启时只多出两处：`script-src` 增加 `'wasm-unsafe-eval'`（允许编译 WebAssembly，不允许 `eval` 或内联脚本），`connect-src` 增加上表的下载来源：

```text
default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self' https://huggingface.co https://*.huggingface.co https://*.hf.co https://raw.githubusercontent.com; font-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'; object-src 'none'
```

运行时在页面主线程里运行，不使用 Web Worker 或 Service Worker，所以不需要 `worker-src`。

**没有验证过的事（请勿当作已通过）**

- **没有下载过真实模型，也没有让真实模型生成过任何回答。** 开发环境访问不了 `huggingface.co`。浏览器里的流程是用一个替身运行时（报告进度、流式吐出预设文本）和伪造的 WebGPU 适配器验证的；真实运行时只验证到：在上述 CSP 下能被导入；用拦截返回的假配置和事先从 GitHub 下载的真实模型库文件，它能完成取文件和 WebAssembly 编译（去掉 `'wasm-unsafe-eval'` 则编译被拒），随后因无头浏览器没有 GPU 而停在 GPU 检测。
- 因此以下都是未经实测的判断：模型文件的实际大小（“约 1 GB”）、Hugging Face 大文件跳转到的域名是否都被 `connect-src` 覆盖（若被拦截，控制台会有 CSP 报错，把域名加进 `BROWSER_MODEL_CONNECT_SRC` 即可）、模型仓库里的文件名与 0.2.89 运行时是否匹配、各显卡上的速度和显存、主线程推理时页面的卡顿程度、回答质量、token 估算是否足够保守（超出窗口时页面会提示调小片段数）。
- **没有用真实的 Key 调用过 OpenAI、DeepSeek 或 Claude。** 访客 Key 路径全部用内存里的假服务端测试；真实服务商的报错格式、限流行为和模型兼容性没有实测。

浏览器验收脚本（自带临时服务器和假服务商，不联网）：

```bash
uv run python -m scripts.browser_answer_models                      # 需要本机 Google Chrome
uv run python -m scripts.browser_answer_models --executable-path /path/to/chromium --output shots/
```

## 4. 可选向量 / 混合检索

对话模型与 Embedding 分开配置。默认 `none` 是刻意的可运行基线，**不是伪向量或随机 Embedding**。

### A. 本地 Ollama 嵌入

自行安装并启动 [Ollama](https://ollama.com/)，然后：

```bash
ollama pull bge-m3
```

本地配置：

```dotenv
EMBEDDING_PROVIDER=ollama
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_EMBEDDING_MODEL=bge-m3
DEFAULT_RETRIEVAL=hybrid
```

重启后可选择向量或混合检索。聊天仍使用所选 OpenAI / DeepSeek 服务，**并非整个系统离线**。

### B. OpenAI / 兼容 Embedding 服务

```dotenv
EMBEDDING_PROVIDER=openai
EMBEDDING_API_KEY=该嵌入服务的独立密钥
EMBEDDING_BASE_URL=https://api.openai.com/v1
EMBEDDING_MODEL=text-embedding-3-small
DEFAULT_RETRIEVAL=hybrid
```

只填写你信任且已获授权的端点。官方 OpenAI 嵌入可在 `EMBEDDING_API_KEY` 中手工填写同一 OpenAI Key；应用不自动复用任何对话密钥。第三方 Embedding 使用该服务专用密钥，不要将 OpenAI / DeepSeek Key 发往另一家服务。非本地 HTTP 地址会被配置校验拒绝。

### C. 访客在页面上选择向量模型（自带 OpenAI Key）

工作台“工作台配置”里，“检索方式”上方有 **向量模型**：

| 选项 | 向量由谁生成 | 何时出现 |
|---|---|---|
| 不使用 | 不生成（只有关键词检索） | 始终；服务器没有配置向量模型时的默认项 |
| 服务器向量模型 | 服务器按上面 A / B 配置的服务 | 服务器配置了 `EMBEDDING_PROVIDER` 时，且为默认项 |
| text-embedding-3-small / text-embedding-3-large（列在“用我的 OpenAI API Key”分组下） | OpenAI 官方接口，用访客自己的 Key | `ALLOW_VISITOR_EMBEDDINGS` 开启时 |

选了向量模型，“检索方式”里才有向量检索（Vector）和混合检索（Hybrid）；选“不使用”就只剩关键词检索（BM25）。页面不会替访客改选：选向量模型不会自动把检索方式换成向量检索，改回“不使用”时若检索方式被迫回到关键词检索会弹出提示。本地检索、RAG、Agent（`search_knowledge` 工具）和浏览器模型的检索都使用同一个选择。

- **密钥**：与“使用我的 API Key”同一套规则。Key 只在 Vector / Hybrid 的提问里随 `/api/chat` 请求体发送，服务器只在该请求内使用，只发往 `https://api.openai.com/v1`（不受 `EMBEDDING_BASE_URL`、`OPENAI_BASE_URL` 影响），不写数据库、日志、响应或报错。如果“回答模型”已经选了 OpenAI 并填了 Key，页面直接沿用，不用再填；否则向量模型旁会出现单独的 OpenAI Key 输入框（勾选“记住”时存为浏览器里的另一个条目 `zhiyu.visitor-embedding-key`，取消勾选或退出登录即删除）。DeepSeek 和 Claude 没有 Embedding 接口，它们的 Key 不能用于向量模型。
- **只能选表里的模型**：服务商和模型来自 [app/embedding_models.py](<app/embedding_models.py>) 里的固定表，客户端只提交 `{provider, model, api_key}`，不能指定地址、维度或其他参数。以后要加一个 OpenAI 兼容的 Embedding 服务商，在表里加一行即可。
- **费用与首次耗时**：某个模型第一次用于向量检索时，检索范围内还没有向量的片段会全部用访客的 Key 发给 OpenAI（每批 32 个片段，每批完成即写入缓存）。页面在选择之前就写明这一点，并显示资料库现有的文档数、片段数和大约字数。这一步最多占用 `REQUEST_TIMEOUT` 的 80%（默认 96 秒）；资料太多做不完时返回 504，说明已完成几个片段，再次发送同一问题会从断点继续，不会重做。
- **向量缓存**：按“服务商 + 官方地址 + 模型”缓存（与服务器向量的缓存键同一格式，不含 Key），之后选择同一模型的访客直接复用，不同模型的向量互不混用。访客最多能让服务器多出表里列出的模型数（现在是 2）套向量。按满额 `MAX_TOTAL_CHUNKS=10000` 估算：内存约 61 MB + 123 MB（float32，1536 / 3072 维），SQLite 里约 0.34 GB + 0.69 GB（JSON 文本，每个片段约 34 KB / 69 KB）；这是用同维度的随机 float32 向量量出来的，不是真实向量。
- **上传后的后台向量化** 只使用服务器自己配置的 Embedding，绝不使用访客的 Key；访客模型缺的向量在下一次有人用该模型检索时补上。重建索引的命令行不受影响。
- **开关**：`ALLOW_VISITOR_EMBEDDINGS`。不设置时跟随 `ALLOW_VISITOR_KEYS`（默认开）：已经关闭访客 Key 的实例升级后不会突然开始把整库文本发给 OpenAI，公开演示站也无需新增环境变量。可以单独设为 `true` 或 `false`。**私有团队实例请考虑设为 `false`**：开启意味着任何成员都能用自己的 OpenAI 账户把检索范围内的全部资料文本发给 OpenAI，并让服务器保存对应的向量。关闭后带 `visitor_embedding` 的请求返回 403。
- **报错**：OpenAI 的报错只按类别返回固定文案，并写明是“向量模型”的问题，不会说成回答模型的 Key 有问题；状态码为 502（认证失败、模型不可用、其他）、429（额度或限流）、504（超时、单次请求内没做完），不使用 401。

**没有验证过的事**：没有用真实的 OpenAI Key 调用过 Embedding 接口（开发环境没有 Key，也连不到服务商），全部用内存里的假接口测试；真实接口的报错格式、限流、单批耗时和上面的容量估算都没有实测数据。

浏览器验收脚本（自带临时服务器和假接口，不联网）：

```bash
uv run python -m scripts.browser_embedding_models                   # 需要本机 Google Chrome
uv run python -m scripts.browser_embedding_models --executable-path /path/to/chromium --output shots/
```

**实现与代价：**首次向量检索按选定范围生成文段向量并缓存到 SQLite，可能较慢且产生费用；之后只嵌入查询和未缓存的新文段。精确余弦计算由 NumPy 完成，混合模式用 RRF 加权融合（语义权重更高、c=20）BM25 与向量排名。中文用 **jieba** 分词（保留整词，优于双字切分）。检索后可**重排（reranker）**精修 top-k：

- `RERANK_PROVIDER=coverage`（默认，零依赖）：按查询词覆盖度加权，提升同文种片段之间的精度。词面覆盖只在同一文种的片段之间比较：候选按正文分为中文与非中文两组，各组只在自己原有的名次内重排。因此每个名次上的文种不变，片段只会和同文种的片段互换位置；同一文种内部的先后与不分组的 coverage 排序完全相同。这只约束重排这一步：coverage 不判断跨语言相关性，混合检索（hybrid）中 RRF 融合本身仍会把与问题有共同词的片段排到前面，这一点尚未解决。
- `RERANK_PROVIDER=cross_encoder`：用 `bge-reranker-v2-m3` 跨语言重排，**中文提问查英文文档时把最相关的排到前面**。需 `pip install sentence-transformers`（含 torch），首次自动下载约 1GB 模型。
  - **推理预算**：推理只在一个专用线程上串行执行，不占用应用其余部分共用的线程池；等待席位数固定为 `MAX_CONCURRENT_CHATS × MAX_TOOL_CALLS`（默认 4 × 8 = 32），即问答并发上限放行的全部检索都排得进去。`RERANK_TIMEOUT`（默认 90 秒，1–300）从进入排队算起，包含排队、首次加载模型和推理；`RERANK_BATCH_SIZE`（默认 8，1–64）是每批送入模型的片段数。
  - **`RERANK_MAX_LENGTH`**（默认 1024 token，64–8192）是每个“问题 + 片段”送入模型的上限，由分词器截断，**超出的文本不参与打分**。默认值适用于默认模型和默认 `CHUNK_SIZE`；换用只有 512 个位置的模型时必须设为 `RERANK_MAX_LENGTH=512`，否则推理会失败并返回 502。内存占用大致随 `RERANK_BATCH_SIZE × RERANK_MAX_LENGTH²` 增长。
  - **失败即报错，绝不退回未重排的顺序**：重排超时返回 504（提示会区分“推理或加载未完成”与“一直排在未结束的重排后面”），席位占满返回 429，缺少依赖、加载或推理失败、模型返回的分数无效返回 502。
  - **推理无法被强行终止**：超时或请求取消后，线程在当前批次结束时才停止，期间仍占用席位；还在排队的任务会被直接跳过。正常情况下席位不会占满，**若超时之后 429 或 504 持续出现，说明推理线程卡死，只能重启服务**（日志中有 `rerank timed out` / `rerank refused`）。以上预算均未在真实模型上验证，见 [交接说明](<docs/HANDOFF.md>) 第 5 节第 6 条。

服务出错会明确报错，不偷偷退回 BM25。端点、模型变化会使用不同缓存；维度不一致会重新嵌入。模型同名但服务端权重变化无法自动检测，需自行清理/重建文档索引。

这是面向小型知识库的实现，不含 Chroma、FAISS 或近似最近邻索引。默认容量上限只是资源护栏，不是性能承诺。

## 5. 导入自己的资料

网页点击 **导入资料**，支持多文件逐个处理：

- `.md` / `.txt`：UTF-8 文本。
- `.pdf`：有文字层的 PDF，保留可用页码；不支持加密 PDF、OCR 或扫描件识别。
- 单文件默认 10 MB；另有限制页数、提取字符数、片段总量和文档数量。
- 以原始文件内容 SHA-256 去重；同内容改名不会重复导入。
- 同名但内容不同会作为不同文档保存，不会默默覆盖旧资料。请在资料库确认版本并删除不再使用的文档。
- 默认按字符分块 850、重叠 120，可配置；更改分块设置不会自动重切已有文档，需运行下面的重建索引（或删除后重新导入）。
- 默认按 **Markdown 标题结构**分块，小节整体保留、超大节拆分并带上标题上下文；纯文本/PDF 仍按段落递归分块。分块尺寸可配置。
- Markdown 的 **YAML front matter**（如 `subtopic`、`domain`、`exam_weight`、`objective`）用标准 YAML 安全解析为结构化元数据（嵌套、列表、日期、布尔都保留原意），**不混入正文片段**。不允许 YAML 别名；不是合法键值映射的块会原样保留为正文。
- **按元数据筛选**：工作台「检索范围」里可以勾选元数据取值（如 `domain` 为 `Retrieval`），只在符合的文档中检索；同一字段任一取值即可，不同字段需同时满足，并与「指定文档」取交集。筛选由服务端执行，一次算出本轮可读的文档集合，本地检索、RAG、Agent 的三个工具和浏览器模型的检索步骤都只在这个集合内进行；没有文档符合时返回固定提示，不检索、不调用模型，也不会退回全库。可筛选的只有 front matter 顶层的文本、数字、布尔值及其列表，按折叠大小写、全半角和空白后的**完全相同**匹配（`15%` 不等于 `15`，没有范围、包含或数值比较）；嵌套字段、以下划线开头的字段、超过 120 个字符的取值不可筛选。字段和取值由 `GET /api/facets` 列出，每次直接从已保存的元数据计算，没有单独的索引。
  - **没有元数据的文档不会被任何筛选选中。** 页面会写明有几篇这样的文档。旧版本导入、尚未保存元数据的文档需要先运行下面的重建索引；最早的逐行解析器保存的元数据按原样的文字匹配（例如行内列表被存成了一整个字符串 `[a, b]`），只有用 `--originals` 从原件重建才会重新解析。
  - **筛选只是缩小检索范围，不是访问权限。** 筛选条件由提问的人自己选择，也可以不带：任何已登录的用户（以及开放实例的匿名访客）仍然可以列出、预览和检索全部文档。
- 代码块里的 `#` 不会被当成标题。长章节切开后，后续片段的标题路径单独存为 `section`（检索时使用、引用时标注为“所在章节”），引用原文始终是文档里的真实文字。
- 若不想每次启动补齐演示资料，将 `SEED_SAMPLES=false`；网页“导入示例资料”可手动恢复。
- 旧版本导入的文档，或更改分块设置之后，可重建索引（只能在服务器终端运行，没有网页或 API 入口）：

  ```bash
  uv run python -m scripts.reindex --dry-run            # 先看会改什么；在临时副本上规划，不写入资料库
  uv run python -m scripts.reindex                      # 执行
  uv run python -m scripts.reindex --originals 目录      # 有原件时按原件无损重建
  ```

  - 每次运行都会核对全部文档，**只写入有差异的部分**：文字和标题路径都没变的片段保留原 ID 与已缓存的向量，没有差异时不备份、不写入，重复运行是空操作。`--force` 仅为兼容旧用法保留，没有额外效果。
  - 文本来源按优先级取：SHA-256 与库内记录一致的原件（`--originals` 目录，不含子目录；内置示例目录总会查找）→ 库内保存的全文 → 都没有时才用旧片段拼接。每篇文档的来源会被记录并显示：`extracted` 提取的全文（无损）、`legacy` 旧版本保存的全文（来源未记录）、`reconstructed` 由旧片段拼接（**有损**：片段之间的换行与分隔是推测的，重复段落可能拼错）。拼接而成的文档在预览里会有提示，只有提供原件才能变成无损。
  - PDF 页码按“每页在全文中的位置”保存，重建后仍然逐页分块；页码位置无法从现有片段证明、或重建会让片段失去页码时，该文档原样保留并在输出中说明原因，不会降级。
  - `--dry-run` 不会以可写方式打开资料库：它通过只读连接把数据库复制到系统临时目录里的一份私有副本（用后删除；资料库很大时需要相应的临时空间），启动时的补列迁移只在副本上执行，方案也在副本上算出，与正式运行算出的相同。资料库文件本身逐字节不变；只有当它处于 WAL 模式时，SQLite 可能像任何读取者一样在旁边生成 `-wal` / `-shm` 文件。正式运行则和服务启动一样打开资料库，所以旧版本留下的文件会先执行原有的补列迁移（新增列和表、切换到 WAL），这一步发生在备份之前。
  - 无法安全处理的文档同样原样保留并逐篇列出原因，其余文档照常处理；只要有文档未处理，命令以状态码 1 结束。这类情况包括：没有全文、片段也是空的；现有片段里有保存的全文中找不到的文字（重建会丢掉它，输出里会引出这段文字的开头）；全文开头的 `---` 块与已保存的元数据相同、片段里也有它（分不清是旧版重建混入的 front matter 还是文件里本来就有两个相同的块）；规划某篇文档时出现意外错误（只显示错误类型）。前三种都可以用 `--originals` 提供原件解决。
  - 输出里以 `!` 开头的行需要人看一眼：从片段开头去掉的“内嵌标题路径”会列出（最多 5 种，相同的合并计数），front matter 被移入元数据时会说明字数；这些都是推测，`--dry-run` 时核对，不对就提供原件。
  - 有内容要写入时，先在 `DATA_DIR/backups/` 生成经过校验的整库备份（`knowledge-日期-时间.sqlite3`，权限 0600，不会自动清理；其中包含账号的密码哈希，请妥善保管），然后在**一个事务**里写入全部改动，任何一步失败都不会留下半成品；写入失败时资料库保持原样，本次生成的备份会被删除（它与当前资料库相同，留着只会被误当成恢复点），上次被中断留下的 `.partial` 文件也会在下次备份前清掉。服务可以保持运行：期间若有上传或删除，本次重建放弃且不做任何修改，重新运行即可。
  - 恢复备份：停止服务，用备份文件替换 `DATA_DIR/knowledge.sqlite3`，并删除同目录下的 `knowledge.sqlite3-wal` 与 `knowledge.sqlite3-shm`（不删的话旧日志会被重新套用，恢复无效）。账号、密码与登录状态也会回到备份时刻。
  - 新增或被替换的片段需要重新向量化，会在下次语义检索时进行；`--dry-run` 的“新增”数就是要重新向量化的片段数。

文本或图像 PDF 的复杂表格、多栏、页眉可能影响提取顺序，应通过“预览”检查。当前不支持自动网页抓取、Office 文档、多人协作、登录和租户隔离。

## 6. 可先尝试的问题

- Agentic RAG 与普通 RAG 有何区别？工具循环何时停止？
- BM25 与向量如何用 RRF 融合？
- create_agent、@tool 和工具允许列表如何配合？
- DeepSeek 聊天模型与嵌入模型有什么区别？
- 引用 [S1] 能证明回答正确吗？如何防范提示注入？

在本地检索模式下，请使用完整独立问题；它不会用历史对话理解“它”“为什么”。RAG/Agent 请求会携带受限历史。对话只保留在当前页面内存，刷新会清除；文档索引保存在本地，不会随页面刷新丢失。

## 7. 测试与结构

```bash
uv run pytest -q
uv run ruff check app tests scripts
uv run ruff format --check app tests scripts
uv run python -m scripts.evaluate
# 另一个终端先启动服务，再执行浏览器验收；需要本机 Google Chrome。
# 该脚本不会登录：请对一个 AUTH_REQUIRED=false 的独立测试实例运行。
uv run python -m scripts.browser_smoke --url http://127.0.0.1:8000
# 自带临时服务、离线运行：Markdown 渲染的结构与安全（回答、来源摘录、文档预览），
# 服务器配置说明只对管理员显示，以及工作台在 1440 / 1280 / 390 px 下的布局与触控尺寸。
uv run python -m scripts.browser_presentation
# 自带临时服务、离线运行：元数据筛选在本地检索、RAG、Agent（含三个工具）和浏览器模型
# 检索中都只返回符合的文档；空范围返回固定提示且不调用模型；已消失的取值保持勾选并阻止发送。
uv run python -m scripts.browser_metadata_filter
```

评测：[`eval/`](<eval/README.md>) 有 64 个针对示例文档的问题。`uv run python -m scripts.evaluate` 离线报告检索 Recall@k 与 MRR，
`tests/test_eval_retrieval.py` 在 bm25 指标低于 [`eval/baseline.json`](<eval/baseline.json>) 0.02 以上时失败；
`--answers --yes` 用服务端模型评测回答与引用（会产生模型调用）。范围与局限见 [评测说明](<eval/README.md>)。

测试不使用真实密钥，不发外部模型请求。除了文档/API/检索测试，还用受控 `BaseChatModel` 验证真实 `create_agent` 图循环，并通过 HTTP MockTransport 验证 `ChatOpenAI` Responses 与 `ChatDeepSeek` 的工具序列化、用量及错误响应处理。这不是两家服务的真实账户验收。

2026-12-03 重新运行：**638 项后端测试通过**（`uv run --frozen pytest -q`，未安装可选的 rerank 依赖）。浏览器验证和未覆盖事项详见 [验证记录](<docs/verification.md>)。

| 模块 | 入口 |
|---|---|
| FastAPI、同源防护、请求预算 | [app/main.py](<app/main.py>) |
| 固定 RAG、真实 Agent、引用 | [app/engine.py](<app/engine.py>) |
| BM25、Embeddings、余弦、RRF | [app/retrieval.py](<app/retrieval.py>) |
| 中文 jieba 分词 | [app/tokenize.py](<app/tokenize.py>) |
| 重排 coverage / cross-encoder | [app/rerank.py](<app/rerank.py>) |
| SQLite、去重、元数据、向量缓存 | [app/store.py](<app/store.py>) |
| 解析、元数据、结构化分块 | [app/ingest.py](<app/ingest.py>) |
| 重建索引（规划、比对、备份后一次写入） | [app/reindex.py](<app/reindex.py>)、[scripts/reindex.py](<scripts/reindex.py>) |
| 服务端配置 | [app/config.py](<app/config.py>) |
| 访客自带 Key、浏览器模型的提示与预算 | [app/answer_models.py](<app/answer_models.py>) |
| 访客可选的向量模型（固定表、单次请求的选择、固定报错） | [app/embedding_models.py](<app/embedding_models.py>) |
| 前后端接口约定 | [API 契约](<docs/api-contract.md>) |
| 演示资料示例 | [Agentic RAG](<sample_docs/02-agentic-rag.md>) |

前端是本地静态 HTML/CSS/JavaScript，无第三方 CDN。技术依赖由 [pyproject.toml](<pyproject.toml>) 声明，由 [uv.lock](<uv.lock>) 锁定，并提供 [pip 依赖清单](<requirements.txt>)。进一步扩展请看 [架构说明](<docs/architecture.md>)。

## 8. 部署到 Vercel（公开演示）

仓库无需额外配置文件：Vercel 会识别 `app/main.py` 里的 FastAPI 实例，并按 `uv.lock` 安装依赖。在项目的环境变量里设置：

| 变量 | 值 | 原因 |
|---|---|---|
| `DATA_DIR` | `/tmp/zhiyu-data` | 函数的项目目录只读，只有 `/tmp` 可写。 |
| `AUTH_REQUIRED` | `false` | 账号存在 SQLite 里，而 `/tmp` 不持久，登录无法使用。 |
| `OPEN_ACCESS_ROLE` | `member` | 访客只能检索和提问，不能导入、载入示例或删除。 |
| `ALLOWED_HOSTS` | `*.vercel.app,127.0.0.1,localhost` | 默认只放行本机主机名；绑定自定义域名时把它加进来。 |

需要知道的限制：

- **数据不持久**：每个函数实例启动时把 `sample_docs/` 重新载入到自己的 `/tmp`，实例回收后即消失。这种部署只适合展示示例资料，不能当作团队知识库使用。
- **不要放私有资料**：免登录的实例上，任何能打开网址的人都能读到库里的全部内容。
- **回答模型**：不配置 `OPENAI_API_KEY` 或 `DEEPSEEK_API_KEY` 时，访客仍可用“浏览器模型”或“使用我的 API Key”（两个开关默认开启，无需额外环境变量；只读访客也能用），见第 3 节“回答模型”。要关闭，设 `ALLOW_BROWSER_MODEL=false` / `ALLOW_VISITOR_KEYS=false`。配置服务器 Key 后模型费用由服务器承担，公开站点请谨慎。
- **向量模型**：访客可以在“向量模型”里用自己的 OpenAI Key 选择 text-embedding-3-small / large（`ALLOW_VISITOR_EMBEDDINGS` 不设置时跟随 `ALLOW_VISITOR_KEYS`，所以无需新增环境变量；只读访客也能用），见第 4 节 C。向量缓存在实例自己的 `/tmp` 里，实例回收后由下一位使用该模型的访客重新生成（六篇示例资料共 36 个片段）。函数的最长执行时间如果短于 `REQUEST_TIMEOUT`，首次生成可能被平台提前中断；已完成的批次仍在缓存里，重试会继续。这一点没有在 Vercel 上实测。
- **公开站点上的访客 Key**：任何人都能借这个站点用任意 Key 调用三家服务商的官方接口（受并发上限和超时约束），也就能借它试探某个 Key 是否有效。不能接受时请关闭 `ALLOW_VISITOR_KEYS`。
- **静态文件不经过应用**：Vercel 在构建时把 `app/static/` 下的文件放到 CDN，这些响应不经过 FastAPI 中间件，也就不带应用设置的安全响应头。真正生效的 CSP 是 `/` 返回的 HTML 文档上的那一份（它由函数返回，带完整响应头）。浏览器模型的运行时因此设计成由页面 `import()` 的同源模块、在主线程运行：模块的编译和联网都受页面这份 CSP 约束，与它自己的响应头无关。如果改用 Worker，Worker 会按自己脚本响应的头取策略，在 Vercel 上等于没有策略，所以没有这样做。同理，不要让用户直接打开 `/static/index.html`。
- **流式回答**：边生成边显示依赖平台不缓冲函数的响应。如果响应被整体缓冲，回答会在生成结束后一次出现（仍然完整）；如果流式接口在收到任何事件之前失败，页面会自动改用不流式的 `POST /api/chat`。Vercel 的 Python 运行时是否原样转发流式响应，没有在 Vercel 上实测。
- **访问保护**：Vercel 新项目可能默认开启 Vercel Authentication，此时只有登录了 Vercel 的团队成员能打开。要对外公开，在项目的 Settings → Deployment Protection 里调整。

## 9. 安全与生产化边界

- 默认仅监听回环地址。团队版已有账号登录和管理员 / 成员两种角色；还没有按文档划分的访问权限（ACL）和操作审计日志。元数据筛选只是缩小检索范围，不是访问权限：不带筛选条件即可读取全部文档。
- Agent 工具只读且只面向知识库；文档和模型输出（包括浏览器模型的输出）按文本安全渲染，不执行其中脚本。
- 访客自带的 Key 会经过本服务器的内存；服务器不保存、不记录，但访客仍然需要信任这台服务器及其运营者。只应在自己信任的实例上填写。
- 提示注入不能靠一条提示词彻底消除；此处依赖窄工具权限、来源范围和密钥隔离共同降低影响。
- 文档正文、向量以及 SQLite 文件未加密。请使用系统磁盘保护，限制项目目录访问，备份前确认内容与授权。
- 删除文档会清理逻辑记录及向量，但不等于安全擦除磁盘历史/WAL/备份。
- 当前没有持久会话、多租户权限、分布式作业、企业审计、OCR、自动同步或高可用承诺。
- 生产化需补充身份认证与 ACL、资源隔离、持久会话、后台索引任务、监控、备份恢复及真实评测集。尤其恶意 PDF 应放入隔离工作进程处理，而非把本地演示直接公开提供上传。

架构设计参考 [LangChain Agents](https://docs.langchain.com/oss/python/langchain/agents)、[LangChain ChatOpenAI](https://docs.langchain.com/oss/python/integrations/chat/openai)、[OpenAI GPT-6.1 Terra](https://developers.openai.com/api/docs/models/gpt-6.1-terra) 和 [DeepSeek API](https://api-docs.deepseek.com/)。示例资料由本项目编写，不会随官方文档自动更新。
