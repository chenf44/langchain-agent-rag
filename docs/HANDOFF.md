# 知屿 · 给其他 AI 的项目交接说明

交接快照：2026-12-03；应用代码标记版本 **v0.3.0**。本次只整理说明和分享包，不变更运行服务、密钥、模型或用户资料。

## 1. 用户真正的目标

用 LangChain 实现灵活的 **Agents + RAG**，逐步建设企业知识库。当前成果是 **本地单用户原型**，不是已完成认证、权限、审计和高可用的企业平台。当前资料碰巧是 Agent 架构相关内容，不能因此把产品方向改成考试工具。

上轮本地服务快照为 14 篇文档、75 个片段：6 篇自编中文演示资料，以及 8 篇用户上传的英文资料。英文资料带 `subtopic`、`domain`、`exam_weight`、`objective`。课程/认证来源未经确认，`exam_weight=15%` 不能解读成八个小节各占考试 15%。这些用户资料、向量和数据库 **不在分享包内**；本包只包含自编演示资料。

## 2. 包里有什么 / 没有什么

包含：应用后端、静态前端、依赖声明与锁文件、全部测试、辅助脚本、设计/验证说明、演示资料、早期仅演示资料的界面截图，以及这份交接说明。

排除：真实 API Key 和本地私有环境配置、用户上传资料、SQLite 数据库/WAL、向量缓存、虚拟环境、Git 历史、HuggingFace/Ollama 模型权重、临时截图和宿主凭据。源码包不是包含私人知识的整机备份。若另一位 AI 要评估业务检索质量，请另提供经授权、脱敏的样本文档及标准问题，不要直接上传整个运行数据库。

## 3. 技术与执行路径

- Python 3.12 已用于验证；项目声明支持 Python 3.11–3.14。FastAPI、LangChain v1、LangGraph。
- SQLite 保存文档、片段、metadata 和 JSON 向量；NumPy 计算精确余弦。不是专用向量数据库，也没有 ANN 索引。
- 对话模型工厂仅实现 OpenAI / DeepSeek 两个分支。上轮本机配置为 OpenAI 官方 Responses API，`gpt-6.1-terra`；模型访问权限应在新账户上重新核对。**尚未实现 Ollama 聊天模型分支**。
- Embedding 工厂支持 `none` / OpenAI 兼容 / Ollama。上轮本地配置为 localhost Ollama `bge-m3`、默认 `vector` 检索。
- BM25 用 jieba 中文分词；混合检索两路各取前 40，按 `1/(20+rank)` 与 `2/(20+rank)` 加权 RRF 融合。
- 可选重排：`none` / `coverage` / `cross_encoder`。代码默认 coverage，上轮本机选 cross-encoder `BAAI/bge-reranker-v2-m3`，候选池 20。
- 原生 HTML/CSS/JS，服务器提供静态资源，不需要 Node 或前端打包。

| 模式 | 实际行为 |
|---|---|
| `search` 本地检索 | 召回 → 可选重排 → 原文摘录，不构建聊天模型 |
| `rag` | 有历史时可改写问题 → 召回/重排 → 聊天模型生成 |
| `agent` | 真实 `create_agent` 工具循环，调用 `search_knowledge`、`read_chunk`、`list_documents` |

资料范围由客户端选择，再由后端传入检索与工具；**不是仅前端过滤，也不是权限 ACL**。任何能访问服务的人仍没有独立的身份/授权边界。

## 4. 数据与安全边界（勿夸大）

本地 Ollama Embedding 与本地重排只表示这两个推理阶段在本机。`rag` / `agent` 仍会把问题、必要历史、检索片段和相应来源信息交给 OpenAI/DeepSeek。下载模型会访问模型仓库；首次重排加载还可能尝试联网查询元信息。当前不能宣称整个系统离线或生产级隐私合规。

已有防护：服务端配置密钥、OpenAI 官方端点校验、默认回环监听、Host/同源写请求限制、上传与 PDF 解码预算、错误脱敏、CSP、按文本渲染、只读工具允许列表、请求/工具/图预算、显式关闭 LangSmith 追踪。

这些不等于身份认证、权限隔离、恶意 PDF 沙箱或提示注入已被消除。数据未加密，删除记录也不等于安全擦除磁盘/WAL/备份。

来源 `[S1]` 按本轮实际片段分配；不存在的编号被标记，历史编号不能冒充本轮证据。**有效编号不证明该论断被原文支持**。当前返回的 `score` 是召回分数，不是重排分数或答案可信度；不同检索方式的分值不可直接比较。

## 5. 已有验证与仍需独立复核的问题

本次交接在本机已安装全部依赖的环境中重新运行：**95 项后端测试通过**，Ruff、JavaScript 语法与 `git diff --check` 通过；测试隔离了凭据、使用临时数据目录并禁止 HuggingFace 网络下载，不重跑付费问答。完整测试在干净安装下的可复现性仍受下述可选依赖耦合影响。

历史记录：使用真实 LangChain 图和 HTTP MockTransport 测试 OpenAI/DeepSeek 适配。上轮曾做真实 OpenAI RAG/Agent 调用、本地 Ollama 和 cross-encoder，以及定向浏览器验收。中文记忆问题的一次实测中，重排后前三条来源来自英文记忆文档。**这是一条探针，不是跨语言质量基准或“最相关的一定第一”的保证**。

历史桌面/390px 验收与后续快捷按钮验收不是一次覆盖全部新功能的完整无障碍验收。浏览器冒烟脚本只允许无密钥、BM25-only 实例，不应直接对已配置真实账户和私人资料的服务运行。

下面是本次整理从代码可见的待复核点，而不是已修复声明：

1. **锁文件版本不同步**：依赖声明标记 v0.3.0，而锁文件的项目根条目仍为 v0.2.0。不要把 `--frozen` 理解成它们已经一致；在隔离副本中重锁并验证。
2. **可选依赖测试耦合**：cross-encoder 单测 monkeypatch 真实 `sentence_transformers` 模块，即使使用假模型仍需要该可选依赖可导入。仅安装默认依赖不保证完整 95 项可复现。
3. **front matter 仅简化解析**：当前手写 `key: value` 解析器，不是完整 YAML safe loader；会扁平化嵌套字段，并非如注释声称的都保存在 `_raw`。结束标记正则未限定 `---` 行尾，可能误认 `---suffix`，且 `\s*` 会吞正文起始空白。多行值、转义、日期/布尔等还需专项测试。
4. **Markdown 结构解析未完备**：正则识别标题，不识别 fenced code 中的伪标题；小节会 `strip()`，大节后续片段会直接插入标题上下文。合成前缀未计入 `chunk_size`，最终片段可能超配置长度。须区分原始证据文本和用于 embedding 的上下文。
5. **旧文档重建：已改为只写差异、先备份、一次提交；无原件时的拼接仍然有损并已标注**。原先的五个问题（正常文档每次都被重建并换 chunk ID、清向量；PDF 页码被置空；front matter 混回正文；逐篇提交；没有备份）均已复现并修复，见 `tests/test_reindex.py`。**现在保证的**：每次运行核对全部文档，只写入有差异的部分，上传与重建共用同一个分块函数，所以没有差异时不备份、不写入、`index_version` 不变；标题路径和文字都相同的片段保留原行、原 ID 和已缓存的向量；PDF 每页在全文中的位置记录在新增的 `document_sources` 表里，重建后仍逐页分块，任何会让已有页码的片段失去页码的方案都被拒绝；保存的全文一律是不含 front matter 的正文，有来源记录之后不再扫描正文开头；全部改动在一个事务里写入，写入前在持有写锁的情况下用 SQLite 在线备份生成并校验整库备份（`DATA_DIR/backups/`，0600，中断时不留下看似完整的文件），期间资料库被改动则放弃且不写入；表结构只新增 `document_sources` 一张表，`documents` / `chunks` / `embeddings` 不变，改动前的代码仍可打开迁移后的文件（已用 `main` 上的旧代码实测打开、检索、上传、删除）。**仍然有损、但已标注的**：没有保存全文的旧文档只能由旧片段拼接，片段之间的换行与分隔是推测的，重复段落可能被拼错或被当成重叠吞掉，这类文档记为 `reconstructed`，命令行输出、`GET /api/documents/{id}` 的 `text_origin` 和网页预览都会标明，只有用 `--originals` 提供 SHA-256 一致的原件才能变成无损的 `extracted`；旧版重建留在全文开头的 front matter 会被移除（依据：与已保存的元数据一致，或现有片段本来就不含它），该文档同样记为 `reconstructed`；旧版重建已经抹掉页码的 PDF 无法恢复页码，除非提供原件；改动前保存的全文一律记为 `legacy`，分不清它当初是提取的还是拼接的。**不会自动处理、每次运行都会列出的**：页码位置无法从片段证明的 PDF、片段页码不完整的 PDF、无法判断开头的 `---` 块是元数据残留还是正文的 Markdown、既没有全文也没有可用片段的文档；这些文档原样保留，命令以状态码 1 结束。**需要知道的**：升级后第一次运行会按当前规则重切所有没有来源记录的文档，文字有变化的片段会失去向量并在下次语义检索时重新向量化（需要本地 Embedding 服务在线），`--dry-run` 会显示数量；用 `--originals` 重建时元数据由现在的 YAML 解析器重新解析，旧解析器存成字符串的值可能变成数字或布尔，不提供原件时已保存的元数据不会被改写；文档标题不会随重建刷新；备份包含整库和账号密码哈希，不会自动清理，恢复备份会让账号与登录状态一并回到备份时刻；`--dry-run` 不是只读打开，启动时原有的补列迁移仍会执行，且发生在备份之前；如果之后又用改动前的代码运行旧的重建脚本，它仍会抹掉页码和换 ID（新代码下次运行时会按记录恢复页码，但被换掉的 ID 和向量回不来）。**尚未验证的**：真实的旧资料库不在开发环境里，全部验证都基于手工构造的旧版数据（最早的表结构、空全文或空元数据的行、旧版重建残留、有无全文的 PDF、带内嵌标题路径的 v0.3.0 片段、已缓存的向量）。**在真实资料库上请先运行 `uv run python -m scripts.reindex --dry-run`，逐篇核对输出后再正式运行**。
6. **重排并发与取消：已加预算，真实模型下尚未验证**：cross-encoder 推理改在重排器自己的单线程执行器上串行运行，不再占用 `asyncio.to_thread` 的共享线程池（此前 BM25 同样没有有界执行槽，唯一的上游限制是问答并发信号量；Agent 一轮可并行发起多次检索）。等待席位数为 `MAX_CONCURRENT_CHATS × MAX_TOOL_CALLS`，席位只在工作线程真正结束或跳过任务时归还，所以超时和取消都不会腾出多余的执行名额。`RERANK_TIMEOUT`（默认 90 秒，含排队、加载和推理）到期返回 504，席位占满返回 429，缺依赖、加载或推理失败、分数数量不符或非有限值返回 502，均不退回未重排的顺序；加载失败不缓存，日志只记异常类型。推理按 `RERANK_BATCH_SIZE`（默认 8）分批，`RERANK_MAX_LENGTH`（默认 1024 token）由分词器截断，超出部分不参与打分。**仍然做不到的**：进行中的批次（以及正在进行的模型加载）无法中止，取消或超时后线程要到当前批次结束才停下并归还席位；`predict` 真正卡死时没有任何恢复手段，之后的请求先逐个等到超时（504），席位占满后变为 429，只能重启服务（卡死的线程也会让进程无法正常退出，可能需要强制结束）；`none` / `coverage`、BM25 和索引快照仍走共享线程池，没有执行槽；预算按进程计，多个 worker 进程会成倍占用内存。**尚未验证的**：本轮没有安装可选依赖，全部测试用假模型（`tests/test_rerank_budget.py`），没有在真实模型上运行过任何一次。需要在本机 Mac 上实测：批大小 8、长度 1024 时的实际内存占用；冷启动加载耗时是否在 `RERANK_TIMEOUT` 之内（超时后加载会在后台继续，下一次请求可用）；MPS 下推理和超长输入的行为；默认 1024 是否确实被 `bge-reranker-v2-m3` 接受，以及中文片段的真实 token 数。
7. **coverage 混语偏置：仅重排器这一步已修复**：候选按正文分为中文 / 非中文两组（先去掉代码块、行内代码和 URL，汉字词占不同词的 20% 及以上算中文）；综合分仍在整个候选池上计算，但各组只在自己原有的名次内排序。保证只有一条：每个名次上的文种不变，片段只和同文种片段互换位置，同文种内部的先后与不分组的 coverage 排序完全一致（见 `tests/test_rerank_coverage.py`）。仍未解决：哪个文种占哪个名次完全由检索器决定，混合检索的 RRF 融合本身仍会把与问题有共同词的片段排到前面，中文提问时语义最接近的英文片段仍可能排在中文片段之后；coverage 不做跨语言精排，仍需 cross-encoder；20% 是经验阈值，双语片段、带中文标题路径的短英文片段可能被划到任一组；“的/与/用”等虚词不在停用词表，仍计入覆盖；覆盖只看正文，不看标题路径。
8. **元数据还未形成筛选产品**：字段保存并通过文档 API 返回，但没有完整 metadata 筛选、索引或权限逻辑。
9. **缺少企业治理与规模验收**：无认证/租户/审计、持久会话、作业队列、版本化原件、备份恢复演练、监控告警，也没有业务标注评测集。

此处与旧说明冲突时，以实际源码为准，不要只依据历史“通过”结论。

## 6. 企业化改进方向（尚未实现）

1. 明确部署与数据分类；认证（OIDC/SSO 或受控账户）、服务端授权与 **检索期 ACL**。所有文档列表、预览、工具、缓存、导出都应服从授权，不只过滤最终答案。
2. 建立业务评测集，分别量化召回、精排、回答支持率、引用支持率、延迟和失败率。
3. 修复上节的数据迁移、解析保真、依赖复现和执行预算问题。
4. 抽象存储/检索接口，基于实际规模选择 pgvector/Qdrant 等，不因“企业级”就盲目替换。
5. 保存原件及版本、增量 chunk-hash 索引、异步作业及可恢复状态。
6. 多知识库、持久对话、用户反馈、受控外部 API、监控审计与备份恢复。

参考仓库：[rag-web-ui](https://github.com/rag-web-ui/rag-web-ui/tree/905fb04669ae6f2a0cb3690d82a547b860e80dd4)。前一轮只阅读了 README 和部分服务文件（文档处理、聊天、向量工厂、chunk record、检索 API），**没有逐字阅读整个仓库，也没有完成全仓安全对比**。可借鉴工厂接口、处理任务、原件存储和增量记录等模式，但上游的生产能力、权限覆盖和许可证应重新核查。README 同时写 Apache-2.0 与“不要商业/生产使用”；复制代码前应单独确认实际许可证及来源，而不是沿用之前的口头判断。

## 7. 新环境如何运行 / 评审

先在隔离副本中操作，不要覆盖本机运行实例。源码包不含依赖和模型，需要网络下载。由于根版本与锁文件不同步，下列安装不带 `--frozen`，会重新生成锁文件。可选重排依赖包含 torch，下载和占用较大。

```bash
# 进入解压后的项目目录
uv sync --extra rerank
uv run --extra rerank pytest -q
uv run --extra rerank ruff check app tests scripts
```

仅审阅代码不需要任何 API Key。若试运行默认模板，可不填 Key，使用 BM25 本地检索。运行本地语义检索则先在独立终端启动 Ollama，再在另一终端拉取模型：

```bash
# 终端 A（会持续运行；已运行 Ollama 时不重复启动）
ollama serve

# 终端 B
ollama pull bge-m3
```

在本地创建私有配置（已有文件不要覆盖；不要把真实 Key 发给其他 AI）：

```bash
python3 -c 'from pathlib import Path; p=Path(".env"); p.touch(mode=0o600, exist_ok=False); p.write_text(Path(".env.example").read_text())'
```

如需复现本机 B 方案，手动修改非秘密字段：

```dotenv
CHAT_PROVIDER=openai
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-6.1-terra
OPENAI_REASONING_EFFORT=low
OPENAI_MAX_OUTPUT_TOKENS=8192
EMBEDDING_PROVIDER=ollama
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_EMBEDDING_MODEL=bge-m3
DEFAULT_RETRIEVAL=vector
RERANK_PROVIDER=cross_encoder
RERANK_MODEL=BAAI/bge-reranker-v2-m3
RERANK_TOP_N=20
LANGSMITH_TRACING=false
LANGCHAIN_TRACING_V2=false
```

```bash
uv run --extra rerank uvicorn app.main:app --host 127.0.0.1 --port 8000
```

8000 已被原服务使用时，在隔离副本用另一个端口。不要直接改成公网监听；首次 cross-encoder 使用会下载模型。仅检索不调用聊天 API；RAG/Agent 需自己本地配置有效 Key，并授权相应数据外发和费用。

## 8. 代码地图

| 入口 | 职责 |
|---|---|
| [README](<../README.md>) | 安装与模式说明 |
| [配置](<../app/config.py>) | 提供方、密钥与预算校验 |
| [API](<../app/main.py>) | 路由、中间件、异常映射 |
| [引擎](<../app/engine.py>) | 固定 RAG、Agent、证据和引用 |
| [检索](<../app/retrieval.py>) | BM25、向量、加权 RRF、候选池 |
| [分词](<../app/tokenize.py>) / [重排](<../app/rerank.py>) | jieba、coverage、cross-encoder |
| [导入](<../app/ingest.py>) / [存储](<../app/store.py>) | 解析、metadata、分块、SQLite |
| [重建](<../app/reindex.py>) / [CLI](<../scripts/reindex.py>) | 旧数据重建：规划、比对、备份后一次写入；仍有损的部分见第 5 节第 5 项 |
| [接口结构](<../app/schemas.py>) / [契约](<api-contract.md>) | 请求/来源/响应 |
| [网页](<../app/static/index.html>) / [逻辑](<../app/static/app.js>) / [样式](<../app/static/styles.css>) | 页面与检索快捷切换 |
| [质量单测](<../tests/test_quality.py>) / [回归单测](<../tests/test_regressions.py>) | 新增质量能力与边界 |
| [浏览器验收](<../scripts/browser_smoke.py>) / [示例评测](<../scripts/evaluate_retrieval.py>) | 离线测试工具，不是业务质量保证 |
| [依赖](<../pyproject.toml>) / [锁文件](<../uv.lock>) / [pip 清单](<../requirements.txt>) | 安装与复现 |
| [架构说明](<architecture.md>) / [验证记录](<verification.md>) | 部分历史说明，须与源码核对 |

## 9. 可直接给另一位 AI 的评审请求

> 我正在开发面向企业的 LangChain Agents + RAG 知识库，目前是 v0.3.0 本地单用户原型。请先阅读交接说明，再实际阅读源码、测试和依赖；不要把 README 或之前 AI 的“已完成”声明当成证明。请分别评估数据解析保真、迁移安全、检索/重排质量、并发与资源预算、身份/检索期 ACL、模型数据边界和部署可复现性。每个发现给出文件与行号、影响、复现或测试方法、优先级和建议。将已实现、部分实现、未实现区分开。参考 rag-web-ui 时也需查实际实现与许可证，不凭流程图判断。先给出审查报告和分阶段计划，未确认前不要删数据、安装大型依赖、调用收费 API 或重构。包内没有我的 Key 和私人文档；不需要向我要 Key。

## 10. 2026-12-03 补记：回答模型（访客自带 Key 与浏览器模型）

工作台新增“回答模型”选择，细节见 [README](<../README.md>) 第 3 节和 [契约](<api-contract.md>)，代码在 [回答模型](<../app/answer_models.py>)：

- **使用我的 API Key**（`ALLOW_VISITOR_KEYS`，默认开）：访客的 OpenAI / DeepSeek / Claude 密钥随每次 `/api/chat` 请求发送，服务器只在该请求内使用，只发往官方地址，不保存、不记录；服务商报错只返回按类别固定的文案。登录、并发、超时和 Agent 预算不变。
- **开源模型 · 在浏览器运行**（`ALLOW_BROWSER_MODEL`，默认开）：服务器只检索（`retrieve` 模式），Qwen2.5 1.5B Instruct 经自带的 WebLLM 0.2.89 运行时在访客浏览器里生成，仅 RAG。开启时 CSP 多出 `'wasm-unsafe-eval'` 和模型下载来源。

**未验证，接手后请先实测：**

1. 没有在任何浏览器里下载过真实模型或生成过回答（开发环境访问不了 Hugging Face）；界面流程用替身运行时和伪造的 WebGPU 验证。模型实际大小、下载跳转域名是否被 CSP 放行、速度、显存和回答质量都没有实测数据。
2. 没有用真实 Key 调用过 OpenAI、DeepSeek 或 Claude；访客 Key 路径只用内存里的假服务端测试。
3. 两个开关默认开启是为公开演示做的取舍。私有团队实例上线前应决定是否关闭：访客 Key 会让成员把资料片段发给管理员未选定的服务商，浏览器模型会放宽 CSP。
4. 公开实例上，访客 Key 功能可被用来经本站向三家官方接口转发任意 Key 的请求（受并发上限约束），没有按来源的限流。

这些改动没有处理第 5 节列出的任何待复核点。

## 11. 2026-12-03 补记：访客选择向量模型

工作台新增“向量模型”选择，细节见 [README](<../README.md>) 第 4 节 C 和 [契约](<api-contract.md>)，代码在 [向量模型](<../app/embedding_models.py>) 与 [检索](<../app/retrieval.py>)：

- 选项为“不使用向量”、服务器向量模型（服务器配置了 Embedding 时）、以及用访客自己的 OpenAI Key 调用 text-embedding-3-small / text-embedding-3-large。请求体里是 `visitor_embedding {provider, model, api_key}`；服务商、官方地址和模型来自服务器上的固定表，Key 的处理与访客回答 Key 相同。
- 每个请求的向量选择只解析一次：`resolve_embedding(settings, request.visitor_embedding, request.retrieval)` 得到一个 `EmbeddingChoice`（或 `None`，表示服务器自己的 Embedding），再作为 `embedding=` 传给 `Retriever.search`。本地检索、RAG、Agent 工具和 `retrieve` 模式都走这一个入口。
- 检索器的内存向量索引从“一个”改为“每个缓存键一个”。SQLite 的 `embeddings` 表本来就以 `(chunk_id, fingerprint)` 为主键，表结构没有改动。
- 开关 `ALLOW_VISITOR_EMBEDDINGS`：不设置时跟随 `ALLOW_VISITOR_KEYS`，可单独开关。

**未验证，接手后请先实测：**

1. 没有用真实的 OpenAI Key 调用过 Embedding 接口；全部用内存里的假接口测试。真实接口的报错格式、限流、每批耗时没有实测数据。
2. 容量只是按维度推算（用随机 float32 向量量过 JSON 大小，不是真实向量）：两个模型在 10000 个片段时约占内存 184 MB、SQLite 约 1 GB。向量以 JSON 文本存储是原有做法，访客模型会让它成倍增长。
3. 首次向量化占用单次请求（最多 `REQUEST_TIMEOUT` 的 80%），做不完时返回 504 并提示重发；没有后台任务，因为访客的 Key 不能在请求结束后继续使用。大资料库上需要重发几次没有实测。
4. 私有团队实例上线前应决定是否关闭该开关：开启后任何成员都能用自己的 OpenAI 账户把检索范围内的全部资料文本发给 OpenAI。
5. 没有在 Vercel 上实测；函数时限短于 `REQUEST_TIMEOUT` 时首次向量化可能被平台中断（已完成的批次仍在缓存里）。

这些改动没有处理第 5 节列出的任何待复核点。
