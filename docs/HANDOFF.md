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
5. **旧文档重建不是无损恢复**：无原件时按旧片段猜重叠来拼回文本，不能保证换行与分隔符保真。PDF 重建路径把页码设为 `None`。缺少 metadata 的正常文档可能每次都重建、换 chunk ID、清向量；首次 legacy 重建仍保存含 front matter 的全文，之后强制重建会因 metadata 非空跳过提取，存在把元数据重新混入正文的代码路径。全库重建逐篇提交，不是全库原子迁移。**先备份，这些路径需修复并复测；不要把“原子写入”当作无损迁移**。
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
| [重建](<../app/reindex.py>) / [CLI](<../scripts/reindex.py>) | 旧数据重建，存在上述风险 |
| [接口结构](<../app/schemas.py>) / [契约](<api-contract.md>) | 请求/来源/响应 |
| [网页](<../app/static/index.html>) / [逻辑](<../app/static/app.js>) / [样式](<../app/static/styles.css>) | 页面与检索快捷切换 |
| [质量单测](<../tests/test_quality.py>) / [回归单测](<../tests/test_regressions.py>) | 新增质量能力与边界 |
| [浏览器验收](<../scripts/browser_smoke.py>) / [示例评测](<../scripts/evaluate_retrieval.py>) | 离线测试工具，不是业务质量保证 |
| [依赖](<../pyproject.toml>) / [锁文件](<../uv.lock>) / [pip 清单](<../requirements.txt>) | 安装与复现 |
| [架构说明](<architecture.md>) / [验证记录](<verification.md>) | 部分历史说明，须与源码核对 |

## 9. 可直接给另一位 AI 的评审请求

> 我正在开发面向企业的 LangChain Agents + RAG 知识库，目前是 v0.3.0 本地单用户原型。请先阅读交接说明，再实际阅读源码、测试和依赖；不要把 README 或之前 AI 的“已完成”声明当成证明。请分别评估数据解析保真、迁移安全、检索/重排质量、并发与资源预算、身份/检索期 ACL、模型数据边界和部署可复现性。每个发现给出文件与行号、影响、复现或测试方法、优先级和建议。将已实现、部分实现、未实现区分开。参考 rag-web-ui 时也需查实际实现与许可证，不凭流程图判断。先给出审查报告和分阶段计划，未确认前不要删数据、安装大型依赖、调用收费 API 或重构。包内没有我的 Key 和私人文档；不需要向我要 Key。
