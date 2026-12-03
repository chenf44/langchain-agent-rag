# 实现说明：把模型、检索和工具拆开

## 请求链路

```text
同源中文网页
   │
   ├─ 上传 → 文件校验 → 文本提取 → LangChain 递归分块 → SQLite
   │                                                  │
   └─ 提问 → ChatRequest（模式、范围、top_k、工具）      │
                │                                     │
                ├─ 本地检索 → Retriever ───────────────┤
                │       └─ 直接展示摘录，不调用聊天模型
                │
                ├─ RAG → 可选指代改写 → Retriever → ChatOpenAI / ChatDeepSeek → 引用校验
                │
                └─ Agent → LangChain create_agent / LangGraph 执行图
                              │             ▲
                              ├─ 选择工具 ──┤
                              └─ 知识只读工具 → RunEvidence → 最终回答 + 引用校验
```

### 为什么不是只写一个 Prompt

[RAG 与 Agent 引擎](<../app/engine.py>) 使用两种实际执行方式：固定流程直接调用检索器和模型；Agent 把工具传给 `create_agent`，由模型输出 tool calls，框架执行并将结果回传。工具调用记录来源于函数实际执行，不是前端动画或预设步骤。

本地检索路径完全不构建聊天模型。它能验证导入、匹配、文档范围及原文引用，但不能用来证明 Agent 的真实模型表现。

## 可替换点

### 对话模型

[build_model](<../app/engine.py>) 是唯一对话模型工厂，由 [Settings](<../app/config.py>) 的 `CHAT_PROVIDER` 显式选择：`openai` 使用 `ChatOpenAI`，`deepseek` 使用 `ChatDeepSeek`。旧配置缺少该字段时仍默认 DeepSeek，新模板选择 OpenAI。密钥彼此隔离，未配置当前 Key 不会自动回退。

OpenAI 官方模式固定允许 `https://api.openai.com/v1`，显式传 Key 和 URL，不继承不相关的 `OPENAI_API_BASE`。新模型的工具调用走 Responses API，`store=False`、`use_previous_response_id=False`；Agent 本轮消息保留不透明的 `reasoning.encrypted_content` 以支持无服务端存储的工具循环，不把它作为答案或日志返回。

模型回调逐次记录用量，并在 `incomplete`、输出截断或无效工具参数时停止执行。部分文本会带明确的未完成警告；拒绝内容保留为可见说明，失败响应映射为脱敏 502。模型参数仍需按账户可用型号核对；仅“兼容 OpenAI”不等于所有能力都兼容。

### 检索器

[Retriever](<../app/retrieval.py>) 返回统一片段结构：稳定 ID、文档 ID、文本、片段索引、页码和排名得分。

- BM25：英语词项保持原样，中文用 jieba 分词；本地、可复现，不依赖下载语言模型。词频在导入时算好存进 `chunks.terms`，查询时不再逐片段分词；同义词召回仍有限。
- vector：实际调用 LangChain `OpenAIEmbeddings` 或 `OllamaEmbeddings`，对同一模型空间的向量计算精确余弦。
- hybrid：两个候选列表各取前 40，用 `Σ 1/(60+rank)` 融合。融合得分不能解释成概率。

若要接入 Chroma、Qdrant、pgvector 或重排器，保留 `search()` 的输出契约即可。需额外定义权限过滤在候选召回阶段还是后过滤阶段执行，避免先泄露其他范围的文本再删结果。

### 工具

[make_tools](<../app/engine.py>) 每次请求创建绑定当前文档范围的闭包，模型不能修改 `document_ids` 或启用被禁用的工具。新增工具应依次完成：

1. 参数约束与窄功能说明。
2. 服务端工具注册及名称允许列表。
3. 范围/授权校验、时间和结果体积预算。
4. 真正执行后写活动记录；失败不能记成命中零条的成功。
5. 独立单元测试与真实 Agent 图测试。

不要把 `eval`、任意 SQL、Shell、文件路径读取或任意 URL 抓取直接作为示例工具。具有外部副作用的工具还需要确认、幂等性和审计，不能直接沿用这里的只读逻辑。

## 持久化与一致性

[KnowledgeStore](<../app/store.py>) 使用 SQLite WAL，写入以事务提交。内容 SHA-256 去重，随机 ID 与文件名无关；删除文档以外键级联删除片段和缓存。原始 PDF 二进制不留存，保留的是提取后的片段和元信息，不能用数据库恢复原 PDF。

每个进程在内存里保存一份片段与词频的索引快照，以及按单位长度存放的向量矩阵。库里任何上传、删除，以及改动了片段或元数据的重建索引，都会让 `meta.index_version` 加一，检索时发现版本变化才重建快照，所以命令行脚本或其他进程的修改也会被看到。

向量缓存按提供商、端点和模型命名空间隔离。配置了 Embedding 时，上传完成后会在后台为新文档预先生成向量；失败不影响上传，下次语义检索会补齐缺失的向量。只有补算向量时才持锁，避免同时重复支付同一批嵌入；普通查询互不排队。写入前再次确认片段仍存在。如果应用采用多 worker，补算向量的锁不是跨进程锁，仍可能重复嵌入，且每个 worker 各占一份内存索引。因此本版本推荐单 worker。

修改 chunk_size 不会迁移旧数据。重新分块需删除并重新上传，文档与片段 ID 会变化；历史回答里的片段文本可用于当时的追溯，但不保证仍是当前文档版本。

## 来源不是装饰

每轮 `RunEvidence` 按实际收到片段分配 `[S1]` 等编号，并对重复片段去重。模型返回不存在的编号会变成“来源未验证”；一个真实编号也可能支持不了对应论断，这需要人工或额外评测。

历史对话中的编号被替换成“历史引用”，避免把上一轮来源借给本轮。资料通过标注为不可信的 JSON 交给模型；JSON 是结构化边界，不是能彻底防注入的安全沙箱。

返回的 `steps` 只含工具/检索活动、输入摘要、数量和耗时，不含私有思维链。Token usage 使用提供商返回值；未返回时不编造估计值。

## 当前安全取舍

- 本地部署，无用户账户和 ACL；同源校验、Host 校验只是防护层，不是身份系统。
- 外部模型或远程嵌入是明确的数据传输边界，配置 Key 只在服务端。
- LangSmith 追踪在引擎调用域显式关闭；不把宿主环境中已有追踪配置当作本项目授权。
- 文本上传有限额、路径校验、UTF-8 检查；PDF 有页数和提取量保护，但解析器仍应在生产中隔离。
- Agent 受工具次数、图递归和总请求时间约束。没有自动联网搜索、自动执行引用里的代码或打开其中链接。
- 数据未加密，删除不是安全擦除。备份和多租户方案需另行设计。

## 验证层次

1. 纯本地：文件解析、去重、事务、BM25、范围过滤、引用编号。
2. 模拟嵌入：缓存复用、模型切换、维度错误和 RRF。
3. 真实框架、受控模型：`create_agent` → 工具 → ToolMessage → 回答；越权工具和递归上限。
4. 真实 OpenAI / DeepSeek 适配器、模拟 HTTP：请求载荷、函数参数、工具消息、加密状态往返、usage、incomplete/refusal/failed 解析。
5. 真实浏览器、本地服务：上传、检索、来源预览、提供方配置提示、删除确认、移动布局与安全渲染。
6. **待用户配置后验收：**真实 OpenAI / DeepSeek 账户请求、真实嵌入质量、实际业务资料上的回答支持率与延迟。这一步不能被离线通过率替代。

参考：[LangChain Agents](https://docs.langchain.com/oss/python/langchain/agents)、[Tools](https://docs.langchain.com/oss/python/langchain/tools)、[DeepSeek API](https://api-docs.deepseek.com/)。
