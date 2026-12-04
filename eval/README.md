# 评测：示例语料上的检索与回答

这是一个小而可复现的评测工具，用来发现回归和明显短板，不是对知屿质量的证明。

## 数据集

[`questions.jsonl`](questions.jsonl)：64 个问题，针对 `sample_docs/` 中的 6 篇 Markdown 文档。每行字段：

| 字段 | 含义 |
| --- | --- |
| `id`, `question`, `language` | 编号、问题、`zh` / `en` |
| `type` | `factual` 25、`paraphrase` 15（不用原文措辞）、`cross_lingual` 8、`multi_doc` 8（需要两篇文档）、`unanswerable` 8（语料中没有答案） |
| `gold` | `[{document, passage}]`：`passage` 是该文档中 20–120 字符的原文子串，包含答案；无答案题为空 |
| `facts` | 1–3 个正确回答必须出现的短字符串；无答案题为空 |

英文问题 16 个（25%）。示例语料全是中文，所以每个英文问题都是跨语言的：`cross_lingual` 指问题里没有可与原文共享的拉丁词（标识符、产品名）；归入 `factual` / `multi_doc` / `unanswerable` 的英文问题则带有 `search_knowledge`、`.env`、`Chroma` 这类原文中也出现的词。

金标准按原文子串匹配片段文本（两边都把连续空白折叠成一个空格），不依赖片段 ID 或切块大小。[`tests/test_eval_retrieval.py`](../tests/test_eval_retrieval.py) 检查每段金标准确实出现在对应文档里，并且完整落在某一个片段中（否则永远无法命中）。

## 检索评测（离线、确定）

```bash
uv run python -m scripts.evaluate                          # 表格输出
uv run python -m scripts.evaluate --output report.json     # 另存完整 JSON，含每题排名与前 8 个片段
uv run python -m scripts.evaluate --types paraphrase --limit 5
```

用真实导入代码在临时目录中建库（36 个片段），对 56 个可回答问题各检索一次（top_k=8），报告 Recall@1/4/8 与 MRR（只看前 8 名，未命中记 0），按类型和语言分组。某题在 k 处命中 = 任一金标准原文出现在前 k 个片段中；`multi_doc` 另报“全部金标准”召回（两段都进入前 k；因此其 R@1 恒为 0）。bm25 总是运行；只有设置里配置了向量模型时才运行 vector 与 hybrid（会调用嵌入服务）。每种方式都比较重排 `none` 与 `coverage`。`chunk_size`、`chunk_overlap`、`rerank_top_n` 固定为代码默认值，`.env` 不影响结果。不需要任何密钥，不发网络请求（bm25）。

### 回归门槛

[`baseline.json`](baseline.json) 保存 bm25（none / coverage）的指标。`tests/test_eval_retrieval.py` 重跑 bm25 评测（约 1 秒），总体 Recall@4 或 MRR 比基线低 0.02 以上即失败。确认变化是有意的之后：

```bash
uv run python -m scripts.evaluate --write-baseline
```

并把新的 `baseline.json` 一起提交。门槛只看总体，不看分组；指标上升不会失败，也不会自动更新基线。

### 当前基线（bm25，56 题）

| 分组 | 数量 | R@1 none / coverage | R@4 | R@8 | MRR none / coverage |
| --- | ---: | --- | ---: | ---: | --- |
| 全部 | 56 | 0.554 / 0.554 | 0.696 | 0.804 | 0.635 / 0.635 |
| factual | 25 | 0.840 / 0.880 | 1.000 | 1.000 | 0.913 / 0.933 |
| paraphrase | 15 | 0.267 / 0.200 | 0.467 | 0.867 | 0.415 / 0.381 |
| cross_lingual | 8 | 0 / 0 | 0 | 0 | 0 / 0 |
| multi_doc（任一） | 8 | 0.750 / 0.750 | 0.875 | 0.875 | 0.813 / 0.813 |
| multi_doc（全部） | 8 | 0 / 0 | 0.750 | 0.750 | — |
| zh | 42 | 0.619 / 0.619 | 0.810 | 0.952 | 0.728 / 0.728 |
| en | 14 | 0.357 / 0.357 | 0.357 | 0.357 | 0.357 / 0.357 |

R@4 与 R@8 两种重排完全相同。弱点：

- **cross_lingual 全为 0**：bm25 无法连接英文问题与中文原文，大多数英文问题一个片段都检索不到。这是词法检索的预期限制，需要向量 / 混合检索来测（本环境没有嵌入服务，未测）。
- **paraphrase**：R@4 只有 0.467，R@8 0.867，换了说法后正确片段常排在第 5–8 名；`para-02`（“文本切得特别碎”）和 `para-08`（“查询超时”）在前 8 名内都没有命中。coverage 重排在这一类上略差于不重排。
- **multi_doc**：`multi-07`（英文）两段都没找到；`multi-02` 只找到工具列表那一篇，另一篇（工具输出是数据）不在前 8 名。

## 回答评测（需要模型，会花钱）

```bash
uv run python -m scripts.evaluate --answers                 # 只打印调用次数上限，不调用
uv run python -m scripts.evaluate --answers --yes --output answers.json
uv run python -m scripts.evaluate --answers --yes --types unanswerable --limit 4
```

需要服务端聊天模型（`DEEPSEEK_API_KEY`，或 `CHAT_PROVIDER=openai` 时的 `OPENAI_API_KEY`，读取环境变量与 `.env`）。每题经 `ChatEngine` 以 rag 模式回答（bm25，top_k=4，可用 `--retrieval` 改），再对有引用的回答调用一次评审。成本：**每题最多 2 次模型调用**（全部 64 题最多 128 次），运行前打印上限，没有 `--yes` 不会调用；并发上限 2。输出不包含密钥，异常只记录类型名。

| 指标 | 定义 |
| --- | --- |
| 事实覆盖 | 可回答题中 `facts` 出现在回答里的比例（忽略大小写和空白，统一短横线），按题平均 |
| 引用率 | 可回答题中至少有一个有效 `[S#]` 的比例（`finalize_citations` 认可的编号） |
| 引用金标准 | 可回答题中引用的片段包含某段金标准原文的比例 |
| 拒答率 | 无答案题中回答被判为“知识库没有”的比例；可回答题上的同一比例报告为“误拒答” |
| 忠实度 | 评审判为 `supported` 的回答占已成功解析评审的比例 |

拒答用短语表判断（见 `scripts/evaluate.py` 的 `ABSTAIN_PHRASES`，如“没有足够依据”“未提及”“does not mention”）：去掉空白、转小写后包含任一短语即算拒答。它会把正常回答里的保留语句也算作拒答，所以同时报告误拒答率。

评审：同一个聊天模型只看到问题、回答和被引用片段的原文，按严格提示返回 `{"supported": bool, "unsupported_claims": [...]}`。解析时容忍代码块和前后文字；`supported` 不是布尔值、缺字段或不是 JSON 的回复计为“无法解析”，单独统计，不计入分母；`supported: true` 但列出了不受支持陈述的按不受支持处理。没有任何有效引用的回答不送评审，单独计数。

## 没有测什么，以及局限

- 只有 6 篇文档、36 个片段，数据集很小：一个问题约等于 1.8 个百分点，0.02 的门槛大约是一个问题。
- 问题和金标准由编写评测工具的同一作者阅读文档后撰写，难免偏向作者对检索器的预期，不能代替真实用户问题和独立标注。
- `facts` 是字面匹配：回答换了说法也会算漏；英文问题的回答仍是中文，`facts` 已尽量选用中文或标识符。
- 用同一个模型做评审是弱评审：它倾向于认可自己的写法，结论需要抽样人工复核。
- 不评测 Agent 模式、多轮对话、延迟、PDF 导入、提示注入和权限范围；cross_encoder 重排需要可选依赖，未纳入。
- 回答评测在开发环境中只用脚本化的假模型测过（[`tests/test_eval_answers.py`](../tests/test_eval_answers.py)），没有对真实服务商跑过，也没有真实的回答指标数字。
