"""Coverage reranking in a mixed Chinese/English candidate pool.

The reranker promises one thing: every rank keeps a passage of the same script, and
within each script the order is the plain coverage order. Pools are given best first,
the way the retriever hands them over.
"""

import asyncio
import copy
import random

import pytest
from langchain_core.embeddings import Embeddings

from app.ingest import parse_document
from app.rerank import CoverageReranker, _is_han, _normalize
from app.retrieval import Retriever
from app.store import KnowledgeStore
from app.tokenize import tokenize

EN_BEST = "Memory for context retention: short-term and long-term memory let an agent keep context."
EN_LOW = "Uvicorn serves the FastAPI application."
MEMORY_QUESTION = "智能体的记忆如何保持上下文？"


def ids(items):
    return [item["id"] for item in items]


def han(text):
    return _is_han(text, set(tokenize(text)))


def scripts(items):
    return [han(item["text"]) for item in items]


def plain_coverage(query, candidates, top_k):
    """Coverage rescoring sorted over the whole pool: the reranker before script groups."""
    terms = set(tokenize(query))
    bases = _normalize([float(item["score"]) for item in candidates])
    scored = []
    for item, base in zip(candidates, bases, strict=True):
        covered = len(terms & set(tokenize(item["text"]))) / len(terms) if terms else 0.0
        scored.append((0.4 * base + 0.6 * covered, item))
    scored.sort(key=lambda pair: -pair[0])
    return [item for _, item in scored[:top_k]]


def test_partial_chinese_matches_do_not_push_english_evidence_down():
    pool = [
        {"id": "en-best", "text": EN_BEST, "score": 0.71},
        {"id": "en-2", "text": "Episodic memory stores past interactions.", "score": 0.66},
        {"id": "zh-agent", "text": "智能体通过工具循环完成任务，直到达到停止条件。", "score": 0.58},
        {"id": "zh-chunk", "text": "切块过小会丢失上下文，重叠有成本。", "score": 0.55},
        {"id": "zh-key", "text": "保持密钥只在服务器端，不要写入前端。", "score": 0.41},
    ]
    # Sorting the whole pool is the bias: a partial Chinese match jumps over the answer.
    assert ids(plain_coverage(MEMORY_QUESTION, pool, 3)) == ["zh-agent", "en-best", "en-2"]
    assert ids(CoverageReranker().rerank(MEMORY_QUESTION, pool, 3)) == [
        "en-best",
        "en-2",
        "zh-agent",
    ]


def test_small_chinese_group_is_still_ordered_by_coverage():
    pool = [
        {"id": "en-1", "text": EN_BEST, "score": 0.74},
        {"id": "en-2", "text": "Episodic memory stores past interactions.", "score": 0.70},
        {"id": "zh-partial", "text": "切块过小会丢失上下文，重叠有成本。", "score": 0.66},
        {"id": "zh-exact", "text": "记忆用于保持上下文，分为短期记忆与长期记忆。", "score": 0.65},
        {"id": "en-3", "text": "An agent loops over tools until a stop condition.", "score": 0.52},
        {"id": "en-4", "text": EN_LOW, "score": 0.30},
    ]
    result = CoverageReranker().rerank("记忆 上下文 保持", pool, 6)
    # Two near-tied Chinese passages: the exact match takes the earlier Chinese rank,
    # which only works because scores are normalized over the pool, not inside the pair.
    assert ids(result) == ["en-1", "en-2", "zh-exact", "zh-partial", "en-3", "en-4"]


def test_a_rank_keeps_its_script_not_its_passage():
    pool = [
        {"id": "zh-top", "text": "报销流程需要主管审批。", "score": 0.80},
        {"id": "en-best", "text": "Memory lets an agent keep context across turns.", "score": 0.78},
        {"id": "en-2", "text": "Episodic memory stores interactions.", "score": 0.70},
        {"id": "zh-low", "text": "智能体的记忆负责保持上下文。", "score": 0.26},
    ]
    # zh-low ends up ahead of both English passages, by taking the rank zh-top held.
    assert ids(CoverageReranker().rerank(MEMORY_QUESTION, pool, 4)) == [
        "zh-low",
        "en-best",
        "en-2",
        "zh-top",
    ]


def test_chinese_question_with_product_names_ranks_each_script_separately():
    pool = [
        {"id": "en-other", "text": "Vector stores index embeddings for search.", "score": 0.74},
        {
            "id": "en-api",
            "text": "create_agent builds a LangChain agent; pass a checkpointer for memory.",
            "score": 0.72,
        },
        {"id": "zh-tools", "text": "LangChain 的 @tool 装饰器把函数注册为工具。", "score": 0.70},
        {
            "id": "zh-memory",
            "text": "配置记忆需要为 create_agent 提供 checkpointer。",
            "score": 0.65,
        },
        {"id": "en-low", "text": EN_LOW, "score": 0.30},
    ]
    result = CoverageReranker().rerank("LangChain 的 create_agent 如何配置记忆？", pool, 5)
    # English passages compete on the product names, Chinese passages on every term.
    assert ids(result) == ["en-api", "en-other", "zh-memory", "zh-tools", "en-low"]


def test_english_question_does_not_push_chinese_evidence_down():
    pool = [
        {"id": "zh-memory", "text": "智能体的记忆用于保持上下文，分为短期与长期。", "score": 0.72},
        {
            "id": "en-agent",
            "text": "An agent loops over tools until a stop condition.",
            "score": 0.6,
        },
        {"id": "zh-api", "text": "调用接口时把密钥放在服务器端，memory 参数可选。", "score": 0.58},
        {"id": "en-best", "text": EN_BEST, "score": 0.57},
        {"id": "en-low", "text": EN_LOW, "score": 0.30},
    ]
    query = "how does agent memory keep context"
    assert ids(plain_coverage(query, pool, 5))[:2] == ["en-best", "en-agent"]
    assert ids(CoverageReranker().rerank(query, pool, 5)) == [
        "zh-memory",
        "en-best",
        "zh-api",
        "en-agent",
        "en-low",
    ]


COMMAND_SECTION = (
    "## 启动服务\n\n```bash\nuv run uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1\n"
    "curl -s http://127.0.0.1:8000/api/health | python -m json.tool\n```"
)
QUOTED_ERRORS = "The API answers `启动服务失败` or `服务尚未启动` when uvicorn is still starting."


@pytest.mark.parametrize(
    "text,expected",
    [
        ("记忆用于保持上下文。", True),
        # Chinese heading plus a fenced command block: the prose is the heading.
        (COMMAND_SECTION, True),
        (
            "## 官方参考\n\n- [Elastic：RRF 排名融合](https://www.elastic.co/docs/reference/"
            "elasticsearch/rest-apis/reciprocal-rank-fusion)\n- [OpenAI：向量嵌入]"
            "(https://platform.openai.com/docs/guides/embeddings)",
            True,
        ),
        # A URL ends where the Chinese sentence continues without a space.
        ("FastAPI docs: https://fastapi.example.com/zh/，中文教程与部署说明都在这里。", True),
        ("Short-term memory keeps context. 短期记忆用于保持上下文。", True),
        # Nothing but code: judged on the full text, comments included.
        ("```python\n# 创建智能体并运行\nagent = create_agent(model)\n```", True),
        ("```python\nagent = create_agent(model)\nagent.invoke(state)\n```", False),
        ("Short-term and long-term memory keep context across turns.", False),
        # English prose quoting Chinese strings in backticks stays English.
        (QUOTED_ERRORS, False),
        ("Memory (记忆) keeps conversational state across turns in an agent runtime.", False),
        ("2024 10 31 404", False),
        ("", False),
    ],
)
def test_script_is_read_from_the_prose(text, expected):
    assert han(text) is expected


def test_markdown_shaped_chunks_compete_inside_their_own_script():
    pool = [
        {
            "id": "zh-notes",
            "text": "## 服务启动与配置\n\n启动服务之前要检查环境变量配置。",
            "score": 0.52,
        },
        {"id": "en-proxy", "text": "Run the server behind a reverse proxy.", "score": 0.50},
        {"id": "zh-faq", "text": "## 常见问题\n\n启动服务失败请先检查端口。", "score": 0.47},
        {"id": "zh-command", "text": COMMAND_SECTION, "score": 0.45},
        {"id": "en-errors", "text": QUOTED_ERRORS, "score": 0.40},
    ]
    result = CoverageReranker().rerank("启动服务用什么命令 uvicorn", pool, 5)
    # The command section is a Chinese passage and moves up among the Chinese ranks; the
    # English passage quoting Chinese errors only competes with the other English one.
    assert ids(result) == ["zh-notes", "en-errors", "zh-command", "zh-faq", "en-proxy"]


def test_tied_scores_and_incomplete_candidates_are_handled_deterministically():
    pool = [  # RRF ties arrive in id order, with both scripts interleaved.
        {"id": "a", "text": "报销流程", "score": 0.5},
        {"id": "b", "text": "expense policy", "score": 0.5},
        {"id": "c", "text": "记忆与 memory", "score": 0.5},
        {"id": "d", "text": "memory", "score": 0.5},
        {"id": "e", "text": "记忆", "score": 0.5},
        {"id": "f"},
        {"id": "g", "text": None, "score": None},
    ]
    before = copy.deepcopy(pool)
    reranker = CoverageReranker()
    first = reranker.rerank("记忆 memory", pool, 7)
    assert ids(first) == ["c", "d", "e", "b", "a", "f", "g"]
    assert first == reranker.rerank("记忆 memory", pool, 7)
    assert pool == before
    assert all(any(item is original for original in pool) for item in first)
    assert ids(reranker.rerank("？？？", pool, 3)) == ["a", "b", "c"]  # nothing to cover
    assert reranker.rerank("记忆", [], 3) == []


def test_each_script_keeps_its_ranks_in_plain_coverage_order():
    rng = random.Random(11)
    words = {
        True: "记忆 上下文 保持 智能体 工具 循环 切块 重叠 密钥 检索 向量 create_agent".split(),
        False: "memory context retention agent tool loop chunk overlap create_agent 404".split(),
    }
    reranker = CoverageReranker()
    for _ in range(200):
        chinese = rng.choice([0.0, 0.3, 0.5, 1.0])  # single-script pools included
        size = rng.randint(1, 16)
        # One decimal gives tied scores, six gives distinct ones.
        scores = sorted(
            (round(rng.random(), rng.choice([1, 6])) for _ in range(size)), reverse=True
        )
        pool = [
            {
                "id": str(position),
                "text": " ".join(rng.choices(words[rng.random() < chinese], k=rng.randint(1, 8))),
                "score": score,
            }
            for position, score in enumerate(scores)
        ]
        query = " ".join(rng.choices(words[True] + words[False], k=rng.randint(1, 4)))
        result = reranker.rerank(query, pool, size)
        assert scripts(result) == scripts(pool)
        # The oracle is the plain order, not the reranker run on one script alone.
        plain = plain_coverage(query, pool, size)
        for script in (True, False):
            assert [item for item in result if han(item["text"]) is script] == [
                item for item in plain if han(item["text"]) is script
            ]
        cut = rng.randint(1, size)
        assert reranker.rerank(query, pool, cut) == result[:cut]


class ScriptedEmbeddings(Embeddings):
    """Puts the English memory passages closest to the Chinese memory question."""

    VECTORS = {
        "context": [1.0, 0.05, 0.0],
        "Episodic": [0.9, 0.3, 0.0],
        "工具循环": [0.5, 0.8, 0.2],
        "切块": [0.4, 0.8, 0.3],
    }

    def embed_documents(self, texts):
        return [
            next((v for key, v in self.VECTORS.items() if key in text), [0.2, 0.3, 0.9])
            for text in texts
        ]

    def embed_query(self, text):
        return [1.0, 0.0, 0.0]


def add(store, settings, name, text):
    return store.add_document(parse_document(name, text.encode(), settings))[0]


@pytest.mark.parametrize("mode", ["vector", "hybrid"])
def test_search_keeps_the_script_the_retriever_put_at_every_rank(settings, mode):
    store = KnowledgeStore(settings.data_dir)
    add(store, settings, "memory-en.md", "# Memory\n\nMemory lets an agent keep context.")
    add(store, settings, "episodic-en.md", "# Episodic\n\nEpisodic memory stores interactions.")
    add(store, settings, "agent-zh.md", "# 智能体\n\n智能体通过工具循环保持运行。")
    add(store, settings, "chunk-zh.md", "# 切块\n\n切块过小会丢失上下文。")
    # Repeats the question's words but is far from it for the embedder.
    add(store, settings, "faq-zh.md", "# 常见问题\n\n智能体的记忆和上下文都保持在本地。")
    add(store, settings, "key-zh.md", "# 密钥\n\n保持密钥只在服务器端。")
    embedded = settings.model_copy(
        update={
            "embedding_provider": "ollama",
            "vector_min_score": 0.1 if mode == "vector" else 0.25,
        }
    )
    assert embedded.rerank_provider == "coverage"
    plain_settings = embedded.model_copy(update={"rerank_provider": "none"})

    def search(config):
        retriever = Retriever(store, config, ScriptedEmbeddings())
        return asyncio.run(retriever.search(MEMORY_QUESTION, mode=mode, top_k=6))

    retrieved, reranked = search(plain_settings), search(embedded)
    assert len(retrieved) == 6
    # Not vacuous: sorting this pool as a whole does change the script at some rank.
    assert scripts(plain_coverage(MEMORY_QUESTION, retrieved, 6)) != scripts(retrieved)
    assert scripts(reranked) == scripts(retrieved)
    assert sorted(ids(reranked)) == sorted(ids(retrieved))
    if mode == "vector":
        assert [item["name"] for item in reranked[:2]] == ["memory-en.md", "episodic-en.md"]
    else:
        # RRF, not the reranker, already ranks Chinese passages sharing words with the
        # question above the closest English passage. That is unchanged and still open.
        assert scripts(retrieved)[:2] == [True, True]
        assert reranked[2]["name"] == "memory-en.md"


def test_chinese_library_with_command_sections_ranks_as_plain_coverage(settings):
    store = KnowledgeStore(settings.data_dir)
    guide = (
        "# 部署指南\n\n## 环境变量配置\n\n部署前先配置环境变量，下面是完整示例。\n\n```bash\n"
        "export EMBEDDING_PROVIDER=ollama\nexport DEFAULT_RETRIEVAL=hybrid\nuv sync --frozen\n"
        "uv run uvicorn app.main:app\n```\n\n"
        f"{COMMAND_SECTION}\n\n## 常见问题\n\n环境变量配置错误时服务会拒绝启动；"
        "配置完成后重新启动服务即可。启动服务失败请先检查端口。\n"
    )
    notes = (
        "# 运维笔记\n\n## 服务启动与配置\n\n启动服务之前要检查环境变量配置是否完整；"
        "服务启动后观察日志，配置有误时修改环境变量再启动。\n"
    )
    add(store, settings, "部署指南.md", guide)
    add(store, settings, "运维笔记.md", notes)
    query = "启动服务用什么命令 uvicorn"
    retrieved = asyncio.run(
        Retriever(store, settings.model_copy(update={"rerank_provider": "none"})).search(
            query, top_k=10
        )
    )
    reranked = asyncio.run(Retriever(store, settings).search(query, top_k=10))
    # Every chunk of a Chinese library is Chinese, so nothing changes for it: the section
    # holding the command is promoted to the top exactly as before.
    assert all(scripts(retrieved))
    assert not retrieved[0]["text"].startswith("## 启动服务")
    assert reranked[0]["text"].startswith("## 启动服务")
    assert ids(reranked) == ids(plain_coverage(query, retrieved, 10))
