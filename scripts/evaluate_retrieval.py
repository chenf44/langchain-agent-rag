"""Offline sample recall smoke evaluation; not a benchmark for answer correctness.

Run from project root: uv run python -m scripts.evaluate_retrieval
"""

import asyncio
import json
import tempfile
from pathlib import Path

from app.config import PROJECT_ROOT, Settings
from app.main import seed_samples
from app.retrieval import Retriever
from app.store import KnowledgeStore

CASES = [
    ("切块过小为什么会丢失条件？重叠有什么代价？", "01-rag-basics.md"),
    ("Agentic RAG 与普通 RAG 有何区别？工具循环何时停止？", "02-agentic-rag.md"),
    ("create_agent、@tool 和工具允许列表如何配合？", "03-langchain-tools.md"),
    ("BM25 与向量如何用 RRF 融合？", "04-retrieval.md"),
    ("deepseek-flash 聊天模型与嵌入模型有什么区别？密钥应放在哪里？", "05-deepseek-setup.md"),
    ("引用 S1 能证明回答正确吗？如何测试提示注入？", "06-evaluation-security.md"),
]


async def evaluate(data_dir: Path) -> dict:
    settings = Settings(
        _env_file=None,
        data_dir=data_dir,
        sample_dir=PROJECT_ROOT / "sample_docs",
        deepseek_api_key="",
        embedding_provider="none",
        default_retrieval="bm25",
        seed_samples=False,
    )
    store = KnowledgeStore(data_dir)
    seed_samples(store, settings)
    retriever = Retriever(store, settings)
    cases = []
    for question, expected in CASES:
        result = await retriever.search(question, top_k=4)
        names = [item["name"] for item in result]
        rank = names.index(expected) + 1 if expected in names else None
        cases.append({"question": question, "expected": expected, "rank": rank, "retrieved": names})
    return {
        "scope": "六条自编示例问题的文档命中冒烟测试，不是生成质量或通用召回评测",
        "retriever": "bm25",
        "top_k_chunks": 4,
        "hits": sum(case["rank"] is not None for case in cases),
        "cases": len(cases),
        "document_hit_rate_at_4": sum(case["rank"] is not None for case in cases) / len(cases),
        "mean_reciprocal_first_document_rank": sum(
            1 / case["rank"] if case["rank"] else 0 for case in cases
        )
        / len(cases),
        "results": cases,
    }


if __name__ == "__main__":
    # TemporaryDirectory uses a verified platform temporary area; never touches user data.
    with tempfile.TemporaryDirectory(prefix="zhiyu-retrieval-") as directory:
        report = asyncio.run(evaluate(Path(directory)))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["hits"] == report["cases"] else 1)
