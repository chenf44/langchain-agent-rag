"""Re-index existing documents with the current metadata/chunking rules.

Usage:
    uv run python -m scripts.reindex           # only documents needing it
    uv run python -m scripts.reindex --force   # re-chunk every document

Safe to re-run: only rows missing metadata/content are processed unless --force.
Stop the running server first to avoid write contention.
"""

import argparse

from app.config import Settings
from app.reindex import reindex_all
from app.store import KnowledgeStore


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="re-chunk every document")
    args = parser.parse_args()

    settings = Settings()
    store = KnowledgeStore(settings.data_dir, settings.max_documents, settings.max_total_chunks)
    result = reindex_all(store, settings, force=args.force)
    print(f"重建索引：{result['reindexed']} 篇，跳过 {result['skipped']} 篇")
    for doc in result["documents"]:
        meta = ", ".join(f"{k}={v}" for k, v in doc["metadata"].items() if not k.startswith("_"))
        print(f"  {doc['name']}: {doc['chunks']} 片段" + (f" | {meta}" if meta else ""))


if __name__ == "__main__":
    main()
