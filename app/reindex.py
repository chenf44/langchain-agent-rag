"""Re-index existing documents with the current metadata/chunking rules.

Older documents (indexed before metadata + structure-aware chunking existed) are
re-processed in place: their text is reconstructed from stored chunks, YAML front
matter is extracted into metadata, and chunks are rebuilt on heading boundaries.
Document identity (id, digest, name, created_at) is preserved; chunk ids change and
their vectors are re-embedded lazily on the next semantic search.
"""

from __future__ import annotations

from app.config import Settings
from app.ingest import (
    DocumentError,
    chunk_markdown,
    chunk_plain,
    extract_front_matter,
    reconstruct_content,
)
from app.store import KnowledgeStore


def _needs_reindex(raw: dict) -> bool:
    # Documents indexed before the improvements have empty `content` and empty
    # metadata. Re-indexing is also safe/idempotent to run explicitly.
    return not raw.get("content") or not raw.get("metadata")


def reindex_document(
    store: KnowledgeStore, settings: Settings, document_id: str, *, force: bool = False
) -> dict | None:
    """Re-index one document. Returns a summary, or None if nothing was needed."""
    raw = store.raw_document(document_id)
    if raw is None:
        raise DocumentError("文档不存在或已被删除")
    if not force and not _needs_reindex(raw):
        return None

    content = raw.get("content") or reconstruct_content(
        store.chunks([document_id]), settings.chunk_overlap
    )
    metadata = dict(raw.get("metadata") or {})
    body = content
    if not metadata and raw["type"] == "md":
        metadata, body = extract_front_matter(content)

    if raw["type"] == "md":
        pieces = chunk_markdown(body, settings) if body.strip() else []
    else:
        pieces = chunk_plain(body, settings) if body.strip() else []
    if not pieces:
        raise DocumentError("重建索引未得到任何文本片段")
    chunks = [
        {"index": i, "text": text, "page": None, "section": section}
        for i, (section, text) in enumerate(pieces)
    ]
    count = store.replace_index(document_id, metadata, content, chunks)
    return {"id": document_id, "name": raw["name"], "metadata": metadata, "chunks": count}


def reindex_all(store: KnowledgeStore, settings: Settings, *, force: bool = False) -> dict:
    done, skipped = [], 0
    for doc in store.list_documents():
        summary = reindex_document(store, settings, doc["id"], force=force)
        if summary is None:
            skipped += 1
        else:
            done.append(summary)
    return {"reindexed": len(done), "skipped": skipped, "documents": done}
