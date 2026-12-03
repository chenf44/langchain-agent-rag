"""Small local knowledge store: SQLite transactions, stable chunks, no pickle."""

import json
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from app.ingest import DocumentError, ParsedDocument, search_text
from app.tokenize import TERMS_VERSION, chunk_terms

# SQLite's default limit on bound parameters is 32766; stay far below it per query.
_ID_BATCH = 900


def _bump_index_version(conn: sqlite3.Connection) -> None:
    """Record that chunks changed, so every process rebuilds its in-memory index."""
    conn.execute(
        """INSERT INTO meta(key, value) VALUES ('index_version', '1')
           ON CONFLICT(key) DO UPDATE SET value = CAST(value AS INTEGER) + 1"""
    )


class KnowledgeStore:
    def __init__(self, data_dir: Path, max_documents: int = 500, max_chunks: int = 10_000):
        data_dir.mkdir(parents=True, exist_ok=True)
        self.path = data_dir / "knowledge.sqlite3"
        self.max_documents = max_documents
        self.max_chunks = max_chunks
        self.lock = threading.RLock()
        with self.connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    digest TEXT NOT NULL UNIQUE,
                    name TEXT NOT NULL,
                    title TEXT NOT NULL,
                    type TEXT NOT NULL,
                    size INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    is_sample INTEGER NOT NULL DEFAULT 0,
                    metadata TEXT NOT NULL DEFAULT '{}',
                    content TEXT NOT NULL DEFAULT ''
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    position INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    page INTEGER,
                    terms TEXT,
                    section TEXT NOT NULL DEFAULT '',
                    UNIQUE(document_id, position)
                );
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS embeddings (
                    chunk_id TEXT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
                    fingerprint TEXT NOT NULL,
                    vector TEXT NOT NULL,
                    PRIMARY KEY(chunk_id, fingerprint)
                );
                CREATE INDEX IF NOT EXISTS chunks_document ON chunks(document_id);
            """)
            # Lightweight migration for databases created before these columns existed.
            columns = {row[1] for row in conn.execute("PRAGMA table_info(documents)")}
            for name, ddl in (
                ("metadata", "TEXT NOT NULL DEFAULT '{}'"),
                ("content", "TEXT NOT NULL DEFAULT ''"),
            ):
                if name not in columns:
                    conn.execute(f"ALTER TABLE documents ADD COLUMN {name} {ddl}")
            # Term counts are filled lazily for chunks imported before they were stored.
            chunk_columns = {row[1] for row in conn.execute("PRAGMA table_info(chunks)")}
            if "terms" not in chunk_columns:
                conn.execute("ALTER TABLE chunks ADD COLUMN terms TEXT")
            # Heading path kept apart from the verbatim text; empty for older chunks,
            # whose text may still contain the path inline.
            if "section" not in chunk_columns:
                conn.execute("ALTER TABLE chunks ADD COLUMN section TEXT NOT NULL DEFAULT ''")
            stored = conn.execute("SELECT value FROM meta WHERE key='terms_version'").fetchone()
            if stored is None or stored[0] != str(TERMS_VERSION):
                conn.execute("UPDATE chunks SET terms=NULL")
                conn.execute(
                    "INSERT OR REPLACE INTO meta(key, value) VALUES ('terms_version', ?)",
                    (str(TERMS_VERSION),),
                )
                _bump_index_version(conn)

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.path, timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    @staticmethod
    def _document(row: sqlite3.Row | dict) -> dict:
        result = dict(row)
        result.pop("digest", None)
        result["is_sample"] = bool(result["is_sample"])
        # `content` is internal (used for re-indexing) and large; keep it out of
        # the public document shape. `metadata` is safe, small, and user-facing.
        result.pop("content", None)
        try:
            result["metadata"] = json.loads(result.get("metadata") or "{}")
        except (TypeError, json.JSONDecodeError):
            result["metadata"] = {}
        return result

    def list_documents(self, ids: list[str] | None = None) -> list[dict]:
        where = ""
        params: list[str] = []
        if ids:
            where = f"WHERE d.id IN ({','.join('?' for _ in ids)})"
            params = ids
        with self.connect() as conn:
            rows = conn.execute(
                f"""SELECT d.*, COUNT(c.id) AS chunks FROM documents d
                    LEFT JOIN chunks c ON c.document_id=d.id {where}
                    GROUP BY d.id ORDER BY d.created_at, d.name""",
                params,
            ).fetchall()
        return [self._document(row) for row in rows]

    def get_document(self, document_id: str) -> dict | None:
        docs = self.list_documents([document_id])
        return docs[0] if docs else None

    def add_document(
        self, document: ParsedDocument, *, is_sample: bool = False
    ) -> tuple[dict, bool]:
        # Tokenize before taking the write lock; this is the expensive part of BM25 indexing.
        terms = [
            json.dumps(
                chunk_terms(
                    document.title,
                    document.name,
                    search_text(chunk.get("section", ""), chunk["text"]),
                ),
                ensure_ascii=False,
            )
            for chunk in document.chunks
        ]
        with self.lock, self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute(
                "SELECT id FROM documents WHERE digest=?", (document.digest,)
            ).fetchone()
            if existing:
                result = self.get_document(existing["id"])
                assert result is not None
                return result, True
            count = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            total_chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            if count >= self.max_documents or total_chunks + len(document.chunks) > self.max_chunks:
                raise DocumentError("已达到本地知识库容量限制，请删除不再需要的资料后重试")
            document_id = uuid.uuid4().hex
            created_at = datetime.now(UTC).isoformat()
            conn.execute(
                "INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    document_id,
                    document.digest,
                    document.name,
                    document.title,
                    document.kind,
                    document.size,
                    created_at,
                    int(is_sample),
                    json.dumps(document.metadata, ensure_ascii=False),
                    document.content,
                ),
            )
            conn.executemany(
                "INSERT INTO chunks(id, document_id, position, text, page, terms, section)"
                " VALUES (?,?,?,?,?,?,?)",
                [
                    (
                        uuid.uuid4().hex,
                        document_id,
                        chunk["index"],
                        chunk["text"],
                        chunk["page"],
                        term,
                        chunk.get("section", ""),
                    )
                    for chunk, term in zip(document.chunks, terms, strict=True)
                ],
            )
            _bump_index_version(conn)
        result = self.get_document(document_id)
        assert result is not None
        return result, False

    def delete_document(self, document_id: str) -> bool:
        with self.lock, self.connect() as conn:
            deleted = conn.execute("DELETE FROM documents WHERE id=?", (document_id,)).rowcount > 0
            if deleted:
                _bump_index_version(conn)
            return deleted

    def raw_document(self, document_id: str) -> dict | None:
        """Return the document including internal `content` and parsed metadata."""
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE id=?", (document_id,)).fetchone()
        if row is None:
            return None
        result = dict(row)
        result.pop("digest", None)
        result["is_sample"] = bool(result["is_sample"])
        try:
            result["metadata"] = json.loads(result.get("metadata") or "{}")
        except (TypeError, json.JSONDecodeError):
            result["metadata"] = {}
        return result

    def replace_index(
        self, document_id: str, metadata: dict, content: str, chunks: list[dict]
    ) -> int:
        """Atomically replace a document's chunks and metadata (for re-indexing).

        Old chunks (and their cached vectors) are cascaded away; new chunks get
        fresh ids and will be re-embedded lazily. Returns the new chunk count.
        """
        with self.lock, self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            owner = conn.execute(
                "SELECT name, title FROM documents WHERE id=?", (document_id,)
            ).fetchone()
            if owner is None:
                raise DocumentError("文档不存在或已被删除")
            total = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            existing = conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE document_id=?", (document_id,)
            ).fetchone()[0]
            if total - existing + len(chunks) > self.max_chunks:
                raise DocumentError("已达到本地知识库容量限制，请删除不再需要的资料后重试")
            conn.execute("DELETE FROM chunks WHERE document_id=?", (document_id,))
            conn.executemany(
                "INSERT INTO chunks(id, document_id, position, text, page, terms, section)"
                " VALUES (?,?,?,?,?,?,?)",
                [
                    (
                        uuid.uuid4().hex,
                        document_id,
                        chunk["index"],
                        chunk["text"],
                        chunk["page"],
                        json.dumps(
                            chunk_terms(
                                owner["title"],
                                owner["name"],
                                search_text(chunk.get("section", ""), chunk["text"]),
                            ),
                            ensure_ascii=False,
                        ),
                        chunk.get("section", ""),
                    )
                    for chunk in chunks
                ],
            )
            conn.execute(
                "UPDATE documents SET metadata=?, content=? WHERE id=?",
                (json.dumps(metadata, ensure_ascii=False), content, document_id),
            )
            _bump_index_version(conn)
        return len(chunks)

    def chunks(self, document_ids: list[str] | None = None) -> list[dict]:
        where = ""
        params: list[str] = []
        if document_ids:
            where = f"WHERE c.document_id IN ({','.join('?' for _ in document_ids)})"
            params = document_ids
        with self.connect() as conn:
            rows = conn.execute(
                f"""SELECT c.id, c.document_id, c.position AS 'index', c.text, c.page,
                    c.section, d.name, d.title FROM chunks c JOIN documents d ON d.id=c.document_id
                    {where} ORDER BY d.created_at, c.position""",
                params,
            ).fetchall()
        return [dict(row) for row in rows]

    def chunk_context(self, chunk_id: str, document_ids: list[str] | None = None) -> list[dict]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT document_id, position FROM chunks WHERE id=?", (chunk_id,)
            ).fetchone()
        if row is None or (document_ids and row["document_id"] not in document_ids):
            return []
        return [
            item
            for item in self.chunks([row["document_id"]])
            if abs(item["index"] - row["position"]) <= 1
        ]

    def stats(self) -> dict[str, int]:
        with self.connect() as conn:
            return {
                "documents": conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0],
                "chunks": conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0],
            }

    def index_version(self) -> int:
        """Changes whenever any chunk is added, removed or replaced, in any process."""
        with self.connect() as conn:
            row = conn.execute("SELECT value FROM meta WHERE key='index_version'").fetchone()
        return int(row[0]) if row else 0

    def indexed_chunks(self) -> list[tuple[dict, dict[str, int]]]:
        """All chunks with their BM25 term counts, in the same order as `chunks()`.

        Chunks imported before term counts were stored are tokenized once here and
        written back, so the cost is paid on the first search after an upgrade only.
        """
        with self.connect() as conn:
            rows = conn.execute(
                """SELECT c.id, c.document_id, c.position AS 'index', c.text, c.page,
                    c.section, d.name, d.title, c.terms FROM chunks c JOIN documents d ON d.id=c.document_id
                    ORDER BY d.created_at, c.position"""
            ).fetchall()
        result, backfill = [], []
        for row in rows:
            chunk = dict(row)
            raw = chunk.pop("terms")
            if raw is None:
                terms = chunk_terms(
                    chunk["title"], chunk["name"], search_text(chunk["section"], chunk["text"])
                )
                backfill.append((json.dumps(terms, ensure_ascii=False), chunk["id"]))
            else:
                terms = json.loads(raw)
            result.append((chunk, terms))
        if backfill:
            with self.lock, self.connect() as conn:
                # Same content, so the index version is deliberately left unchanged.
                conn.executemany("UPDATE chunks SET terms=? WHERE id=?", backfill)
        return result

    def cached_vectors(
        self, fingerprint: str, chunk_ids: list[str] | None = None
    ) -> dict[str, list[float]]:
        if chunk_ids is None:
            with self.connect() as conn:
                rows = conn.execute(
                    "SELECT chunk_id, vector FROM embeddings WHERE fingerprint=?", (fingerprint,)
                ).fetchall()
            return {row["chunk_id"]: json.loads(row["vector"]) for row in rows}
        result: dict[str, list[float]] = {}
        with self.connect() as conn:
            for start in range(0, len(chunk_ids), _ID_BATCH):
                batch = chunk_ids[start : start + _ID_BATCH]
                rows = conn.execute(
                    f"""SELECT chunk_id, vector FROM embeddings WHERE fingerprint=?
                        AND chunk_id IN ({",".join("?" for _ in batch)})""",
                    [fingerprint, *batch],
                ).fetchall()
                result.update({row["chunk_id"]: json.loads(row["vector"]) for row in rows})
        return result

    def cache_vectors(self, fingerprint: str, entries: dict[str, list[float]]) -> None:
        with self.lock, self.connect() as conn:
            # A document may have been removed while its network embedding request ran.
            conn.executemany(
                """INSERT OR REPLACE INTO embeddings(chunk_id, fingerprint, vector)
                    SELECT ?, ?, ? WHERE EXISTS(SELECT 1 FROM chunks WHERE id=?)""",
                [
                    (key, fingerprint, json.dumps(value, allow_nan=False), key)
                    for key, value in entries.items()
                ],
            )
