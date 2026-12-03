"""Small local knowledge store: SQLite transactions, stable chunks, no pickle."""

import hashlib
import json
import os
import sqlite3
import threading
import uuid
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple
from urllib.parse import quote

from app.facets import Facets, fold_filter, matches, stored_facets
from app.ingest import DocumentError, PageSpan, ParsedDocument, search_text
from app.tokenize import TERMS_VERSION, chunk_terms

if TYPE_CHECKING:
    from app.reindex import DocumentPlan

# SQLite's default limit on bound parameters is 32766; stay far below it per query.
_ID_BATCH = 900

# Where a document's stored text came from. `extracted`: parsed from the file itself.
# `reconstructed`: stitched from older chunks, so line breaks and separators are guesses.
# `legacy`: stored before this was recorded; it may be either.
TEXT_ORIGINS = ("extracted", "legacy", "reconstructed")
CAPACITY_MESSAGE = "已达到本地知识库容量限制，请删除不再需要的资料后重试"
LIBRARY_CHANGED_MESSAGE = "资料库在重建期间发生了变化，本次未做任何修改；请重新运行"
BACKUP_FAILED_MESSAGE = "备份未能创建或校验失败，本次未做任何修改"
BACKUP_REMOVED_MESSAGE = "资料库保持原样，本次运行生成的备份已删除（它与当前资料库完全相同）"
DATABASE_NAME = "knowledge.sqlite3"


class BackupInfo(NamedTuple):
    path: Path
    documents: int
    chunks: int
    embeddings: int


def content_digest(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8", "surrogatepass")).hexdigest()


def _valid_pages(raw: str | None, kind: str, length: int) -> list[PageSpan] | None:
    """Parse stored page spans; None when they cannot describe a text of this length."""
    try:
        items = json.loads(raw or "[]")
    except (TypeError, ValueError):
        return None
    if not isinstance(items, list) or (items and kind != "pdf"):
        return None
    spans: list[PageSpan] = []
    floor = 0
    for item in items:
        if (
            not isinstance(item, list)
            or len(item) != 3
            or any(type(value) is not int for value in item)
        ):
            return None
        page, start, end = item
        if not floor <= start <= end <= length:
            return None
        spans.append((page, start, end))
        floor = end
    return spans


def _copy_database(source: Path, target: Path) -> None:
    """Copy a live database into `target` as one self-contained, non-WAL file."""
    with (
        closing(sqlite3.connect(source, timeout=15)) as origin,
        closing(sqlite3.connect(target)) as copy,
    ):
        origin.backup(copy)
        # The copy inherits WAL mode; without this it would grow -wal/-shm files when opened.
        mode = copy.execute("PRAGMA journal_mode=DELETE").fetchone()[0]
        if str(mode).lower() != "delete":
            raise sqlite3.OperationalError(f"backup stayed in journal mode {mode}")


def copy_for_reading(source: Path, target: Path) -> None:
    """Copy a database to `target` without writing to the source file.

    The source is opened read-only, so no start-up migration and no journal-mode change
    can reach it. If it is in WAL mode SQLite may still create its `-wal` and `-shm`
    files next to it, as for any reader; the database file itself is not written.
    """
    os.close(os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
    with (
        closing(
            sqlite3.connect(f"file:{quote(str(source))}?mode=ro", uri=True, timeout=15)
        ) as origin,
        closing(sqlite3.connect(target)) as copy,
    ):
        origin.backup(copy)


def _sync_directory(directory: Path) -> None:
    """Flush a directory entry (a rename or an unlink) to disk, where the platform allows."""
    try:
        descriptor = os.open(directory, os.O_RDONLY)
    except OSError:
        return  # e.g. Windows cannot open a directory; the rename itself still happened
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


def _verify_backup(path: Path) -> tuple[int, int, int]:
    """Open the copy read-only, check it, and count documents, chunks and vectors."""
    with closing(sqlite3.connect(f"file:{quote(str(path))}?mode=ro", uri=True)) as conn:
        if [tuple(row) for row in conn.execute("PRAGMA integrity_check")] != [("ok",)]:
            raise sqlite3.DatabaseError("backup failed its integrity check")
        documents, chunks, embeddings = (
            conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in ("documents", "chunks", "embeddings")
        )
    return documents, chunks, embeddings


def _bump_index_version(conn: sqlite3.Connection) -> None:
    """Record that chunks changed, so every process rebuilds its in-memory index."""
    conn.execute(
        """INSERT INTO meta(key, value) VALUES ('index_version', '1')
           ON CONFLICT(key) DO UPDATE SET value = CAST(value AS INTEGER) + 1"""
    )


class KnowledgeStore:
    def __init__(self, data_dir: Path, max_documents: int = 500, max_chunks: int = 10_000):
        data_dir.mkdir(parents=True, exist_ok=True)
        self.path = data_dir / DATABASE_NAME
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
            # Provenance of each document's stored text. A separate table, so the
            # `documents` columns (and older code that inserts into them) are untouched.
            # No backfill: a missing row means "stored before this was recorded".
            conn.execute(
                """CREATE TABLE IF NOT EXISTS document_sources (
                    document_id TEXT PRIMARY KEY REFERENCES documents(id) ON DELETE CASCADE,
                    origin TEXT NOT NULL,
                    content_sha256 TEXT NOT NULL,
                    pages TEXT NOT NULL DEFAULT '[]',
                    updated_at TEXT NOT NULL
                )"""
            )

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
        """Documents in library order. `None` is the whole library; a list is exactly
        those documents, so an empty list is nothing (never "everything")."""
        query = """SELECT d.*, COUNT(c.id) AS chunks FROM documents d
                   LEFT JOIN chunks c ON c.document_id=d.id {where} GROUP BY d.id"""
        with self.connect() as conn:
            if ids is None:
                rows = conn.execute(
                    query.format(where="") + " ORDER BY d.created_at, d.name"
                ).fetchall()
            else:
                wanted = list(dict.fromkeys(ids))
                rows = []
                for start in range(0, len(wanted), _ID_BATCH):
                    batch = wanted[start : start + _ID_BATCH]
                    where = f"WHERE d.id IN ({','.join('?' for _ in batch)})"
                    rows.extend(conn.execute(query.format(where=where), batch).fetchall())
                rows.sort(key=lambda row: (row["created_at"], row["name"]))
        return [self._document(row) for row in rows]

    def get_document(self, document_id: str) -> dict | None:
        docs = self.list_documents([document_id])
        return docs[0] if docs else None

    @staticmethod
    def _write_source(
        conn: sqlite3.Connection,
        document_id: str,
        origin: str,
        content: str,
        pages: list[PageSpan],
    ) -> None:
        """Record where `content` came from. The hash ties the record to this exact text."""
        conn.execute(
            """INSERT INTO document_sources(document_id, origin, content_sha256, pages, updated_at)
               VALUES (?,?,?,?,?)
               ON CONFLICT(document_id) DO UPDATE SET origin=excluded.origin,
                   content_sha256=excluded.content_sha256, pages=excluded.pages,
                   updated_at=excluded.updated_at""",
            (
                document_id,
                origin,
                content_digest(content),
                json.dumps([list(span) for span in pages]),
                datetime.now(UTC).isoformat(),
            ),
        )

    def add_document(
        self, document: ParsedDocument, *, is_sample: bool = False
    ) -> tuple[dict, bool]:
        # A paged chunk without a span for its page could never be re-indexed with its
        # page number, so such a document is refused instead of stored.
        if (
            {chunk["page"] for chunk in document.chunks}
            - {None}
            - {page for page, _, _ in document.pages}
        ):
            raise ValueError("a document with paged chunks needs a page span for each page")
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
                raise DocumentError(CAPACITY_MESSAGE)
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
            self._write_source(conn, document_id, "extracted", document.content, document.pages)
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
        """Atomically replace a document's chunks, metadata and stored text.

        Old chunks (and their cached vectors) are cascaded away; new chunks get fresh
        ids and will be re-embedded lazily. Returns the new chunk count. Re-indexing
        no longer uses this (see `apply_reindex`, which keeps unchanged chunks). The
        record of where the text came from is dropped, because nothing here says
        where the new text and chunks came from.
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
                raise DocumentError(CAPACITY_MESSAGE)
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
            conn.execute("DELETE FROM document_sources WHERE document_id=?", (document_id,))
            _bump_index_version(conn)
        return len(chunks)

    def chunks(self, document_ids: list[str] | None = None) -> list[dict]:
        """Chunks of the whole library (`None`) or of exactly these documents."""
        where = ""
        params: list[str] = []
        if document_ids is not None:
            if not document_ids:
                return []  # an empty scope is nothing, not the whole library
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
        if row is None or (document_ids is not None and row["document_id"] not in document_ids):
            return []
        return [
            item
            for item in self.chunks([row["document_id"]])
            if abs(item["index"] - row["position"]) <= 1
        ]

    def document_facets(self) -> list[tuple[str, Facets]]:
        """Every document with its filterable metadata, in library order.

        Read from `documents.metadata` on each call: there is no index to keep in step,
        so a filter always agrees with what the documents API shows. A document without
        filterable metadata is listed with no facets.
        """
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT id, metadata FROM documents ORDER BY created_at, name"
            ).fetchall()
        return [(row["id"], stored_facets(row["metadata"])) for row in rows]

    def filter_documents(self, metadata_filter: dict[str, list[str]]) -> list[str]:
        """Ids of the documents matching a validated, non-empty filter, in library order."""
        if not metadata_filter:
            # "No filter" must be decided by the caller; here it would read as "match all".
            raise ValueError("metadata_filter must not be empty")
        wanted = fold_filter(metadata_filter)
        return [doc_id for doc_id, found in self.document_facets() if matches(found, wanted)]

    def stats(self) -> dict[str, int]:
        with self.connect() as conn:
            return {
                "documents": conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0],
                "chunks": conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0],
            }

    def text_characters(self) -> int:
        """Characters of chunk text in the library: what embedding all of it would send."""
        with self.connect() as conn:
            row = conn.execute("SELECT COALESCE(SUM(LENGTH(text)), 0) FROM chunks").fetchone()
        return int(row[0])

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

    # ---- text provenance, re-indexing and backup ----------------------------------

    def text_origin(self, document_id: str) -> str:
        """One of TEXT_ORIGINS; `legacy` when nothing valid is recorded for the stored text."""
        with self.connect() as conn:
            row = conn.execute(
                """SELECT d.content, s.origin, s.content_sha256 FROM documents d
                   LEFT JOIN document_sources s ON s.document_id=d.id WHERE d.id=?""",
                (document_id,),
            ).fetchone()
        if (
            row is None
            or row["origin"] not in TEXT_ORIGINS
            or row["content_sha256"] != content_digest(row["content"])
        ):
            return "legacy"
        return row["origin"]

    def reindex_snapshot(self) -> dict:
        """Every document with its text, chunks and source record, read in one transaction.

        `source` is None unless the record is usable: a known origin, a hash equal to the
        stored text's, and page spans that fit that text. The hash only detects a changed
        text; chunks rewritten behind an unchanged text are caught by planning, which
        compares the stored chunks with what the record produces.
        """
        with self.connect() as conn:
            conn.execute("BEGIN")
            version = conn.execute("SELECT value FROM meta WHERE key='index_version'").fetchone()
            documents = [
                dict(row)
                for row in conn.execute(
                    """SELECT d.id, d.digest, d.name, d.title, d.type, d.metadata, d.content,
                       s.origin, s.content_sha256, s.pages FROM documents d
                       LEFT JOIN document_sources s ON s.document_id=d.id
                       ORDER BY d.created_at, d.name"""
                )
            ]
            chunks: dict[str, list[dict]] = {}
            for row in conn.execute(
                "SELECT id, document_id, position AS 'index', text, page, section FROM chunks"
                " ORDER BY document_id, position"
            ):
                chunks.setdefault(row["document_id"], []).append(dict(row))
        for doc in documents:
            try:
                metadata = json.loads(doc["metadata"] or "{}")
            except (TypeError, ValueError):
                metadata = {}
            doc["metadata"] = metadata if isinstance(metadata, dict) else {}
            origin, digest, raw_pages = (
                doc.pop(key) for key in ("origin", "content_sha256", "pages")
            )
            doc["source"] = None
            if origin in TEXT_ORIGINS and digest == content_digest(doc["content"]):
                pages = _valid_pages(raw_pages, doc["type"], len(doc["content"]))
                if pages is not None:
                    doc["source"] = {"origin": origin, "pages": pages}
            doc["chunks"] = chunks.get(doc["id"], [])
        return {"version": int(version[0]) if version else 0, "documents": documents}

    def apply_reindex(
        self,
        plans: "list[DocumentPlan]",
        *,
        expected_version: int,
        expected_documents: int,
        backup: bool = True,
    ) -> BackupInfo | None:
        """Write every plan in one transaction, after a verified backup. All or nothing.

        The plans were computed without a lock, so the write lock is taken first and the
        index version compared with the planned one: an upload, delete or other rebuild
        in between aborts the run with nothing written. The backup is taken while the
        lock is held, so it is exactly the state the plans replace.
        """
        if not plans:
            return None
        # Tokenize before taking the write lock; this is the expensive part.
        prepared = [
            (
                plan,
                [
                    (
                        uuid.uuid4().hex,
                        plan.document_id,
                        chunk["index"],
                        chunk["text"],
                        chunk["page"],
                        json.dumps(
                            chunk_terms(
                                plan.title, plan.name, search_text(chunk["section"], chunk["text"])
                            ),
                            ensure_ascii=False,
                        ),
                        chunk["section"],
                    )
                    for chunk in plan.chunks
                    if chunk["id"] is None
                ],
            )
            for plan in plans
        ]
        with self.lock, self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT value FROM meta WHERE key='index_version'").fetchone()
            if (int(row[0]) if row else 0) != expected_version:
                raise DocumentError(LIBRARY_CHANGED_MESSAGE)
            total = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            growth = sum(len(rows) - len(plan.removed) for plan, rows in prepared)
            if growth > 0 and total + growth > self.max_chunks:
                raise DocumentError(CAPACITY_MESSAGE)
            info = self._backup(expected_documents) if backup else None
            try:
                self._write_plans(conn, prepared)
                conn.commit()
            except BaseException as exc:
                if info is None or not conn.in_transaction:
                    raise
                # Nothing was committed. Undo it; with the database provably as it was,
                # the backup of this run protects nothing and would only look like a
                # restore point, so it goes too.
                conn.rollback()
                info.path.unlink(missing_ok=True)
                _sync_directory(info.path.parent)
                if isinstance(exc, DocumentError):
                    raise DocumentError(f"{exc}；{BACKUP_REMOVED_MESSAGE}") from exc
                if isinstance(exc, sqlite3.Error | OSError):
                    raise DocumentError(f"写入失败（{exc}）；{BACKUP_REMOVED_MESSAGE}") from exc
                exc.add_note("re-index: nothing was written and the backup of this run was removed")
                raise
        return info

    def _write_plans(self, conn: sqlite3.Connection, prepared: list) -> None:
        """The writes of `apply_reindex`, inside its transaction."""
        bump = False
        for plan, rows in prepared:
            if plan.chunks_changed:
                conn.executemany(
                    "DELETE FROM chunks WHERE id=?", [(chunk_id,) for chunk_id in plan.removed]
                )
                # Free UNIQUE(document_id, position) before kept chunks take new positions.
                conn.execute(
                    "UPDATE chunks SET position = -position - 1 WHERE document_id=?",
                    (plan.document_id,),
                )
                kept = [
                    (chunk["index"], chunk["page"], chunk["id"], plan.document_id)
                    for chunk in plan.chunks
                    if chunk["id"] is not None
                ]
                if kept:
                    moved = conn.executemany(
                        "UPDATE chunks SET position=?, page=? WHERE id=? AND document_id=?",
                        kept,
                    ).rowcount
                    if moved != len(kept):
                        raise DocumentError(LIBRARY_CHANGED_MESSAGE)
                conn.executemany(
                    "INSERT INTO chunks(id, document_id, position, text, page, terms, section)"
                    " VALUES (?,?,?,?,?,?,?)",
                    rows,
                )
                left = conn.execute(
                    "SELECT COUNT(*) FROM chunks WHERE document_id=? AND position < 0",
                    (plan.document_id,),
                ).fetchone()[0]
                if left:
                    raise DocumentError(LIBRARY_CHANGED_MESSAGE)
            for column, changed, value in (
                (
                    "metadata",
                    plan.metadata_changed,
                    json.dumps(plan.metadata, ensure_ascii=False),
                ),
                ("content", plan.content_changed, plan.content),
            ):
                if changed:
                    conn.execute(
                        f"UPDATE documents SET {column}=? WHERE id=?", (value, plan.document_id)
                    )
            if not conn.execute(
                "SELECT 1 FROM documents WHERE id=?", (plan.document_id,)
            ).fetchone():
                raise DocumentError(LIBRARY_CHANGED_MESSAGE)
            self._write_source(conn, plan.document_id, plan.origin, plan.content, plan.pages)
            bump = bump or plan.chunks_changed or plan.metadata_changed
        if bump:
            _bump_index_version(conn)

    def backup(self, *, expected_documents: int | None = None) -> BackupInfo:
        """Write a verified copy of the whole database to `<data dir>/backups/`.

        Uses SQLite's online backup, which is correct in WAL mode where copying the file
        is not. The copy is built under a `.partial` name and only renamed once it has
        been converted to a single file, reopened read-only and checked, so a file with
        the final name is always a complete backup. Never pruned automatically. It holds
        the whole library including account password hashes, hence mode 0600.

        Takes the database write lock for the duration, like a rebuild does, so two
        backups never work in the directory at once.
        """
        with self.lock, self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            return self._backup(expected_documents)

    def _backup(self, expected_documents: int | None) -> BackupInfo:
        """`backup` for a caller that already holds the database write lock."""
        directory = self.path.parent / "backups"
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        partial: Path | None = None
        try:
            directory.mkdir(mode=0o700, exist_ok=True)
            # Whoever builds a backup holds the write lock we hold now, so any partial
            # file still here was left by a run that was killed.
            for stale in directory.glob("*.partial*"):
                stale.unlink(missing_ok=True)
            for attempt in range(1, 1000):
                suffix = "" if attempt == 1 else f"-{attempt}"
                target = directory / f"knowledge-{stamp}{suffix}.sqlite3"
                candidate = target.with_name(target.name + ".partial")
                if target.exists():
                    continue
                try:
                    os.close(os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
                except FileExistsError:
                    continue
                partial = candidate
                if not target.exists():  # nobody finished this name in the meantime
                    break
                partial.unlink()
                partial = None
            else:
                raise OSError("no free backup file name")
            _copy_database(self.path, partial)
            documents, chunks, embeddings = _verify_backup(partial)
            if documents < 1 or (
                expected_documents is not None and documents != expected_documents
            ):
                raise sqlite3.DatabaseError("backup does not hold the expected documents")
            os.replace(partial, target)
            _sync_directory(directory)
        except BaseException as exc:
            # Also on Ctrl-C: never leave something that could be mistaken for a backup.
            if partial is not None:
                for leftover in (
                    partial,
                    *(Path(f"{partial}{tail}") for tail in ("-journal", "-wal", "-shm")),
                ):
                    leftover.unlink(missing_ok=True)
            if isinstance(exc, sqlite3.Error | OSError):
                raise DocumentError(BACKUP_FAILED_MESSAGE) from exc
            raise
        return BackupInfo(target, documents, chunks, embeddings)
