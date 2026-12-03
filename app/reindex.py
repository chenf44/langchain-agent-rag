"""Re-index existing documents with the current metadata and chunking rules, without loss.

Every run plans every document and writes only what differs, so a run with nothing to
do writes nothing: no backup, no new chunk ids, no dropped vectors. For each document
the text comes from the best source available, in this order:

1. the original file, when one with the same SHA-256 is supplied (`extracted`);
2. the stored text together with its source record (unchanged origin);
3. stored text that predates source records (`legacy`);
4. as a last resort, text stitched from the stored chunks (`reconstructed`): line breaks
   and separators between chunks are guesses, so the document is labelled as such.

The target chunks come from the same function an upload uses. A stored chunk whose
heading path and text equal a target chunk keeps its row, id and cached vectors; only
the others are replaced. PDF page numbers are kept as spans into the stored text, and a
plan that would take a page number away from any chunk is refused. A document that
cannot be handled safely is left exactly as it is and reported.

All writes of a run happen in one transaction after a verified backup.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict, deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from app.config import Settings
from app.ingest import (
    FRONT_MATTER_RE,
    PAGE_SEPARATOR,
    DocumentError,
    PageSpan,
    chunk_plain,
    chunk_segments,
    extract_front_matter,
    join_segments,
    locate_pages,
    page_runs,
    parse_document,
    parse_front_matter,
    reconstruct_segments,
    split_segments,
    strip_heading_paths,
)
from app.store import BackupInfo, KnowledgeStore

ORIGIN_LABELS = {
    "extracted": "提取的全文（无损）",
    "legacy": "旧版本保存的全文（来源未记录）",
    "reconstructed": "由旧片段拼接（有损：换行与分隔为推测）",
}
STATUS_LABELS = {"changed": "已更新", "unchanged": "无变化", "untouched": "未处理"}
ORIGINAL_HINT = "提供原件（--originals）可无损重建"
ORIGINAL_SUFFIXES = {".md", ".txt", ".pdf"}
# Widening a page span tries this many separator positions on each side at most.
_SPAN_CANDIDATES = 6
# Notes quote stored text only this far, so one line stays one line.
_QUOTE_CHARS = 40
_QUOTED_LINES = 5

# Version 0.3.0 found front matter with this pattern and read it line by line. Rows it
# rebuilt can only be recognised by reading the block the way it did.
_V030_FRONT_MATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n?", re.DOTALL)


def _v030_front_matter(block: str) -> dict:
    metadata: dict[str, str] = {}
    for line in block.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if ":" not in stripped:
            metadata["_raw"] = (metadata.get("_raw", "") + "\n" + stripped).strip()
            continue
        key, _, value = stripped.partition(":")
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key:
            metadata[key] = value
    return metadata


class _Untouched(Exception):
    """Planning found no safe way to handle a document; the message is the reason."""


_SAME_BLOCK_NOTE = (
    "正文开头的 --- 块与已保存的元数据相同，现有片段也包含它：它可能是旧版强制重建混入的 "
    "front matter，也可能是正文（文件里连续两个相同的块），无法区分；未作改动，"
    "用 --originals 提供原件即可按原件处理"
)


@dataclass(frozen=True)
class DocumentPlan:
    """What a run would do to one document. `status` is changed, unchanged or untouched."""

    document_id: str
    name: str
    title: str
    status: str
    origin: str  # "" when untouched
    metadata: dict
    content: str
    pages: list[PageSpan]
    # Target chunks in order: `id` is the stored row to keep, or None for a new row.
    chunks: list[dict]
    removed: list[str]
    kept: int
    added: int
    chunks_changed: bool
    metadata_changed: bool
    content_changed: bool
    notes: tuple[str, ...]
    # (characters in the stored chunks, characters in the text stitched from them)
    stitched: tuple[int, int] | None = None

    def summary(self) -> dict:
        return {
            "id": self.document_id,
            "name": self.name,
            "metadata": self.metadata,
            "chunks": len(self.chunks),
            "status": self.status,
            "origin": self.origin,
            "kept": self.kept,
            "added": self.added,
            "removed": len(self.removed),
            "notes": list(self.notes),
            "stitched": self.stitched,
        }


@dataclass(frozen=True)
class ReindexPlan:
    version: int
    total_documents: int
    documents: list[DocumentPlan]

    @property
    def changed(self) -> list[DocumentPlan]:
        return [plan for plan in self.documents if plan.status == "changed"]


def find_originals(directories: Iterable[Path], settings: Settings) -> dict[str, Path]:
    """SHA-256 of every importable file directly inside the given directories."""
    found: dict[str, Path] = {}
    limit = settings.max_upload_mb * 1024 * 1024
    for directory in directories:
        try:
            paths = sorted(Path(directory).iterdir())
        except OSError:
            continue
        for path in paths:
            try:
                if (
                    path.suffix.lower() not in ORIGINAL_SUFFIXES
                    or not path.is_file()
                    or path.stat().st_size > limit
                ):
                    continue
                found.setdefault(hashlib.sha256(path.read_bytes()).hexdigest(), path)
            except OSError:
                continue
    return found


def _squeeze(text: str) -> str:
    return "".join(text.split())


def _quote(text: str) -> str:
    """The start of a text on one line, short enough for a note."""
    flat = " ".join(text.split())
    return flat if len(flat) <= _QUOTE_CHARS else flat[:_QUOTE_CHARS] + "…"


def _heading_path_note(lines: list[str]) -> str:
    """Name the lines taken for heading paths: the guess can be wrong, so show it."""
    counts: dict[str, int] = {}
    for line in lines:
        counts[line] = counts.get(line, 0) + 1
    shown = "、".join(
        f"“{_quote(line)}”" + (f"（{count} 处）" if count > 1 else "")
        for line, count in list(counts.items())[:_QUOTED_LINES]
    )
    more = f"（另有 {len(counts) - _QUOTED_LINES} 种未列出）" if len(counts) > _QUOTED_LINES else ""
    return (
        f"已去掉 {len(lines)} 个旧片段开头内嵌的标题路径：{shown}{more}"
        "；若其中有正文里的独立一行，请提供原件"
    )


def _leading_block(text: str) -> tuple[str, int] | None:
    """(block text, end offset) of a `---` block at the very start, valid YAML or not."""
    match = FRONT_MATTER_RE.match(text) or _V030_FRONT_MATTER_RE.match(text)
    return (match.group(1) or "", match.end()) if match else None


def _matches_metadata(block: str, stored: dict) -> bool:
    """Whether stored metadata is this block as read by today's parser or by 0.3.0's."""
    return bool(stored) and stored in (parse_front_matter(block), _v030_front_matter(block))


def _block_in_chunks(content: str, body: str, chunks: list[dict]) -> bool | None:
    """Were the stored chunks cut from the text with its leading block (True) or without?

    None when the first chunk does not settle it.
    """
    ordered = sorted(chunks, key=lambda item: item["index"])
    first = _squeeze(ordered[0]["text"]) if ordered else ""
    if not first:
        return None
    with_block = _squeeze(content).startswith(first)
    without_block = _squeeze(body).startswith(first)
    return None if with_block == without_block else with_block


def _stored_front_matter(doc: dict, notes: list[str]) -> tuple[dict, str, bool]:
    """Decide what a `---` block at the start of stored Markdown text is.

    Returns (metadata, body, removed). The stored text of a current upload never starts
    with its front matter, but the earlier rebuild stored the stitched text with it. The
    block is judged by evidence, not by whether it is valid YAML today:
    - the stored chunks were cut without it: a leftover, removed;
    - the stored chunks contain it and the metadata is something else: body text, kept;
    - the stored chunks contain it and the metadata is exactly this block: either the
      earlier forced rebuild put front matter into the chunks, or the file really has
      the same block twice and the second one is body text. The rows look the same, so
      the document is left untouched; an original file settles it.
    Anything else is not safe to decide either, and the document is left untouched.
    """
    stored, content = doc["metadata"], doc["content"]
    block = _leading_block(content)
    if block is None:
        return stored, content, False
    raw, end = block
    body = content[end:]
    in_chunks = _block_in_chunks(content, body, doc["chunks"])
    if in_chunks is False:
        if _matches_metadata(raw, stored):
            notes.append(
                f"已移除旧版重建残留在正文开头的 front matter（{end} 字，与已保存的元数据一致）"
            )
            return stored, body, True
        if stored:
            notes.append(
                f"已移除旧版重建残留在正文开头的 front matter（{end} 字；现有片段不含该块，"
                "已保存的元数据不变）"
            )
            return stored, body, True
        parsed = parse_front_matter(raw)
        if parsed is not None:
            notes.append(f"正文开头的 front matter（{end} 字）不在现有片段中，已移入元数据")
            return parsed, body, True
        raise _Untouched(
            "正文开头的 --- 块不在现有片段中，也无法解析为元数据；未作改动，" + ORIGINAL_HINT
        )
    if in_chunks is None:
        raise _Untouched(
            "无法判断正文开头的 --- 块是元数据残留还是正文；未作改动，" + ORIGINAL_HINT
        )
    if _matches_metadata(raw, stored):
        raise _Untouched(_SAME_BLOCK_NOTE)
    notes.append("正文以 --- 块开头，现有片段也包含它，按正文保留")
    return stored, content, False


def _stitched_front_matter(text: str, stored: dict, notes: list[str]) -> tuple[dict, str]:
    """Front matter of Markdown stitched from chunks, treated as an upload would treat it."""
    if not stored:
        metadata, body = extract_front_matter(text)
        if body is not text:
            # Said even when the block is empty or holds only keys the summary hides.
            notes.append(f"片段开头的 front matter（{len(text) - len(body)} 字）已移入元数据")
        elif FRONT_MATTER_RE.match(text):
            notes.append("片段开头的 --- 块不是合法的 YAML 键值映射，按正文保留")
        return metadata, body
    block = _leading_block(text)
    if block is None:
        return stored, text
    if _matches_metadata(block[0], stored):
        # The chunks contain the block by construction; see `_stored_front_matter`.
        raise _Untouched(_SAME_BLOCK_NOTE)
    notes.append("片段以 --- 块开头，但与已保存的元数据不一致，按正文保留")
    return stored, text


def _fit_spans(
    content: str, spans: list[PageSpan], chunks: list[dict], settings: Settings
) -> list[PageSpan]:
    """Widen located page spans over neighbouring whitespace when that is what was chunked.

    `locate_pages` trims each page to its non-whitespace text, but the page text that was
    chunked at upload may have started or ended with whitespace, which can shift where
    the splitter cuts. Each `\\n\\n` around a page is tried as its separator, and the first
    choice that reproduces the stored chunks of that page is kept, so those chunks keep
    their ids and vectors. Without such a choice the trimmed span stands.
    """
    fitted: list[PageSpan] = []
    floor = 0
    runs = page_runs(chunks)
    for position, ((page, start, end), (_, group)) in enumerate(zip(spans, runs, strict=True)):
        ceiling = spans[position + 1][1] if position + 1 < len(spans) else len(content)
        wanted = [chunk["text"] for chunk in group]
        starts = [start]
        if position == 0:
            starts.append(0)
        cursor = content.rfind(PAGE_SEPARATOR, floor, start)
        while cursor >= 0 and len(starts) < _SPAN_CANDIDATES:
            starts.append(cursor + len(PAGE_SEPARATOR))
            cursor = content.rfind(PAGE_SEPARATOR, floor, cursor + len(PAGE_SEPARATOR) - 1)
        ends = [end]
        if position + 1 == len(spans):
            ends.append(len(content))
        cursor = content.find(PAGE_SEPARATOR, end, ceiling)
        while cursor >= 0 and len(ends) < _SPAN_CANDIDATES:
            ends.append(cursor)
            cursor = content.find(PAGE_SEPARATOR, cursor + 1, ceiling)
        chosen = (start, end)
        for candidate in dict.fromkeys((low, high) for low in starts for high in ends):
            if [text for _, text in chunk_plain(content[slice(*candidate)], settings)] == wanted:
                chosen = candidate
                break
        fitted.append((page, *chosen))
        floor = chosen[1]
    return fitted


class _Resolved(NamedTuple):
    """The text a document is rebuilt from, and what that text is based on."""

    metadata: dict
    content: str
    pages: list[PageSpan]
    origin: str
    # "original": a supplied file with the stored digest; "stored": the text already in
    # the library; "stitched": joined from the stored chunks.
    basis: str
    stitched: tuple[int, int] | None = None


def _resolve(doc: dict, settings: Settings, original: bytes | None, notes: list[str]) -> _Resolved:
    """Metadata, text and page spans from the best available source."""
    kind, chunks, source = doc["type"], doc["chunks"], doc["source"]
    metadata, content = doc["metadata"], doc["content"]

    if original is not None:
        try:
            parsed = parse_document(doc["name"], original, settings)
        except DocumentError as exc:
            notes.append(f"原件无法按当前设置解析（{exc}），改用库内保存的文本")
        else:
            if parsed.kind == kind:
                notes.append("已按原件重建")
                return _Resolved(
                    parsed.metadata, parsed.content, parsed.pages, "extracted", "original"
                )
            notes.append("原件类型与库内记录不一致，改用库内保存的文本")

    if content.strip() and source is not None:
        if kind == "pdf" and not source["pages"]:
            notes.append("该 PDF 没有页码记录（可能已在旧版重建中丢失）；" + ORIGINAL_HINT)
        return _Resolved(metadata, content, source["pages"], source["origin"], "stored")

    if content.strip():
        # Stored text from before source records existed.
        if kind == "md":
            metadata, content, removed = _stored_front_matter(doc, notes)
            origin = "reconstructed" if removed else "legacy"
            return _Resolved(metadata, content, [], origin, "stored")
        if kind != "pdf":
            return _Resolved(metadata, content, [], "legacy", "stored")
        paged = [chunk["page"] is not None for chunk in chunks]
        if chunks and all(paged):
            spans = locate_pages(content, chunks)
            if spans is None:
                raise _Untouched(
                    "无法从现有片段确定各页在全文中的位置；为保留页码未作改动，" + ORIGINAL_HINT
                )
            pages = _fit_spans(content, spans, chunks, settings)
            return _Resolved(metadata, content, pages, "legacy", "stored")
        if any(paged):
            raise _Untouched("片段页码不完整；未作改动，" + ORIGINAL_HINT)
        notes.append("该 PDF 没有页码记录（可能已在旧版重建中丢失）；" + ORIGINAL_HINT)
        return _Resolved(metadata, content, [], "legacy", "stored")

    # No stored text: stitch it from the chunks, page by page.
    stored_chars = sum(len(chunk["text"]) for chunk in chunks)
    if kind == "md":
        chunks, paths = strip_heading_paths(chunks)
        if paths:
            notes.append(_heading_path_note(paths))
    segments = reconstruct_segments(chunks)
    if not segments:
        raise _Untouched("没有保存全文，现有片段也没有文字；未作改动，" + ORIGINAL_HINT)
    if kind == "pdf":
        if len({page is None for page, _ in segments}) > 1:
            raise _Untouched("片段页码不完整；未作改动，" + ORIGINAL_HINT)
        if segments[0][0] is None:
            notes.append("该 PDF 没有页码记录（可能已在旧版重建中丢失）；" + ORIGINAL_HINT)
    else:
        text = PAGE_SEPARATOR.join(text for _, text in segments)
        if kind == "md":
            metadata, text = _stitched_front_matter(text, metadata, notes)
        segments = [(None, text)]
    content, pages = join_segments(segments)
    sizes = (stored_chars, len(content))
    return _Resolved(metadata, content, pages, "reconstructed", "stitched", sizes)


def _uncovered_chunks(doc: dict, removed: set[str], content: str) -> list[dict]:
    """Removed chunks whose text, ignoring whitespace, does not occur in `content`."""
    if not removed:
        return []
    chunks = doc["chunks"]
    if doc["type"] == "md":
        chunks, _ = strip_heading_paths(chunks)  # an inline heading path is not body text
    squeezed = _squeeze(content)
    return [
        chunk
        for chunk in sorted(chunks, key=lambda item: item["index"])
        if chunk["id"] in removed and _squeeze(chunk["text"]) not in squeezed
    ]


def _untouched(doc: dict, notes: list[str]) -> DocumentPlan:
    return DocumentPlan(
        document_id=doc["id"],
        name=doc["name"],
        title=doc["title"],
        status="untouched",
        origin="",
        metadata=doc["metadata"],
        content=doc["content"],
        pages=[],
        chunks=[{**chunk} for chunk in doc["chunks"]],
        removed=[],
        kept=len(doc["chunks"]),
        added=0,
        chunks_changed=False,
        metadata_changed=False,
        content_changed=False,
        notes=tuple(notes),
    )


def plan_document(doc: dict, settings: Settings, original: bytes | None = None) -> DocumentPlan:
    """Plan one entry of `KnowledgeStore.reindex_snapshot()`. Pure: reads and writes nothing."""
    notes: list[str] = []
    try:
        metadata, content, pages, origin, basis, stitched = _resolve(doc, settings, original, notes)
        target = (
            chunk_segments(doc["type"], split_segments(content, pages), settings)
            if content.strip()
            else []
        )
        if not target:
            raise _Untouched("重建索引未得到任何文本片段；未作改动")
        if len(target) > settings.max_total_chunks:
            raise _Untouched("文档片段过多；未作改动")
        if any(chunk["page"] is not None for chunk in doc["chunks"]) and any(
            chunk["page"] is None for chunk in target
        ):
            raise _Untouched("重建会让已有页码的片段失去页码；未作改动，" + ORIGINAL_HINT)
    except (_Untouched, DocumentError) as exc:
        return _untouched(doc, [*notes, str(exc)])

    # A stored chunk with the same heading path and text is the same chunk: what is
    # embedded and tokenized is exactly that pair, so its id, terms and vectors stay valid.
    available: dict[tuple[str, str], deque[dict]] = defaultdict(deque)
    for chunk in doc["chunks"]:
        available[(chunk["section"], chunk["text"])].append(chunk)
    kept = 0
    moved = False
    for chunk in target:
        queue = available.get((chunk["section"], chunk["text"]))
        old = queue.popleft() if queue else None
        chunk["id"] = old["id"] if old else None
        if old:
            kept += 1
            moved = moved or old["index"] != chunk["index"] or old["page"] != chunk["page"]
    removed = [chunk["id"] for queue in available.values() for chunk in queue]
    if basis == "stored":
        # The text is what the library already stores. It is only trusted to replace a
        # chunk whose words it contains; a chunk it does not cover may be the only copy.
        uncovered = _uncovered_chunks(doc, set(removed), content)
        if uncovered:
            # Notes about changes that are now not made would mislead; keep only why an
            # original was not used.
            return _untouched(
                doc,
                [
                    *(note for note in notes if note.startswith("原件")),
                    f"有 {len(uncovered)} 个现有片段的文字不在保存的全文中"
                    f"（如片段 {uncovered[0]['index'] + 1}：“{_quote(uncovered[0]['text'])}”），"
                    "重建会丢掉这些文字；未作改动，" + ORIGINAL_HINT,
                ],
            )
    chunks_changed = bool(removed) or moved or kept != len(target)
    metadata_changed = metadata != doc["metadata"]
    content_changed = content != doc["content"]
    source = doc["source"]
    source_changed = source is None or source["origin"] != origin or source["pages"] != pages
    changed = chunks_changed or metadata_changed or content_changed or source_changed
    return DocumentPlan(
        document_id=doc["id"],
        name=doc["name"],
        title=doc["title"],
        status="changed" if changed else "unchanged",
        origin=origin,
        metadata=metadata,
        content=content,
        pages=pages,
        chunks=target,
        removed=removed,
        kept=kept,
        added=len(target) - kept,
        chunks_changed=chunks_changed,
        metadata_changed=metadata_changed,
        content_changed=content_changed,
        notes=tuple(notes),
        stitched=stitched,
    )


def _read_original(doc: dict, originals: Mapping[str, Path]) -> bytes | None:
    """The bytes of a supplied original, only if they still hash to the stored digest."""
    path = originals.get(doc["digest"])
    source = doc["source"]
    if path is None or (source is not None and source["origin"] == "extracted"):
        return None  # nothing supplied, or the stored text already came from the file
    try:
        data = path.read_bytes()
    except OSError:
        return None
    return data if hashlib.sha256(data).hexdigest() == doc["digest"] else None


def _plan_safely(doc: dict, settings: Settings, originals: Mapping[str, Path]) -> DocumentPlan:
    """Plan one document; whatever goes wrong with it must not stop the others.

    Planning writes nothing, so a document whose plan raised is simply left as it is.
    Only the exception type is reported: its message may quote the document.
    """
    try:
        return plan_document(doc, settings, _read_original(doc, originals))
    except Exception as exc:
        return _untouched(doc, [f"规划时发生内部错误（{type(exc).__name__}）；未作改动"])


def plan_reindex(
    store: KnowledgeStore,
    settings: Settings,
    *,
    originals: Mapping[str, Path] | None = None,
    document_id: str | None = None,
) -> ReindexPlan:
    """Plan every document (or one). Nothing is locked or written."""
    snapshot = store.reindex_snapshot()
    documents = snapshot["documents"]
    selected = [doc for doc in documents if document_id in (None, doc["id"])]
    if document_id is not None and not selected:
        raise DocumentError("文档不存在或已被删除")
    return ReindexPlan(
        version=snapshot["version"],
        total_documents=len(documents),
        documents=[_plan_safely(doc, settings, originals or {}) for doc in selected],
    )


def apply_plan(
    store: KnowledgeStore, plan: ReindexPlan, *, backup: bool = True
) -> BackupInfo | None:
    """Write a plan. Returns the backup that was taken, or None when nothing changed."""
    return store.apply_reindex(
        plan.changed,
        expected_version=plan.version,
        expected_documents=plan.total_documents,
        backup=backup,
    )


def reindex_document(
    store: KnowledgeStore,
    settings: Settings,
    document_id: str,
    *,
    force: bool = False,
    backup: bool = True,
) -> dict | None:
    """Re-index one document. Returns its summary, or None when nothing had to change.

    `force` is accepted for compatibility and has no effect: every call plans the
    document and writes only what differs.
    """
    plan = plan_reindex(store, settings, document_id=document_id)
    apply_plan(store, plan, backup=backup)
    result = plan.documents[0]
    return None if result.status == "unchanged" else result.summary()


def reindex_all(
    store: KnowledgeStore,
    settings: Settings,
    *,
    force: bool = False,
    dry_run: bool = False,
    originals: Mapping[str, Path] | None = None,
    backup: bool = True,
) -> dict:
    """Re-index the whole library in one transaction. `force` has no effect (see above)."""
    plan = plan_reindex(store, settings, originals=originals)
    info = None if dry_run else apply_plan(store, plan, backup=backup)
    counts = {status: 0 for status in STATUS_LABELS}
    for item in plan.documents:
        counts[item.status] += 1
    return {
        "reindexed": counts["changed"],
        "skipped": counts["unchanged"],
        **counts,
        "documents": [item.summary() for item in plan.documents],
        "dry_run": dry_run,
        "backup": info,
    }
