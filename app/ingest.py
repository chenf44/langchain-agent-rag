"""Parse untrusted uploads as data; never execute or persist user-supplied paths.

Improvements over a naive fixed-size splitter:
- YAML front matter is extracted into document metadata and excluded from chunks.
- Markdown is chunked on heading boundaries with the heading path kept as context.
"""

import datetime
import hashlib
import io
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader, apply_configuration

from app.config import Settings


class DocumentError(ValueError):
    """An actionable import error safe to show to a user."""


PDF_STREAM_LIMIT = 8 * 1024 * 1024
PDF_DOCUMENT_STREAM_LIMIT = 40 * 1024 * 1024

# Opening and closing `---` must each be a whole line; the closing line may end the file.
# Only the one newline after the closing line is consumed, never the body's own blank lines.
FRONT_MATTER_RE = re.compile(r"\A---[ \t]*\r?\n(?:(.*?)\r?\n)?---[ \t]*(?:\r?\n|\Z)", re.DOTALL)
MAX_FRONT_MATTER_CHARS = 16_384
MAX_SECTION_CHARS = 120
HEADING_RE = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$")
FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")


@dataclass(frozen=True)
class ParsedDocument:
    name: str
    title: str
    kind: str
    size: int
    digest: str
    chunks: list[dict]
    metadata: dict = field(default_factory=dict)
    content: str = ""


class _NoAliasLoader(yaml.SafeLoader):
    """SafeLoader that refuses YAML aliases.

    Aliases let a few lines expand into an exponentially large structure once it is
    serialized to JSON (a "billion laughs" upload), and real front matter never needs them.
    """

    def compose_node(self, parent, index):
        if self.check_event(yaml.AliasEvent):
            raise yaml.YAMLError("YAML aliases are not allowed in front matter")
        return super().compose_node(parent, index)


def _jsonable(value):
    """Convert YAML values to what the metadata JSON column can hold, keeping their meaning."""
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, set):
        return sorted(str(item) for item in value)
    if isinstance(value, datetime.date | datetime.datetime):
        return value.isoformat()
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, bool | int | float | str):
        return value
    return str(value)  # e.g. !!binary bytes; keep something readable rather than fail


def parse_front_matter(block: str) -> dict | None:
    """Parse a front matter block with a real (alias-free, safe) YAML loader.

    Returns the mapping, `{}` for an empty block, or None when the block is not a YAML
    mapping at all, in which case the caller keeps the text as ordinary content.
    """
    if len(block) > MAX_FRONT_MATTER_CHARS:
        return None
    try:
        data = yaml.load(block, Loader=_NoAliasLoader)  # SafeLoader subclass, never unsafe
    except yaml.YAMLError:
        return None
    if data is None:
        return {}
    if not isinstance(data, dict):
        return None
    return _jsonable(data)


def extract_front_matter(text: str) -> tuple[dict, str]:
    """Split leading YAML front matter from Markdown.

    Anything that is not a valid YAML mapping between two `---` lines (for example a
    document that merely starts with a horizontal rule) is left untouched as content.
    """
    match = FRONT_MATTER_RE.match(text)
    if not match:
        return {}, text
    metadata = parse_front_matter(match.group(1) or "")
    if metadata is None:
        return {}, text
    return metadata, text[match.end() :]


def markdown_headings(text: str) -> list[tuple[int, int, str]]:
    """(offset, level, title) of every ATX heading that is not inside a fenced code block."""
    headings: list[tuple[int, int, str]] = []
    fence: str | None = None
    offset = 0
    for line in text.splitlines(keepends=True):
        content = line.rstrip("\r\n")
        marker = FENCE_RE.match(content)
        if fence is None:
            if marker:
                fence = marker.group(1)
            else:
                heading = HEADING_RE.match(content)
                if heading and heading.group(2).strip():
                    headings.append((offset, len(heading.group(1)), heading.group(2).strip()))
        elif (
            marker
            and marker.group(1)[0] == fence[0]
            and len(marker.group(1)) >= len(fence)
            and not content[marker.end() :].strip()
        ):
            fence = None  # a closing fence: same character, at least as long, nothing after
        offset += len(line)
    return headings


def split_markdown_sections(text: str) -> list[tuple[str, str]]:
    """Split into (heading-path, verbatim-section-text) at Markdown headings.

    Section text is sliced verbatim from the source (heading line through its
    body), so a section that already fits is never reformatted. Lines that only
    look like headings inside fenced code blocks do not start a section.
    """
    headings = markdown_headings(text)
    if not headings:
        return [("", text)] if text.strip() else []
    sections: list[tuple[str, str]] = []
    if headings[0][0] > 0:
        preamble = text[: headings[0][0]]
        if preamble.strip():
            sections.append(("", preamble))
    header_levels: dict[int, str] = {}
    for index, (start, level, title) in enumerate(headings):
        end = headings[index + 1][0] if index + 1 < len(headings) else len(text)
        header_levels = {k: v for k, v in header_levels.items() if k < level}
        header_levels[level] = title
        path = " \u203a ".join(header_levels[k] for k in sorted(header_levels))
        sections.append((path, text[start:end]))
    return sections


def search_text(section: str, text: str) -> str:
    """What BM25 and embeddings index for a chunk: its heading path, then the verbatim text."""
    return f"{section}\n\n{text}" if section else text


def _sub_split(body: str, settings: Settings, size: int | None = None) -> list[str]:
    size = size or settings.chunk_size
    # A reduced budget (room left for a heading path) also needs a proportionate overlap.
    overlap = (
        settings.chunk_overlap
        if size == settings.chunk_size
        else min(settings.chunk_overlap, size // 2)
    )
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", "\u3002", "\uff01", "\uff1f", "\uff1b", " ", ""],
        # "end": a 。 or ！ stays with the sentence it closes instead of opening the next chunk.
        keep_separator="end",
        strip_whitespace=True,
    )
    return [part for part in splitter.split_text(body) if part.strip()]


def _section_label(path: str, settings: Settings) -> str:
    """The heading path, shortened from the left so it never takes over a chunk."""
    limit = min(MAX_SECTION_CHARS, settings.chunk_size // 4)
    return path if len(path) <= limit else "\u2026" + path[-(limit - 1) :]


def chunk_markdown(text: str, settings: Settings) -> list[tuple[str, str]]:
    """Heading-anchored chunks as (section, text) pairs.

    `text` is always a verbatim excerpt of the source, so citations quote only real
    content. A section that fits stays whole. An oversized one is split; the pieces
    after its first (which already starts with the heading line) get the heading path
    as `section`, which search and embeddings use as context. The split budget leaves
    room for that path, so section plus text never exceeds CHUNK_SIZE.
    """
    chunks: list[tuple[str, str]] = []
    for path, raw in split_markdown_sections(text):
        if not raw.strip():
            continue
        if len(raw) <= settings.chunk_size:
            chunks.append(("", raw.strip()))
            continue
        label = _section_label(path, settings)
        budget = settings.chunk_size - (len(label) + 2 if label else 0)
        for index, part in enumerate(_sub_split(raw, settings, budget)):
            chunks.append(("" if index == 0 else label, part.strip()))
    return [(section, piece) for section, piece in chunks if piece]


def chunk_plain(text: str, settings: Settings) -> list[tuple[str, str]]:
    return [("", part) for part in _sub_split(text, settings)]


def reconstruct_content(chunks: list[dict], max_overlap: int) -> str:
    """Best-effort join of ordered chunks by removing splitter overlap.

    Used only for migrating previously indexed documents that predate storing
    full extracted text. Exact reconstruction is not guaranteed; the result is
    only re-parsed into chunks, never returned to users as canonical source text.
    """
    if not chunks:
        return ""
    ordered = sorted(chunks, key=lambda item: item["index"])
    pieces = [ordered[0]["text"]]
    for chunk in ordered[1:]:
        text = chunk["text"]
        previous = pieces[-1]
        overlap = 0
        limit = min(len(previous), len(text), max_overlap + 200)
        for size in range(limit, 0, -1):
            if previous[-size:] == text[:size]:
                overlap = size
                break
        pieces.append(text[overlap:])
    return "".join(pieces)


def parse_document(name: str, content: bytes, settings: Settings) -> ParsedDocument:
    if not name or len(name) > 180 or any(c in name for c in ("/", "\\", "\x00")):
        raise DocumentError(
            "\u6587\u4ef6\u540d\u4e0d\u5408\u6cd5\uff1b\u8bf7\u4f7f\u7528\u4e0d\u5305\u542b\u8def\u5f84\u7684\u666e\u901a\u6587\u4ef6\u540d"
        )
    if any(ord(c) < 32 for c in name):
        raise DocumentError("\u6587\u4ef6\u540d\u4e0d\u80fd\u5305\u542b\u63a7\u5236\u5b57\u7b26")
    kind = Path(name).suffix.lower().lstrip(".")
    if kind not in {"md", "txt", "pdf"}:
        raise DocumentError(
            "\u4ec5\u652f\u6301 Markdown\uff08.md\uff09\u3001UTF-8 \u6587\u672c\uff08.txt\uff09\u548c\u53ef\u63d0\u53d6\u6587\u5b57\u7684 PDF"
        )
    if not content:
        raise DocumentError("\u4e0d\u80fd\u5bfc\u5165\u7a7a\u6587\u4ef6")
    if len(content) > settings.max_upload_mb * 1024 * 1024:
        raise DocumentError(f"\u6587\u4ef6\u8d85\u8fc7 {settings.max_upload_mb} MB \u9650\u5236")

    metadata: dict = {}
    pages: list[tuple[int | None, str]] = []
    if kind == "pdf":
        try:
            with apply_configuration(
                maximum_declared_stream_length=PDF_STREAM_LIMIT,
                array_based_stream_maximum_output_length=PDF_STREAM_LIMIT,
                zlib_maximum_output_length=PDF_STREAM_LIMIT,
                lzw_maximum_output_length=PDF_STREAM_LIMIT,
                run_length_maximum_output_length=PDF_STREAM_LIMIT,
                brotli_maximum_output_length=PDF_STREAM_LIMIT,
                jbig2_maximum_output_length=PDF_STREAM_LIMIT,
                image_maximum_buffer_size=PDF_STREAM_LIMIT,
                stream_decoding_work_maximum_length=PDF_STREAM_LIMIT * 2,
                stream_parsing_work_maximum_count=200_000,
                array_maximum_element_count=20_000,
                dictionary_maximum_element_count=20_000,
                xform_maximum_invocations_per_extraction=100,
                page_tree_maximum_entries=settings.max_pdf_pages * 4,
                jbig2dec_binary=None,
            ):
                reader = PdfReader(io.BytesIO(content), strict=False)
                if reader.is_encrypted:
                    raise DocumentError(
                        "\u6682\u4e0d\u652f\u6301\u52a0\u5bc6 PDF\uff1b\u8bf7\u5148\u89e3\u5bc6\u540e\u518d\u5bfc\u5165"
                    )
                if len(reader.pages) > settings.max_pdf_pages:
                    raise DocumentError(
                        f"PDF \u4e0d\u5f97\u8d85\u8fc7 {settings.max_pdf_pages} \u9875"
                    )
                total_chars = 0
                total_stream_bytes = 0
                for number, page in enumerate(reader.pages, start=1):
                    stream = page.get_contents()
                    if stream is not None:
                        stream_size = len(stream.get_data())
                        total_stream_bytes += stream_size
                        if stream_size > PDF_STREAM_LIMIT:
                            raise DocumentError(
                                "PDF \u5355\u9875\u89e3\u538b\u5185\u5bb9\u8fc7\u5927\uff0c\u8bf7\u62c6\u5206\u540e\u91cd\u8bd5"
                            )
                        if total_stream_bytes > PDF_DOCUMENT_STREAM_LIMIT:
                            raise DocumentError(
                                "PDF \u7d2f\u8ba1\u89e3\u538b\u5185\u5bb9\u8fc7\u5927\uff0c\u8bf7\u62c6\u5206\u540e\u91cd\u8bd5"
                            )
                    text = page.extract_text() or ""
                    total_chars += len(text)
                    if total_chars > settings.max_document_chars:
                        raise DocumentError(
                            "\u6587\u6863\u6587\u5b57\u8fc7\u591a\uff0c\u8bf7\u62c6\u5206\u540e\u5bfc\u5165"
                        )
                    pages.append((number, text))
        except DocumentError:
            raise
        except Exception as exc:
            # pypdf may raise NotImplementedError/IndexError for malformed filters/objects.
            raise DocumentError(
                "\u65e0\u6cd5\u89e3\u6790 PDF\uff1b\u8bf7\u786e\u8ba4\u6587\u4ef6\u6709\u6548\uff0c\u6216\u8f6c\u6210 UTF-8 \u6587\u672c"
            ) from exc
    else:
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise DocumentError(
                "\u6587\u672c\u7f16\u7801\u4e0d\u662f UTF-8\uff0c\u8bf7\u8f6c\u6210 UTF-8 \u540e\u5bfc\u5165"
            ) from exc
        if "\x00" in text:
            raise DocumentError(
                "\u6587\u4ef6\u5305\u542b\u4e8c\u8fdb\u5236\u5185\u5bb9\uff0c\u4e0d\u662f\u53ef\u5bfc\u5165\u7684\u6587\u672c"
            )
        if kind == "md":
            metadata, text = extract_front_matter(text)
        if len(text) > settings.max_document_chars:
            raise DocumentError(
                "\u6587\u6863\u6587\u5b57\u8fc7\u591a\uff0c\u8bf7\u62c6\u5206\u540e\u5bfc\u5165"
            )
        pages = [(None, text)]

    all_chunks: list[dict] = []
    content_parts: list[str] = []
    title = Path(name).stem
    for page_number, text in pages:
        text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
        content_parts.append(text)
        if kind == "md" and page_number is None:
            # The first level-1 heading outside code blocks, not a `# comment` in a fence.
            heading = next((item for item in markdown_headings(text) if item[1] == 1), None)
            if heading:
                title = heading[2][:160]
        pieces = (
            chunk_markdown(text, settings)
            if kind == "md" and page_number is None
            else chunk_plain(text, settings)
        )
        for section, piece in pieces:
            all_chunks.append(
                {"index": len(all_chunks), "text": piece, "page": page_number, "section": section}
            )
    if not all_chunks:
        raise DocumentError(
            "\u6ca1\u6709\u63d0\u53d6\u5230\u6587\u5b57\uff1b\u626b\u63cf\u7248 PDF \u9700\u8981\u5148\u505a OCR\uff0c\u672c\u7248\u672c\u4e0d\u5305\u542b OCR"
        )
    if len(all_chunks) > settings.max_total_chunks:
        raise DocumentError(
            "\u6587\u6863\u7247\u6bb5\u8fc7\u591a\uff0c\u8bf7\u62c6\u5206\u6587\u6863\u540e\u5bfc\u5165"
        )
    return ParsedDocument(
        name=name,
        title=title,
        kind=kind,
        size=len(content),
        digest=hashlib.sha256(content).hexdigest(),
        chunks=all_chunks,
        metadata=metadata,
        content="\n\n".join(content_parts),
    )
