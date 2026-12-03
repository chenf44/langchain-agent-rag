"""Parse untrusted uploads as data; never execute or persist user-supplied paths.

Improvements over a naive fixed-size splitter:
- YAML front matter is extracted into document metadata and excluded from chunks.
- Markdown is chunked on heading boundaries with the heading path kept as context.
"""

import hashlib
import io
import re
from dataclasses import dataclass, field
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader, apply_configuration

from app.config import Settings


class DocumentError(ValueError):
    """An actionable import error safe to show to a user."""


PDF_STREAM_LIMIT = 8 * 1024 * 1024
PDF_DOCUMENT_STREAM_LIMIT = 40 * 1024 * 1024

FRONT_MATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n?", re.DOTALL)
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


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


def parse_front_matter(block: str) -> dict:
    """Parse simple `key: value` YAML front matter without a YAML dependency.

    Values may be single/double quoted or bare. Nested/complex YAML is kept under
    `_raw` rather than silently mis-parsed.
    """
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


def extract_front_matter(text: str) -> tuple[dict, str]:
    match = FRONT_MATTER_RE.match(text)
    if not match:
        return {}, text
    return parse_front_matter(match.group(1)), text[match.end() :]


def split_markdown_sections(text: str) -> list[tuple[str, str]]:
    """Split into (heading-path, verbatim-section-text) at Markdown headings.

    Section text is sliced verbatim from the source (heading line through its
    body), so a section that already fits is never reformatted.
    """
    matches = list(re.finditer(r"^#{1,6}\s+.+$", text, re.MULTILINE))
    sections: list[tuple[str, str]] = []
    if not matches:
        return [("", text)] if text.strip() else []
    if matches[0].start() > 0:
        preamble = text[: matches[0].start()]
        if preamble.strip():
            sections.append(("", preamble))
    header_levels: dict[int, str] = {}
    for index, match in enumerate(matches):
        start = match.start()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        raw = text[start:end]
        heading = HEADING_RE.match(match.group(0))
        level = len(heading.group(1))
        header_levels = {k: v for k, v in header_levels.items() if k < level}
        header_levels[level] = heading.group(2)
        path = " \u203a ".join(header_levels[k] for k in sorted(header_levels))
        sections.append((path, raw))
    return sections


def _sub_split(body: str, settings: Settings) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", "\u3002", "\uff01", "\uff1f", "\uff1b", " ", ""],
        keep_separator=True,
        strip_whitespace=True,
    )
    return [part for part in splitter.split_text(body) if part.strip()]


def chunk_markdown(text: str, settings: Settings) -> list[str]:
    """Heading-anchored chunks. A fitting section stays verbatim; an oversized one
    is split, with later pieces carrying the heading path as context."""
    chunks: list[str] = []
    for path, raw in split_markdown_sections(text):
        if not raw.strip():
            continue
        if len(raw) <= settings.chunk_size:
            chunks.append(raw.strip())
            continue
        for index, part in enumerate(_sub_split(raw, settings)):
            if index == 0:
                chunks.append(part.strip())  # first piece already begins with the heading
            else:
                chunks.append((f"{path}\n\n{part}" if path else part).strip())
    return [chunk for chunk in chunks if chunk]


def chunk_plain(text: str, settings: Settings) -> list[str]:
    return _sub_split(text, settings)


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
            heading = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
            if heading:
                title = heading.group(1).strip()[:160]
        pieces = (
            chunk_markdown(text, settings)
            if kind == "md" and page_number is None
            else chunk_plain(text, settings)
        )
        for piece in pieces:
            all_chunks.append({"index": len(all_chunks), "text": piece, "page": page_number})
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
