"""Chinese-aware tokenization shared by retrieval and reranking.

Uses jieba for Chinese word segmentation (much cleaner than character n-grams)
with a fallback to character bigrams if jieba is unavailable. ASCII terms are
kept verbatim so product codes, function names and identifiers match exactly.
"""

from __future__ import annotations

import re
from collections import Counter

_TOKEN_RE = re.compile(r"[a-z0-9_]+|[\u3400-\u9fff]+")

STOP_WORDS = {
    "a",
    "an",
    "the",
    "is",
    "are",
    "of",
    "to",
    "in",
    "for",
    "and",
    "what",
    "how",
    "with",
    "什么",
    "怎么",
    "如何",
    "哪些",
    "一下",
    "一个",
    "这个",
    "那个",
    "可以",
    "以及",
    "是否",
    "请问",
    "为什么",
    "我们",
    "它们",
    "的是",
    "有什么",
    "需要",
    "进行",
}

try:
    import jieba

    def _segment_cjk(run: str) -> list[str]:
        return [word.strip() for word in jieba.cut(run) if word.strip()]

except ImportError:  # pragma: no cover - fallback when jieba is not installed

    def _segment_cjk(run: str) -> list[str]:
        if len(run) == 1:
            return [run]
        return [run[i : i + 2] for i in range(len(run) - 1)]


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text.lower()):
        piece = match.group()
        if re.fullmatch(r"[a-z0-9_]+", piece):
            if piece not in STOP_WORDS:
                tokens.append(piece)
        else:
            tokens.extend(word for word in _segment_cjk(piece) if word not in STOP_WORDS)
    return tokens


# Bump whenever tokenize() or chunk_terms() changes, so stored term counts are rebuilt.
TERMS_VERSION = 1


def chunk_terms(title: str, name: str, text: str) -> dict[str, int]:
    """Term counts BM25 uses for one chunk; computed once at import, not per query."""
    return dict(Counter(tokenize(f"{title} {name} {text}")))
