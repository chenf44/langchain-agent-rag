"""Metadata facets: which front matter values can be filtered on, and how they match.

Only top-level scalars (and scalars inside a top-level list) are filterable. Keys and
values are compared exactly after folding (NFKC, case-folded, whitespace collapsed), so
`15`, `15.0` and "15" are one value while "15%" is another; there is no substring, range
or numeric comparison. Keys that start with "_" once folded are internal and never
listed or matched. Text with control or format characters (bidi overrides, zero-width
joiners) is not filterable.

A filter can only narrow: every key must match (AND), any listed value of a key may
match (OR), and a document without the key never matches. It is a way to search less,
not a permission: whoever may send a filter may also leave it out.
"""

import json
import math
import unicodedata
from collections.abc import Iterable

MAX_FILTER_KEYS = 8
MAX_FILTER_VALUES = 20  # per key
MAX_FACET_KEY_CHARS = 64
MAX_FACET_VALUE_CHARS = 120
MAX_FACET_KEYS = 30  # keys listed by the facets endpoint
MAX_FACET_VALUES = 30  # values listed per key
# Longest percent-encoded query string GET /api/documents accepts with a filter. A
# request line has to fit the usual 8 KB of a reverse proxy; chat sends filters in a body.
MAX_FILTER_QUERY_BYTES = 6000
# Filterable (key, value) pairs kept per document, in front matter order. Real front
# matter has a handful; the cap bounds the work one crafted document can cause, and
# dropping pairs can only make a filter match less.
MAX_DOCUMENT_FACETS = 200

# {folded key: (display key, {folded value: display value})}; treat as read-only.
Facets = dict[str, tuple[str, dict[str, str]]]


class FilterError(ValueError):
    """A metadata filter was rejected. Nothing in a filter is ever silently dropped."""

    def __init__(self) -> None:
        super().__init__("元数据筛选条件不合法")


def _clean(text: str, limit: int) -> str | None:
    """Whitespace-collapsed text, or None when empty, too long or not plain text."""
    text = " ".join(text.split())
    if not text or len(text) > limit:
        return None
    # With whitespace collapsed, "not printable" means a control, format (bidi override,
    # zero-width), surrogate or unassigned character.
    return text if text.isprintable() else None


def fold(text: str) -> str:
    """Comparison form: case and full-/half-width differences do not matter."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def facet_key(key: object) -> str | None:
    """Display form of a top-level metadata key that may be listed and filtered on."""
    if not isinstance(key, str):
        return None
    key = _clean(key, MAX_FACET_KEY_CHARS)
    if key is None:
        return None
    folded = fold(key)
    # Tested on the folded form, so a full-width underscore hides a key as well.
    return key if folded and not folded.startswith("_") else None


def facet_text(value: object) -> str | None:
    """Display text of one filterable scalar; None for anything else (maps, null, long text)."""
    if isinstance(value, bool):  # before int: bool is an int subclass
        return "true" if value else "false"
    if isinstance(value, int):
        try:
            return _clean(str(value), MAX_FACET_VALUE_CHARS)
        except ValueError:  # beyond Python's int-to-text digit limit
            return None
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        whole = value.is_integer() and abs(value) < 1e15
        return str(int(value)) if whole else repr(value)
    if isinstance(value, str):
        value = _clean(value, MAX_FACET_VALUE_CHARS)
        return value if value and fold(value) else None
    return None


def document_facets(metadata: object) -> Facets:
    """The filterable keys and values of one document's parsed metadata."""
    result: Facets = {}
    if not isinstance(metadata, dict):
        return result
    budget = MAX_DOCUMENT_FACETS
    for raw_key, raw_value in metadata.items():
        key = facet_key(raw_key)
        if key is None:
            continue
        for item in raw_value if isinstance(raw_value, list) else [raw_value]:
            text = facet_text(item)
            if text is None:
                continue
            if budget <= 0:
                return result
            known = result.setdefault(fold(key), (key, {}))[1]
            if fold(text) not in known:
                known[fold(text)] = text
                budget -= 1
    return result


def stored_facets(metadata_json: str | None) -> Facets:
    """Facets of one raw `documents.metadata` value, as stored by any version."""
    if not metadata_json or metadata_json == "{}":
        return {}
    try:
        metadata = json.loads(metadata_json)
    except (TypeError, ValueError, RecursionError):
        return {}  # an unreadable row has no filterable metadata
    return document_facets(metadata)


def parse_filter(raw: object) -> dict[str, list[str]]:
    """Validate a client-supplied filter into {key: [value text, ...]}.

    Accepts an object whose values are lists of strings, numbers or booleans. Anything
    else raises FilterError: an ignored entry would turn a typo into a broader search.
    `None` and `{}` mean "no filter".
    """
    if raw is None:
        return {}
    if not isinstance(raw, dict) or len(raw) > MAX_FILTER_KEYS:
        raise FilterError
    result: dict[str, list[str]] = {}
    seen: set[str] = set()
    for raw_key, raw_values in raw.items():
        key = facet_key(raw_key)
        if key is None or fold(key) in seen:  # the same key twice once folded is ambiguous
            raise FilterError
        seen.add(fold(key))
        if not isinstance(raw_values, list) or not 1 <= len(raw_values) <= MAX_FILTER_VALUES:
            raise FilterError
        texts: dict[str, str] = {}
        for value in raw_values:
            text = facet_text(value)
            if text is None:
                raise FilterError
            # Values equal after folding are one value (OR of a value with itself).
            texts.setdefault(fold(text), text)
        result[key] = list(texts.values())
    return result


def fold_filter(metadata_filter: dict[str, list[str]]) -> dict[str, set[str]]:
    return {fold(key): {fold(value) for value in values} for key, values in metadata_filter.items()}


def matches(have: Facets, wanted: dict[str, set[str]]) -> bool:
    """True when every wanted key has at least one of its wanted values in `have`."""
    return all(
        key in have and not values.isdisjoint(have[key][1]) for key, values in wanted.items()
    )


def summarize(rows: Iterable[Facets]) -> dict:
    """Bounded listing of keys, values and document counts for the facets endpoint.

    `rows` holds one entry per document of the library, empty for a document without
    filterable metadata; those are counted, because no filter can ever reach them.
    """
    keys: dict[str, dict] = {}
    documents = without = 0
    for found in rows:
        documents += 1
        without += not found
        for folded_key, (key, values) in found.items():
            entry = keys.setdefault(folded_key, {"key": key, "documents": 0, "values": {}})
            entry["documents"] += 1
            for folded, text in values.items():
                slot = entry["values"].setdefault(folded, [text, 0])
                slot[1] += 1

    def order(item: tuple[str, dict]) -> tuple[bool, int, str]:
        # Keys that group documents (some value occurs twice) before free text such as a
        # title, where every document has its own value; then by how many documents.
        folded_key, entry = item
        grouping = any(count > 1 for _, count in entry["values"].values())
        return (not grouping, -entry["documents"], folded_key)

    facets = []
    for _, entry in sorted(keys.items(), key=order)[:MAX_FACET_KEYS]:
        values = sorted(entry["values"].items(), key=lambda item: (-item[1][1], item[0]))
        facets.append(
            {
                "key": entry["key"],
                "documents": entry["documents"],
                "values": [
                    {"value": text, "count": count}
                    for _, (text, count) in values[:MAX_FACET_VALUES]
                ],
                "total_values": len(values),
            }
        )
    return {
        "facets": facets,
        "total_keys": len(keys),
        "documents": documents,
        "without_metadata": without,
    }
