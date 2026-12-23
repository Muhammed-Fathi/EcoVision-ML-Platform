"""Public-output disclosure rules.

An ``uncertain`` or ``unavailable`` result must not reveal class identity through
any channel, including free-text reasons and rule names produced upstream.
Sibling-provided strings are also scrubbed of filesystem paths and bounded.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import re
from typing import Any

MAX_STRINGS = 20
MAX_STRING_CHARS = 500

# Absolute POSIX paths, Windows drive paths and UNC paths. "4/5" or "http://" do not match.
_ABS_PATH_RE = re.compile(
    r"(?:(?<![A-Za-z])[A-Za-z]:[\\/]|\\\\|(?<![\w./:])/(?=[\w.\-~]+/))[^\s'\"<>|]*"
)
_CLASS_NUMBER_RE = re.compile(r"\bclass(?:[ _\-]?id)?\s*[=:#]?\s*\d+", re.IGNORECASE)
_HASH_LIKE_RE = re.compile(r"\b[0-9a-f]{16,}\b", re.IGNORECASE)
_RULE_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.:\-]{0,63}$")
# Single words from the class map that are too generic to identify anything; the
# full conditions containing them (for example "target spot") are still matched.
_GENERIC_WORDS = frozenset(
    "with including common leaf spot target late early sour gray black yellow "
    "northern bell spotted".split()
)
_EXTRA_TERMS = ("healthy", "diseased", "leaf spot", "rot", "huanglongbing")


def scrub_paths(text: str) -> str:
    return _ABS_PATH_RE.sub("<path>", text)


def clean_strings(values: Any) -> list[str]:
    """Coerce an upstream list to bounded, path-free strings (non-strings dropped)."""
    if not isinstance(values, (list, tuple)):
        raise TypeError("expected a list of strings")
    cleaned: list[str] = []
    for value in values:
        if isinstance(value, str) and value.strip():
            cleaned.append(scrub_paths(value.strip())[:MAX_STRING_CHARS])
        if len(cleaned) >= MAX_STRINGS:
            break
    return cleaned


def _normalize(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def diagnostic_terms(class_names: Sequence[str]) -> frozenset[str]:
    """Every full name, plant, condition and distinctive word of the class map."""
    terms: set[str] = set(_EXTRA_TERMS)
    for name in class_names:
        parts = name.split("___", 1)
        for piece in (name, *parts):
            normalized = _normalize(piece)
            if normalized:
                terms.add(normalized)
        for word in _normalize(name).split():
            if len(word) >= 4 and word not in _GENERIC_WORDS:
                terms.add(word)
    return frozenset(terms)


def reveals_diagnosis(text: str, terms: Iterable[str]) -> bool:
    if _CLASS_NUMBER_RE.search(text) or _HASH_LIKE_RE.search(text) or "___" in text:
        return True
    haystack = f" {_normalize(text)} "
    return any(f" {term} " in haystack or f" {term}s " in haystack for term in terms)


def withheld_reasons(reasons: Sequence[str], terms: frozenset[str]) -> list[str]:
    return [r for r in reasons if not reveals_diagnosis(r, terms)]


def withheld_rules(rules: Sequence[str], terms: frozenset[str]) -> list[str]:
    return [r for r in rules if _RULE_ID_RE.match(r) and not reveals_diagnosis(r, terms)]


# --- Curated facts --------------------------------------------------------------

_TEXT_KEYS = ("plant", "condition", "description", "short_description")
_FLAG_KEYS = ("is_healthy", "healthy", "healthy_indicator")
_LIST_KEYS = ("typical_visual_signs", "limitations")
_SOURCE_KEYS = ("title", "publisher", "accessed_date", "accessed")


def _text(value: Any, limit: int = 2000) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()[:limit]
    return None


def _text_list(value: Any) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)):
        return []
    return [t for t in (_text(v) for v in value[:MAX_STRINGS]) if t]


def _http_url(value: Any) -> str | None:
    # CP05A (conflicts E/I): CP02's facts loader accepts https URLs only, and
    # the public surface must never emit other schemes (e.g. javascript:).
    url = _text(value)
    if url and url.lower().startswith("https://") and not any(c.isspace() for c in url):
        return url
    return None


def sanitize_knowledge(entry: Any, *, class_id: int, class_name: str) -> dict[str, Any] | None:
    """Allowlist curated fields for the predicted class; mismatched entries are dropped."""
    if not isinstance(entry, dict):
        return None
    if entry.get("class_name", class_name) != class_name or entry.get("class_id", class_id) != class_id:
        return None
    out: dict[str, Any] = {"class_id": class_id, "class_name": class_name}
    for key in _TEXT_KEYS:
        if (value := _text(entry.get(key))) is not None:
            out[key] = value
    for key in _FLAG_KEYS:
        if isinstance(entry.get(key), bool):
            out[key] = entry[key]
    for key in _LIST_KEYS:
        if key in entry:
            out[key] = _text_list(entry[key])
    sources: list[dict[str, Any]] = []
    raw_sources = entry.get("sources")
    for source in raw_sources[:MAX_STRINGS] if isinstance(raw_sources, list) else []:
        if not isinstance(source, dict):
            continue
        item: dict[str, Any] = {k: t for k in _SOURCE_KEYS if (t := _text(source.get(k))) is not None}
        if (url := _http_url(source.get("url"))) is not None:
            item["url"] = url
        if "supported_fields" in source:
            item["supported_fields"] = _text_list(source["supported_fields"])
        if item:
            sources.append(item)
    out["sources"] = sources
    return out
