"""Verified loading of the symbolic knowledge base.

Implements ``load_facts`` from the "Knowledge B" part of docs/A6_NEURAL_KNOWLEDGE_CONTRACT.md.

A record holds general reference knowledge about a class. ``typical_visual_signs`` are signs that
the cited sources describe for that class. They are never signs seen in an uploaded image.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

from ._common import is_int, parse_json

SCHEMA_VERSION = "1.0"
CONDITION_TYPES = ("disease", "pest", "healthy")
SOURCED_FIELDS = ("description", "typical_visual_signs", "limitations")
RECORD_FIELDS = {
    "class_id",
    "class_name",
    "plant",
    "condition",
    "condition_type",
    "is_healthy",
    "description",
    "typical_visual_signs",
    "limitations",
    "sources",
}
SOURCE_FIELDS = {"title", "url", "publisher", "accessed_date", "supported_fields"}


class KnowledgeBaseError(ValueError):
    """The knowledge base file failed verification."""


def _is_text(value: object) -> bool:
    return isinstance(value, str) and value != "" and value == value.strip()


def _is_text_list(value: object) -> bool:
    return isinstance(value, list) and len(value) > 0 and all(_is_text(item) for item in value)


def _source_problem(source: object) -> str | None:
    if not isinstance(source, dict) or source.keys() != SOURCE_FIELDS:
        return "a source has the wrong fields"
    if not _is_text(source["title"]) or not _is_text(source["publisher"]):
        return "a source lacks a title or publisher"
    if not _is_text(source["url"]):
        return "a source lacks a URL"
    try:
        url = urlsplit(source["url"])
        is_https = url.scheme == "https" and bool(url.hostname)
    except ValueError:  # for example "https://["
        is_https = False
    if not is_https:
        return "a source URL is not an https address"
    try:
        date.fromisoformat(source["accessed_date"])
    except (TypeError, ValueError):
        return "a source has no valid accessed_date"
    supported = source["supported_fields"]
    if not _is_text_list(supported) or not set(supported) <= set(SOURCED_FIELDS):
        return "a source does not say which fields it supports"
    return None


def _record_problem(record: object, class_id: int, class_name: str) -> str | None:
    if not isinstance(record, dict) or record.keys() != RECORD_FIELDS:
        return "fields differ from the schema"
    if not is_int(record["class_id"]) or record["class_id"] != class_id:
        return "class_id is not the canonical ID"
    if record["class_name"] != class_name:
        return "class_name is not the canonical name"

    plant, _, condition = class_name.partition("___")
    if record["plant"] != plant.replace("_", " "):
        return "plant does not match the class name"
    if record["condition_type"] not in CONDITION_TYPES:
        return "condition_type is unknown"
    healthy = condition == "healthy"
    if record["is_healthy"] is not healthy or (record["condition_type"] == "healthy") != healthy:
        return "healthy indicator does not match the class name"
    if not _is_text(record["condition"]) or not _is_text(record["description"]):
        return "condition or description is empty"
    if not all(_is_text_list(record[field]) for field in ("typical_visual_signs", "limitations")):
        return "typical_visual_signs or limitations is empty"

    if not isinstance(record["sources"], list):
        return "sources is not a list"
    supported: set[str] = set()
    for source in record["sources"]:
        problem = _source_problem(source)
        if problem:
            return problem
        supported.update(source["supported_fields"])
    unsupported = [field for field in SOURCED_FIELDS if field not in supported]
    if unsupported:
        return f"no source supports {', '.join(unsupported)}"
    return None


def load_facts(path: Path, class_names: Sequence[str]) -> Mapping[str, dict]:
    """Return one record per canonical class, keyed by exact class name and in ID order.

    Raises ``KnowledgeBaseError`` unless the file covers ``class_names`` exactly and names a
    source for every descriptive field.
    """
    path = Path(path)
    try:
        content = parse_json(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise KnowledgeBaseError(f"Cannot read {path.name}.") from exc
    except ValueError as exc:
        raise KnowledgeBaseError(f"{path.name} is not valid JSON.") from exc
    if not isinstance(content, dict) or content.get("schema_version") != SCHEMA_VERSION:
        raise KnowledgeBaseError(f"{path.name} has an unsupported schema_version.")

    records = content.get("classes")
    if not isinstance(records, list) or len(records) != len(class_names):
        raise KnowledgeBaseError(f"{path.name} does not hold {len(class_names)} class records.")
    for class_id, (record, class_name) in enumerate(zip(records, class_names)):
        problem = _record_problem(record, class_id, class_name)
        if problem:
            raise KnowledgeBaseError(f"{path.name}, class {class_id}: {problem}.")
    return {record["class_name"]: record for record in records}
