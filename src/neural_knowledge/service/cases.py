"""Train-only case lookup used for exact-query exclusion and safe thumbnails.

``CaseIndex`` (CP02) verifies the index files and their hashes. This module only
reads ``cases.jsonl`` after that verification succeeded, re-checks the row
invariants it relies on, and serves bytes exclusively through an allowlisted
``case_id -> relative_path`` lookup confined to the configured raw/color root.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import re
import warnings

from PIL import Image

from backend.schemas.common import ApiError
from backend.services.local_datasets import _IMAGE_EXTENSIONS, _resolve_contained_file

CASE_ID_RE = re.compile(r"^[0-9a-f]{64}$")
MAX_CASES_FILE_BYTES = 64 * 1024 * 1024
THUMBNAIL_MAX_SIDE = 160


class CaseDataError(ValueError):
    """Raised when cases.jsonl violates the CP00 row contract."""


@dataclass(frozen=True)
class CaseRecord:
    case_id: str
    relative_path: str
    class_id: int
    class_name: str
    leaf_group: str
    image_sha256: str


class CaseLookup:
    def __init__(self, records: dict[str, CaseRecord]) -> None:
        self._by_id = records
        by_sha: dict[str, list[CaseRecord]] = {}
        for record in records.values():
            by_sha.setdefault(record.image_sha256, []).append(record)
        self._by_sha = by_sha

    def __len__(self) -> int:
        return len(self._by_id)

    def get(self, case_id: str) -> CaseRecord | None:
        return self._by_id.get(case_id)

    def matching_image(self, image_sha256: str) -> list[CaseRecord]:
        return sorted(self._by_sha.get(image_sha256, []), key=lambda r: r.case_id)

    @classmethod
    def load(cls, cases_path: Path, class_names: Sequence[str]) -> CaseLookup:
        if cases_path.stat().st_size > MAX_CASES_FILE_BYTES:
            raise CaseDataError("cases.jsonl exceeds the size limit")
        records: dict[str, CaseRecord] = {}
        with cases_path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                record = _parse_row(json.loads(line), class_names, line_no)
                if record.case_id in records:
                    raise CaseDataError(f"duplicate case_id on line {line_no}")
                records[record.case_id] = record
        if not records:
            raise CaseDataError("cases.jsonl is empty")
        return cls(records)


def _parse_row(row: object, class_names: Sequence[str], line_no: int) -> CaseRecord:
    if not isinstance(row, dict):
        raise CaseDataError(f"line {line_no}: row is not an object")
    case_id = row.get("case_id")
    relative_path = row.get("relative_path")
    class_id = row.get("class_id")
    class_name = row.get("class_name")
    leaf_group = row.get("leaf_group")
    image_sha256 = row.get("image_sha256")
    if not (isinstance(relative_path, str) and relative_path):
        raise CaseDataError(f"line {line_no}: missing relative_path")
    if case_id != hashlib.sha256(relative_path.encode("utf-8")).hexdigest():
        raise CaseDataError(f"line {line_no}: case_id does not match relative_path")
    if row.get("split") != "train":
        raise CaseDataError(f"line {line_no}: only train rows are allowed")
    if (
        not isinstance(class_id, int)
        or isinstance(class_id, bool)
        or not 0 <= class_id < len(class_names)
        or class_names[class_id] != class_name
    ):
        raise CaseDataError(f"line {line_no}: class_id/class_name mismatch")
    if not (isinstance(leaf_group, str) and leaf_group):
        raise CaseDataError(f"line {line_no}: missing leaf_group")
    if not (isinstance(image_sha256, str) and CASE_ID_RE.match(image_sha256)):
        raise CaseDataError(f"line {line_no}: invalid image_sha256")
    return CaseRecord(case_id, relative_path, class_id, class_name, leaf_group, image_sha256)


def read_case_image(dataset_root: Path, record: CaseRecord, *, max_bytes: int) -> bytes:
    """Read the exact indexed image bytes from the allowlisted raw/color root."""
    parts = record.relative_path.split("/")
    if len(parts) != 2 or parts[0] != record.class_name:
        raise ApiError(status_code=404, code="CASE_NOT_FOUND", message="Case image is not available.")
    path = _resolve_contained_file(dataset_root, parts, allowed_extensions=_IMAGE_EXTENSIONS)
    with path.open("rb") as handle:
        data = handle.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ApiError(status_code=413, code="PAYLOAD_TOO_LARGE", message="Case image exceeds the size limit.")
    if hashlib.sha256(data).hexdigest() != record.image_sha256:
        raise ApiError(
            status_code=409,
            code="CASE_IMAGE_MISMATCH",
            message="The local image does not match the indexed training case.",
        )
    return data


def render_thumbnail(raw_bytes: bytes, *, max_pixels: int) -> bytes:
    """Return a bounded JPEG thumbnail (decompression-bomb and pixel-budget safe)."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw_bytes)) as img:
                if img.width <= 0 or img.height <= 0 or img.width * img.height > max_pixels:
                    raise ValueError("pixel budget exceeded")
                rgb = img.convert("RGB")
                rgb.thumbnail((THUMBNAIL_MAX_SIDE, THUMBNAIL_MAX_SIDE), Image.Resampling.LANCZOS)
                buffer = io.BytesIO()
                rgb.save(buffer, format="JPEG", quality=80, optimize=True)
                return buffer.getvalue()
    except Exception as exc:
        raise ApiError(
            status_code=422,
            code="CORRUPT_IMAGE",
            message="Case image could not be decoded safely.",
        ) from exc
