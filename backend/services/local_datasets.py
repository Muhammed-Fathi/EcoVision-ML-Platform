"""Safe, opt-in, allowlisted local dataset browsing services for EcoVision CP04.

Security & performance invariants:
- Local browsing is strictly disabled/unavailable unless the operator explicitly
  configures the relevant environment variable AND ``ECOVISION_ENABLE_LOCAL_DATASET_BROWSER``
  is not set to false.
- No default absolute paths (e.g. Windows drive paths) exist anywhere in code.
- No API response ever exposes absolute local filesystem paths or OS exception strings.
- All file access validates zero symlink hops, containment inside the configured root,
  strict extension allowlists, and opaque/validated record identifiers.
- PlantVillage directory index and split provenance map are cached lazily per root stat.
- Air quality CSVs are parsed lazily ONE station at a time and cached per file stat.
- Forest cover (581,012 rows / ~75 MB) uses a compact streaming byte-offset index
  (~5.2 MB RAM total) for O(1) seek+readline pagination and random access without
  loading the full raw dataset into memory or rescanning on every request.
- Ground-truth labels/targets are strictly separated from model input payloads.
"""

from __future__ import annotations

from array import array
from collections import OrderedDict, Counter
import csv
from dataclasses import dataclass
from datetime import datetime, timedelta
import hashlib
import io
import json
import math
from pathlib import Path
import random
import re
import threading
from typing import Any, Sequence

from PIL import Image

from backend.config import (
    DEFAULT_LOCAL_DATASET_PAGE_LIMIT,
    MAX_LOCAL_DATASET_PAGE_LIMIT,
    MAX_LOCAL_FOREST_FILE_BYTES,
    MAX_LOCAL_IMAGE_FILE_BYTES,
    MAX_LOCAL_STATION_CSV_BYTES,
    MAX_LOCAL_THUMBNAIL_CACHE_ENTRIES,
    MAX_LOCAL_THUMBNAIL_PX,
    Settings,
)
from backend.schemas.classification import ClassificationPredictRequest
from backend.schemas.common import ApiError, ValidationApiError
from backend.schemas.local_datasets import (
    AvailabilityReason,
    LocalAirQualitySequenceResponse,
    LocalAirQualityStationInfo,
    LocalAirQualityStatus,
    LocalForestClassCount,
    LocalForestDatasetStatus,
    LocalForestGroundTruth,
    LocalForestRecordResponse,
    LocalImageClassSummary,
    LocalImageDatasetStatus,
    LocalImageEvaluation,
    LocalImageGroundTruth,
    LocalImagePredictResponse,
    LocalImageRecordDetail,
    LocalImageRecordSummary,
    LocalImageRecordsPage,
    LocalImageSourceInfo,
    LocalPlantGroupSummary,
    SplitLabel,
)
from backend.schemas.regression import RegressionHistoryItem, RegressionPredictRequest
from backend.services.artifacts import ArtifactRegistry
from backend.services.predictions import PredictionService
from src.classification import features as clf_features
from src.regression import features as reg_features

_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"})
_FOREST_EXTENSIONS: frozenset[str] = frozenset({".data", ".csv", ".txt"})
_RECORD_ID_HEX_RE = re.compile(r"^[0-9a-f]{24}$")
_TIMESTAMP_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2}) (\d{2}):00:00$")
_PRSA_FILENAME_RE = re.compile(r"^PRSA_Data_([A-Za-z]+)_\d{8}-\d{8}\.csv$")
_VALID_STATIONS: frozenset[str] = frozenset(
    {
        "Aotizhongxin",
        "Changping",
        "Dingling",
        "Dongsi",
        "Guanyuan",
        "Gucheng",
        "Huairou",
        "Nongzhanguan",
        "Shunyi",
        "Tiantan",
        "Wanliu",
        "Wanshouxigong",
    }
)
_VALID_WIND_DIRS: frozenset[str] = frozenset(
    {
        "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
        "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW",
    }
)
_VALID_SPLITS: frozenset[str] = frozenset({"train", "validation", "test", "unknown"})
_REQUIRED_PRSA_COLUMNS: tuple[str, ...] = (
    "year", "month", "day", "hour",
    "PM2.5", "PM10", "SO2", "NO2", "CO", "O3",
    "TEMP", "PRES", "DEWP", "RAIN", "wd", "WSPM",
    "station",
)
_MISSING_TOKENS: frozenset[str] = frozenset({"", "na", "n/a", "nan", "null", "none"})
_HISTORY_HOURS = reg_features.HISTORY_HOURS  # 168

_SPLIT_NOTE_UNMAPPED = (
    "Record was not found in the committed split manifest (for example, excluded "
    "duplicate or custom addition), so split membership is reported as unknown."
)
_SPLIT_NOTE_MANIFEST = "Split membership verified from repository results/images/split_manifest.csv."
_SPLIT_NOTE_AIR_EXACT = (
    "Split membership computed from global chronological target-time boundaries in "
    "results/regression/split_summary.json."
)
_SPLIT_NOTE_AIR_PURGED = (
    "Boundary-purged observation or missing observed t+1h PM2.5 target; split "
    "membership is reported as unknown."
)
_SPLIT_NOTE_FOREST_UNKNOWN = (
    "Per-row Covertype split manifest is not committed in this repository. "
    "Split membership is explicitly reported as unknown rather than inferred."
)


def _is_unsafe_segment(name: str) -> bool:
    if not name or "\x00" in name or "/" in name or "\\" in name or ":" in name:
        return True
    if name in {".", ".."} or name.startswith("."):
        return True
    return False


def _validate_root_dir(raw_path: Path) -> tuple[Path | None, AvailabilityReason, str]:
    """Validate an explicitly configured local directory root without leaking paths."""
    try:
        if raw_path.is_symlink():
            return None, "symlink_rejected", "Configured local dataset root must not be a symbolic link."
        if not raw_path.exists():
            return None, "directory_not_found", "Configured local dataset directory was not found on this host."
        if not raw_path.is_dir():
            return None, "invalid_layout", "Configured local dataset path is not a directory."
        resolved = raw_path.resolve(strict=True)
    except OSError:
        return None, "directory_not_found", "Configured local dataset directory is not accessible on this host."
    return resolved, "ready", "Local dataset directory is accessible."


def _resolve_contained_file(
    root_resolved: Path,
    rel_parts: Sequence[str],
    *,
    allowed_extensions: frozenset[str],
) -> Path:
    """Resolve a relative path strictly inside ``root_resolved`` rejecting symlinks and traversal."""
    if not rel_parts:
        raise ApiError(status_code=400, code="INVALID_RECORD_ID", message="Invalid record path segments.")
    current = root_resolved
    for part in rel_parts:
        if _is_unsafe_segment(part):
            raise ApiError(status_code=400, code="INVALID_RECORD_ID", message="Rejected unsafe path segment.")
        current = current / part
        try:
            if current.is_symlink():
                raise ApiError(
                    status_code=403,
                    code="SYMLINK_REJECTED",
                    message="Symbolic links inside local datasets are not permitted.",
                )
        except OSError as exc:
            raise ApiError(status_code=404, code="RECORD_NOT_FOUND", message="Dataset record not accessible.") from exc

    if current.suffix.lower() not in allowed_extensions:
        raise ApiError(
            status_code=415,
            code="UNSUPPORTED_FORMAT",
            message="Dataset file extension is not in the allowlist.",
        )
    try:
        resolved = current.resolve(strict=True)
        resolved.relative_to(root_resolved)
    except (OSError, ValueError) as exc:
        raise ApiError(status_code=403, code="PATH_ESCAPE_REJECTED", message="Record path escapes dataset root.") from exc
    if not resolved.is_file():
        raise ApiError(status_code=404, code="RECORD_NOT_FOUND", message="Dataset record file not found.")
    return resolved


def _hash_record_id(rel_posix: str) -> str:
    return hashlib.sha256(rel_posix.encode("utf-8")).hexdigest()[:24]


def _parse_float_or_none(raw: str | None) -> float | None:
    if raw is None:
        return None
    text = raw.strip()
    if text.lower() in _MISSING_TOKENS:
        return None
    val = float(text)
    if not math.isfinite(val):
        return None
    return val


def _parse_wd_or_none(raw: str | None) -> str | None:
    if raw is None:
        return None
    text = raw.strip()
    if text.lower() in _MISSING_TOKENS:
        return None
    if text not in _VALID_WIND_DIRS:
        return None
    return text


def _parse_split_label(raw: str | None) -> SplitLabel:
    if raw == "train":
        return "train"
    if raw == "validation":
        return "validation"
    if raw == "test":
        return "test"
    return "unknown"


def _parse_timestamp_hour(raw: str) -> datetime:
    match = _TIMESTAMP_RE.match(raw.strip())
    if not match:
        raise ValidationApiError(
            "Timestamp must match exact hourly format 'YYYY-MM-DD HH:00:00'.",
            code="INVALID_TIMESTAMP",
        )
    year, month, day, hour = (int(g) for g in match.groups())
    try:
        return datetime(year, month, day, hour, 0, 0)
    except ValueError as exc:
        raise ValidationApiError(
            "Timestamp is not a valid calendar hour.",
            code="INVALID_TIMESTAMP",
        ) from exc


# ---------------------------------------------------------------------------
# PlantVillage Local Image Dataset Index & Browser
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _PlantImageEntry:
    record_id: str
    rel_posix: str
    class_name: str
    filename: str
    plant: str
    disease: str
    label: str
    is_healthy: bool
    split: SplitLabel


@dataclass
class _PlantIndex:
    signature: tuple[Any, ...]
    root_resolved: Path
    entries: list[_PlantImageEntry]
    by_id: dict[str, _PlantImageEntry]
    plants_summary: list[LocalPlantGroupSummary]
    splits_summary: dict[str, int]
    split_manifest_loaded: bool


class LocalPlantDatasetService:
    """Bounded, allowlisted, cached browser for a local PlantVillage raw/color folder."""

    def __init__(self, settings: Settings, registry: ArtifactRegistry, predictions: PredictionService) -> None:
        self.settings = settings
        self.registry = registry
        self.predictions = predictions
        self._lock = threading.Lock()
        self._index: _PlantIndex | None = None
        self._thumb_cache: OrderedDict[tuple[str, str], bytes] = OrderedDict()

    def _class_catalog(self) -> dict[str, dict[str, Any]]:
        try:
            meta = self.registry.get_metadata("images")
        except Exception:
            meta = {}
        catalog: dict[str, dict[str, Any]] = {}
        details = meta.get("class_details")
        if isinstance(details, list):
            for entry in details:
                if isinstance(entry, dict) and entry.get("class_name"):
                    cname = str(entry["class_name"])
                    catalog[cname] = {
                        "plant": str(entry.get("plant") or cname.split("___", 1)[0].replace("_", " ")),
                        "disease": str(entry.get("disease") or (cname.split("___", 1)[1].replace("_", " ") if "___" in cname else cname)),
                        "label": str(entry.get("label") or cname.replace("___", " — ").replace("_", " ")),
                        "is_healthy": bool(entry.get("is_healthy", "healthy" in cname.lower())),
                    }
        if not catalog and isinstance(meta.get("class_names"), list):
            for raw_name in meta["class_names"]:
                cname = str(raw_name)
                parts = cname.split("___", 1)
                plant = parts[0].replace("_", " ").strip()
                disease = parts[1].replace("_", " ").strip() if len(parts) > 1 else cname
                catalog[cname] = {
                    "plant": plant,
                    "disease": disease,
                    "label": f"{plant} — {disease}",
                    "is_healthy": disease.lower() == "healthy",
                }
        return catalog

    def _load_split_manifest(self) -> tuple[dict[str, SplitLabel], bool]:
        manifest_path = self.settings.repo_root / "results" / "images" / "split_manifest.csv"
        if not manifest_path.is_file():
            return {}, False
        mapping: dict[str, SplitLabel] = {}
        try:
            with manifest_path.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    rel = (row.get("relative_path") or "").strip().replace("\\", "/")
                    if rel:
                        mapping[rel] = _parse_split_label(row.get("split"))
        except OSError:
            return {}, False
        return mapping, True

    def _availability(self) -> tuple[Path | None, AvailabilityReason, str]:
        if not self.settings.local_dataset_browser_enabled:
            return (
                None,
                "disabled",
                "Local dataset browsing is disabled by ECOVISION_ENABLE_LOCAL_DATASET_BROWSER=false.",
            )
        configured_path = self.settings.local_plant_dataset_dir
        if configured_path is None:
            return (
                None,
                "not_configured",
                (
                    "No local PlantVillage directory is configured. Set "
                    "ECOVISION_LOCAL_PLANT_DATASET_DIR before starting the backend, "
                    "or use Upload Your Own Image."
                ),
            )
        return _validate_root_dir(configured_path)

    def _get_or_build_index(self) -> tuple[_PlantIndex | None, AvailabilityReason, str]:
        root_resolved, reason, message = self._availability()
        if root_resolved is None:
            return None, reason, message

        catalog = self._class_catalog()
        if not catalog:
            return None, "invalid_layout", "Image model metadata class allowlist is unavailable."

        try:
            root_stat = root_resolved.stat()
            child_dirs = sorted(
                d.name
                for d in root_resolved.iterdir()
                if not _is_unsafe_segment(d.name) and d.name in catalog and d.is_dir() and not d.is_symlink()
            )
        except OSError:
            return None, "directory_not_found", "Unable to inspect configured local PlantVillage directory."

        if not child_dirs:
            return (
                None,
                "invalid_layout",
                (
                    "Configured directory does not contain recognized PlantVillage class folders "
                    "(expected subdirectories matching the 38 supported classes)."
                ),
            )

        sig_parts: list[Any] = [str(root_resolved), root_stat.st_mtime_ns, len(child_dirs)]
        for cname in child_dirs:
            try:
                sig_parts.append((cname, (root_resolved / cname).stat().st_mtime_ns))
            except OSError:
                sig_parts.append((cname, 0))
        signature = tuple(sig_parts)

        with self._lock:
            if self._index is not None and self._index.signature == signature:
                if not self._index.entries:
                    return None, "no_valid_records", "No supported image files found in recognized class folders."
                return self._index, "ready", "Local PlantVillage dataset is ready."

            split_map, split_loaded = self._load_split_manifest()
            entries: list[_PlantImageEntry] = []
            by_id: dict[str, _PlantImageEntry] = {}
            class_counts: Counter[str] = Counter()
            split_counts: Counter[str] = Counter()

            for cname in child_dirs:
                class_dir = root_resolved / cname
                info = catalog[cname]
                try:
                    children = sorted(class_dir.iterdir(), key=lambda p: p.name.lower())
                except OSError:
                    continue
                for candidate in children:
                    name = candidate.name
                    if _is_unsafe_segment(name) or candidate.is_symlink():
                        continue
                    if candidate.suffix.lower() not in _IMAGE_EXTENSIONS:
                        continue
                    try:
                        if not candidate.is_file():
                            continue
                    except OSError:
                        continue
                    rel_posix = f"{cname}/{name}"
                    rec_id = _hash_record_id(rel_posix)
                    split_val = split_map.get(rel_posix, "unknown")
                    entry = _PlantImageEntry(
                        record_id=rec_id,
                        rel_posix=rel_posix,
                        class_name=cname,
                        filename=name,
                        plant=info["plant"],
                        disease=info["disease"],
                        label=info["label"],
                        is_healthy=info["is_healthy"],
                        split=split_val,
                    )
                    entries.append(entry)
                    by_id[rec_id] = entry
                    class_counts[cname] += 1
                    split_counts[split_val] += 1

            plant_buckets: dict[str, list[LocalImageClassSummary]] = {}
            for cname in sorted(class_counts.keys()):
                info = catalog[cname]
                plant_name = info["plant"]
                plant_buckets.setdefault(plant_name, []).append(
                    LocalImageClassSummary(
                        class_name=cname,
                        plant=plant_name,
                        disease=info["disease"],
                        label=info["label"],
                        is_healthy=info["is_healthy"],
                        count=class_counts[cname],
                    )
                )
            plants_summary = [
                LocalPlantGroupSummary(
                    plant=plant_name,
                    count=sum(c.count for c in cls_list),
                    classes=cls_list,
                )
                for plant_name, cls_list in sorted(plant_buckets.items(), key=lambda kv: kv[0].lower())
            ]

            index = _PlantIndex(
                signature=signature,
                root_resolved=root_resolved,
                entries=entries,
                by_id=by_id,
                plants_summary=plants_summary,
                splits_summary={k: int(split_counts.get(k, 0)) for k in ("train", "validation", "test", "unknown")},
                split_manifest_loaded=split_loaded,
            )
            self._index = index
            self._thumb_cache.clear()

            if not entries:
                return None, "no_valid_records", "No supported image files found in recognized class folders."
            return index, "ready", f"Indexed {len(entries)} local PlantVillage image(s)."

    def _require_index(self) -> _PlantIndex:
        index, reason, message = self._get_or_build_index()
        if index is None:
            status_code = 403 if reason == "symlink_rejected" else 503
            raise ApiError(status_code=status_code, code=f"LOCAL_DATASET_{reason.upper()}", message=message)
        return index

    def _to_summary(self, entry: _PlantImageEntry) -> LocalImageRecordSummary:
        return LocalImageRecordSummary(
            record_id=entry.record_id,
            filename=entry.filename,
            display_label=entry.label,
            class_name=entry.class_name,
            plant=entry.plant,
            disease=entry.disease,
            is_healthy=entry.is_healthy,
            split=entry.split,
            thumbnail_url=f"/api/v1/local-datasets/images/records/{entry.record_id}/thumbnail",
        )

    def _filter_entries(
        self,
        index: _PlantIndex,
        *,
        plant: str | None = None,
        class_name: str | None = None,
        split: str | None = None,
    ) -> list[_PlantImageEntry]:
        if split is not None and split not in _VALID_SPLITS:
            raise ValidationApiError(
                f"Invalid split filter {split!r}. Expected one of train, validation, test, unknown.",
                code="INVALID_FILTER",
            )
        result = index.entries
        if plant:
            result = [e for e in result if e.plant == plant]
        if class_name:
            result = [e for e in result if e.class_name == class_name]
        if split:
            result = [e for e in result if e.split == split]
        return result

    def _validate_record_id(self, index: _PlantIndex, record_id: str) -> _PlantImageEntry:
        if not _RECORD_ID_HEX_RE.match(record_id):
            raise ApiError(
                status_code=400,
                code="INVALID_RECORD_ID",
                message="Record ID must be a valid 24-character lowercase hexadecimal identifier.",
            )
        entry = index.by_id.get(record_id)
        if entry is None:
            raise ApiError(
                status_code=404,
                code="RECORD_NOT_FOUND",
                message="No local image record matches the requested identifier.",
            )
        return entry

    def get_status(self) -> LocalImageDatasetStatus:
        configured = self.settings.local_plant_dataset_dir is not None
        enabled = self.settings.local_dataset_browser_enabled
        index, reason, message = self._get_or_build_index()
        if index is None:
            return LocalImageDatasetStatus(
                enabled=enabled,
                configured=configured,
                available=False,
                reason=reason,
                message=message,
            )
        total_classes = sum(len(p.classes) for p in index.plants_summary)
        return LocalImageDatasetStatus(
            enabled=enabled,
            configured=configured,
            available=True,
            reason="ready",
            message=message,
            total_records=len(index.entries),
            plant_count=len(index.plants_summary),
            class_count=total_classes,
            splits_summary=index.splits_summary,
            split_manifest_loaded=index.split_manifest_loaded,
            plants=index.plants_summary,
        )

    def list_records(
        self,
        *,
        plant: str | None = None,
        class_name: str | None = None,
        split: str | None = None,
        offset: int = 0,
        limit: int = DEFAULT_LOCAL_DATASET_PAGE_LIMIT,
    ) -> LocalImageRecordsPage:
        index = self._require_index()
        bounded_offset = max(0, offset)
        bounded_limit = max(1, min(limit, MAX_LOCAL_DATASET_PAGE_LIMIT))
        filtered = self._filter_entries(index, plant=plant, class_name=class_name, split=split)
        page = filtered[bounded_offset : bounded_offset + bounded_limit]
        return LocalImageRecordsPage(
            items=[self._to_summary(e) for e in page],
            offset=bounded_offset,
            limit=bounded_limit,
            total=len(filtered),
            has_more=(bounded_offset + len(page)) < len(filtered),
            plant_filter=plant,
            class_filter=class_name,
            split_filter=_parse_split_label(split) if split else None,
        )

    def _build_detail(self, scope: list[_PlantImageEntry], entry: _PlantImageEntry) -> LocalImageRecordDetail:
        pos = 0
        for idx, item in enumerate(scope):
            if item.record_id == entry.record_id:
                pos = idx
                break
        else:
            scope = [entry]
            pos = 0
        prev_id = scope[pos - 1].record_id if pos > 0 else None
        next_id = scope[pos + 1].record_id if pos + 1 < len(scope) else None
        return LocalImageRecordDetail(
            record=self._to_summary(entry),
            position_in_scope=pos,
            total_in_scope=len(scope),
            prev_record_id=prev_id,
            next_record_id=next_id,
        )

    def get_record_detail(
        self,
        record_id: str,
        *,
        plant: str | None = None,
        class_name: str | None = None,
        split: str | None = None,
    ) -> LocalImageRecordDetail:
        index = self._require_index()
        entry = self._validate_record_id(index, record_id)
        scope = self._filter_entries(index, plant=plant, class_name=class_name, split=split)
        return self._build_detail(scope, entry)

    def get_random_record(
        self,
        *,
        plant: str | None = None,
        class_name: str | None = None,
        split: str | None = None,
    ) -> LocalImageRecordDetail:
        index = self._require_index()
        scope = self._filter_entries(index, plant=plant, class_name=class_name, split=split)
        if not scope:
            raise ApiError(
                status_code=404,
                code="NO_MATCHING_RECORDS",
                message="No local image records match the selected filters.",
            )
        chosen = random.SystemRandom().choice(scope)
        return self._build_detail(scope, chosen)

    def _read_entry_bytes(self, index: _PlantIndex, entry: _PlantImageEntry) -> bytes:
        file_path = _resolve_contained_file(
            index.root_resolved,
            (entry.class_name, entry.filename),
            allowed_extensions=_IMAGE_EXTENSIONS,
        )
        size = file_path.stat().st_size
        if size <= 0:
            raise ValidationApiError("Local image file is empty.", code="EMPTY_IMAGE")
        if size > MAX_LOCAL_IMAGE_FILE_BYTES:
            raise ApiError(
                status_code=413,
                code="PAYLOAD_TOO_LARGE",
                message=f"Local image exceeds maximum allowed size ({MAX_LOCAL_IMAGE_FILE_BYTES} bytes).",
            )
        return file_path.read_bytes()

    def get_thumbnail_jpeg(self, record_id: str) -> bytes:
        index = self._require_index()
        entry = self._validate_record_id(index, record_id)
        cache_key = (str(index.signature[1]), record_id)
        with self._lock:
            cached = self._thumb_cache.get(cache_key)
            if cached is not None:
                self._thumb_cache.move_to_end(cache_key)
                return cached

        raw_bytes = self._read_entry_bytes(index, entry)
        try:
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(io.BytesIO(raw_bytes)) as img:
                    if img.width <= 0 or img.height <= 0 or (img.width * img.height) > self.settings.max_image_pixels:
                        raise ValidationApiError("Image dimensions exceed safety limits.", code="CORRUPT_IMAGE")
                    rgb = img.convert("RGB")
                    rgb.thumbnail((MAX_LOCAL_THUMBNAIL_PX, MAX_LOCAL_THUMBNAIL_PX), Image.Resampling.LANCZOS)
                    buf = io.BytesIO()
                    rgb.save(buf, format="JPEG", quality=80, optimize=True)
                    thumb = buf.getvalue()
        except ValidationApiError:
            raise
        except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
            raise ApiError(
                status_code=413,
                code="PAYLOAD_TOO_LARGE",
                message="Image rejected by decompression-bomb protection.",
            ) from exc
        except Exception as exc:
            raise ValidationApiError("Local image could not be decoded for thumbnail.", code="CORRUPT_IMAGE") from exc

        with self._lock:
            self._thumb_cache[cache_key] = thumb
            self._thumb_cache.move_to_end(cache_key)
            while len(self._thumb_cache) > MAX_LOCAL_THUMBNAIL_CACHE_ENTRIES:
                self._thumb_cache.popitem(last=False)
        return thumb

    def predict_record(self, record_id: str) -> LocalImagePredictResponse:
        index = self._require_index()
        entry = self._validate_record_id(index, record_id)
        raw_bytes = self._read_entry_bytes(index, entry)
        validated = self.predictions.validate_image_bytes(raw_bytes)
        pred_response = self.predictions.predict_images(validated)

        uncertainty = pred_response.uncertainty
        if uncertainty is not None and uncertainty.abstained:
            evaluation = LocalImageEvaluation(
                status="withheld_abstained",
                correct=None,
                note=(
                    "Experimental uncertainty abstention triggered: no definitive diagnosis "
                    "was emitted, so ground-truth match is withheld."
                ),
            )
        else:
            predicted_class = pred_response.prediction.class_name
            if predicted_class:
                is_match = predicted_class == entry.class_name
                evaluation = LocalImageEvaluation(
                    status="evaluated_match" if is_match else "evaluated_mismatch",
                    correct=is_match,
                    note=(
                        "Single-sample comparison against dataset folder label. "
                        "Not an independent model evaluation metric."
                    ),
                )
            else:
                evaluation = LocalImageEvaluation(
                    status="unavailable",
                    correct=None,
                    note="Predicted class identifier was unavailable for comparison.",
                )

        return LocalImagePredictResponse(
            source=LocalImageSourceInfo(
                record_id=entry.record_id,
                display_label=f"{entry.class_name}/{entry.filename}",
                split=entry.split,
                split_note=_SPLIT_NOTE_MANIFEST if entry.split != "unknown" else _SPLIT_NOTE_UNMAPPED,
            ),
            ground_truth=LocalImageGroundTruth(
                class_name=entry.class_name,
                plant=entry.plant,
                disease=entry.disease,
                label=entry.label,
                is_healthy=entry.is_healthy,
            ),
            evaluation=evaluation,
            prediction_response=pred_response,
        )


# ---------------------------------------------------------------------------
# Air Quality Local Historical Sequence Browser (lazy per-station cache)
# ---------------------------------------------------------------------------
@dataclass
class _StationCache:
    signature: tuple[int, int]
    station: str
    total_rows: int
    rows_by_ts: dict[str, dict[str, Any]]
    ordered_ts: list[str]
    valid_issuance_ts: list[str]
    split_by_ts: dict[str, SplitLabel]
    target_by_ts: dict[str, float | None]
    split_counts: dict[str, int]
    observed_target_count: int


class LocalAirQualityDatasetService:
    """Lazy, per-station cached historical browser for Beijing PRSA CSVs."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = threading.Lock()
        self._station_caches: dict[str, _StationCache] = {}
        self._split_bounds: tuple[datetime, datetime] | None = None
        self._split_bounds_loaded = False

    def _load_split_boundaries(self) -> tuple[datetime | None, datetime | None, bool]:
        if self._split_bounds_loaded:
            if self._split_bounds is None:
                return None, None, False
            return self._split_bounds[0], self._split_bounds[1], True
        summary_path = self.settings.repo_root / "results" / "regression" / "split_summary.json"
        self._split_bounds_loaded = True
        try:
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
            boundaries = payload["boundaries"]
            train_end = datetime.strptime(boundaries["train_end"], "%Y-%m-%d %H:%M:%S")
            val_end = datetime.strptime(boundaries["validation_end"], "%Y-%m-%d %H:%M:%S")
            self._split_bounds = (train_end, val_end)
            return train_end, val_end, True
        except Exception:
            self._split_bounds = None
            return None, None, False

    def _availability(self) -> tuple[Path | None, AvailabilityReason, str]:
        if not self.settings.local_dataset_browser_enabled:
            return (
                None,
                "disabled",
                "Local dataset browsing is disabled by ECOVISION_ENABLE_LOCAL_DATASET_BROWSER=false.",
            )
        configured = self.settings.local_air_quality_dir
        if configured is None:
            return (
                None,
                "not_configured",
                (
                    "No local Beijing Air Quality directory is configured. Set "
                    "ECOVISION_LOCAL_AIR_QUALITY_DIR before starting the backend, "
                    "or use Historical Demo Mode / Custom Observation."
                ),
            )
        return _validate_root_dir(configured)

    def _discover_station_files(self, root_resolved: Path) -> dict[str, Path]:
        found: dict[str, Path] = {}
        try:
            children = sorted(root_resolved.iterdir(), key=lambda p: p.name)
        except OSError:
            return found
        for child in children:
            name = child.name
            if _is_unsafe_segment(name) or child.is_symlink():
                continue
            match = _PRSA_FILENAME_RE.match(name)
            if not match:
                continue
            station = match.group(1)
            if station not in _VALID_STATIONS:
                continue
            try:
                if child.is_file() and child.stat().st_size <= MAX_LOCAL_STATION_CSV_BYTES:
                    found[station] = child
            except OSError:
                continue
        return found

    def _load_station(self, root_resolved: Path, station: str, csv_path: Path) -> _StationCache:
        resolved = _resolve_contained_file(
            root_resolved,
            (csv_path.name,),
            allowed_extensions=frozenset({".csv"}),
        )
        stat = resolved.stat()
        sig = (stat.st_size, stat.st_mtime_ns)
        with self._lock:
            existing = self._station_caches.get(station)
            if existing is not None and existing.signature == sig:
                return existing

        train_end, val_end, bounds_ok = self._load_split_boundaries()
        rows_by_ts: dict[str, dict[str, Any]] = {}
        with resolved.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            headers = set(reader.fieldnames or [])
            missing = [col for col in _REQUIRED_PRSA_COLUMNS if col not in headers]
            if missing:
                raise ApiError(
                    status_code=503,
                    code="LOCAL_DATASET_INVALID_LAYOUT",
                    message=f"Station CSV is missing required columns: {missing}.",
                )
            for raw_row in reader:
                row_station = (raw_row.get("station") or "").strip()
                if row_station != station:
                    continue
                try:
                    dt = datetime(
                        int(raw_row["year"]),
                        int(raw_row["month"]),
                        int(raw_row["day"]),
                        int(raw_row["hour"]),
                        0,
                        0,
                    )
                except (KeyError, TypeError, ValueError):
                    continue
                ts_str = dt.strftime("%Y-%m-%d %H:00:00")
                rows_by_ts[ts_str] = {
                    "dt": dt,
                    "timestamp": ts_str,
                    "pm25": _parse_float_or_none(raw_row.get("PM2.5")),
                    "pm10": _parse_float_or_none(raw_row.get("PM10")),
                    "so2": _parse_float_or_none(raw_row.get("SO2")),
                    "no2": _parse_float_or_none(raw_row.get("NO2")),
                    "co": _parse_float_or_none(raw_row.get("CO")),
                    "o3": _parse_float_or_none(raw_row.get("O3")),
                    "temp": _parse_float_or_none(raw_row.get("TEMP")),
                    "pres": _parse_float_or_none(raw_row.get("PRES")),
                    "dewp": _parse_float_or_none(raw_row.get("DEWP")),
                    "rain": _parse_float_or_none(raw_row.get("RAIN")),
                    "wspm": _parse_float_or_none(raw_row.get("WSPM")),
                    "wd": _parse_wd_or_none(raw_row.get("wd")),
                }

        ordered_ts = sorted(rows_by_ts.keys())
        ts_set = set(ordered_ts)
        valid_issuance_ts: list[str] = []
        split_by_ts: dict[str, SplitLabel] = {}
        target_by_ts: dict[str, float | None] = {}
        split_counts: Counter[str] = Counter()
        observed_count = 0

        # Compute exact consecutive 168-hour eligibility using timestamp arithmetic (no row-gap assumption).
        streak = 0
        prev_dt: datetime | None = None
        for ts_str in ordered_ts:
            row = rows_by_ts[ts_str]
            dt = row["dt"]
            if prev_dt is not None and (dt - prev_dt) == timedelta(hours=1):
                streak += 1
            else:
                streak = 1
            prev_dt = dt
            # Need t itself plus 168 strictly prior consecutive hours => streak >= 169.
            if streak < (_HISTORY_HOURS + 1):
                continue
            valid_issuance_ts.append(ts_str)
            next_dt = dt + timedelta(hours=1)
            next_ts = next_dt.strftime("%Y-%m-%d %H:00:00")
            actual_pm25 = rows_by_ts[next_ts]["pm25"] if next_ts in ts_set else None
            target_by_ts[ts_str] = actual_pm25
            if actual_pm25 is not None:
                observed_count += 1
            split_label: SplitLabel = "unknown"
            if actual_pm25 is not None and bounds_ok and train_end is not None and val_end is not None:
                if dt < train_end and next_dt < train_end:
                    split_label = "train"
                elif train_end <= dt < val_end and next_dt < val_end:
                    split_label = "validation"
                elif dt >= val_end:
                    split_label = "test"
                else:
                    split_label = "unknown"  # boundary-purged row
            split_by_ts[ts_str] = split_label
            split_counts[split_label] += 1

        cache = _StationCache(
            signature=sig,
            station=station,
            total_rows=len(rows_by_ts),
            rows_by_ts=rows_by_ts,
            ordered_ts=ordered_ts,
            valid_issuance_ts=valid_issuance_ts,
            split_by_ts=split_by_ts,
            target_by_ts=target_by_ts,
            split_counts={k: int(split_counts.get(k, 0)) for k in ("train", "validation", "test", "unknown")},
            observed_target_count=observed_count,
        )
        with self._lock:
            self._station_caches[station] = cache
        return cache

    def _require_station_cache(self, station: str) -> _StationCache:
        if station not in _VALID_STATIONS:
            raise ValidationApiError(
                f"Unknown monitoring station {station!r}.",
                code="INVALID_STATION",
            )
        root_resolved, reason, message = self._availability()
        if root_resolved is None:
            status_code = 403 if reason == "symlink_rejected" else 503
            raise ApiError(status_code=status_code, code=f"LOCAL_DATASET_{reason.upper()}", message=message)
        files = self._discover_station_files(root_resolved)
        csv_path = files.get(station)
        if csv_path is None:
            raise ApiError(
                status_code=404,
                code="STATION_FILE_NOT_FOUND",
                message=f"Local CSV file for station {station!r} was not found.",
            )
        return self._load_station(root_resolved, station, csv_path)

    def _build_sequence_response(self, cache: _StationCache, ts_str: str) -> LocalAirQualitySequenceResponse:
        if ts_str not in cache.split_by_ts:
            raise ValidationApiError(
                f"Timestamp {ts_str} does not have 168 consecutive preceding hourly observations.",
                code="INCOMPLETE_HISTORY",
            )
        cur = cache.rows_by_ts[ts_str]
        cur_dt: datetime = cur["dt"]
        history: list[RegressionHistoryItem] = []
        for offset in range(_HISTORY_HOURS, 0, -1):
            h_dt = cur_dt - timedelta(hours=offset)
            h_ts = h_dt.strftime("%Y-%m-%d %H:00:00")
            h_row = cache.rows_by_ts.get(h_ts)
            if h_row is None:
                raise ValidationApiError(
                    f"Missing trailing hourly observation at {h_ts}; cannot build valid 168-hour history.",
                    code="DISCONTINUOUS_HISTORY",
                )
            history.append(
                RegressionHistoryItem(
                    timestamp=h_ts,
                    pm25=h_row["pm25"],
                    pm10=h_row["pm10"],
                )
            )

        # Model input strictly contains t and [t-168h .. t-1h]; NEVER target t+1h.
        req_input = RegressionPredictRequest(
            station=cache.station,  # type: ignore[arg-type]
            timestamp=ts_str,
            pm25=cur["pm25"],
            pm10=cur["pm10"],
            so2=cur["so2"],
            no2=cur["no2"],
            co=cur["co"],
            o3=cur["o3"],
            temp=cur["temp"],
            pres=cur["pres"],
            dewp=cur["dewp"],
            rain=cur["rain"],
            wspm=cur["wspm"],
            wd=cur["wd"],
            history=history,
        )

        target_dt = cur_dt + timedelta(hours=1)
        target_ts = target_dt.strftime("%Y-%m-%d %H:00:00")
        actual = cache.target_by_ts.get(ts_str)
        split = cache.split_by_ts.get(ts_str, "unknown")
        idx = cache.valid_issuance_ts.index(ts_str)
        prev_ts = cache.valid_issuance_ts[idx - 1] if idx > 0 else None
        next_ts = cache.valid_issuance_ts[idx + 1] if idx + 1 < len(cache.valid_issuance_ts) else None

        return LocalAirQualitySequenceResponse(
            record_id=f"{cache.station}:{ts_str}",
            station=cache.station,
            issuance_timestamp=ts_str,
            target_timestamp=target_ts,
            split=split,
            split_note=_SPLIT_NOTE_AIR_EXACT if split != "unknown" else _SPLIT_NOTE_AIR_PURGED,
            actual_next_hour_pm25=actual,
            has_observed_target=actual is not None,
            prev_timestamp=prev_ts,
            next_timestamp=next_ts,
            input=req_input,
        )

    def get_status(self) -> LocalAirQualityStatus:
        configured = self.settings.local_air_quality_dir is not None
        enabled = self.settings.local_dataset_browser_enabled
        root_resolved, reason, message = self._availability()
        _, _, bounds_loaded = self._load_split_boundaries()
        if root_resolved is None:
            return LocalAirQualityStatus(
                enabled=enabled,
                configured=configured,
                available=False,
                reason=reason,
                message=message,
                split_boundaries_loaded=bounds_loaded,
            )
        files = self._discover_station_files(root_resolved)
        if not files:
            return LocalAirQualityStatus(
                enabled=enabled,
                configured=configured,
                available=False,
                reason="invalid_layout",
                message=(
                    "No valid PRSA_Data_<Station>_20130301-20170228.csv files found in "
                    "the configured directory."
                ),
                split_boundaries_loaded=bounds_loaded,
            )
        stations_info: list[LocalAirQualityStationInfo] = []
        for station in sorted(files.keys()):
            try:
                cache = self._load_station(root_resolved, station, files[station])
            except ApiError:
                continue
            stations_info.append(
                LocalAirQualityStationInfo(
                    station=station,
                    total_rows=cache.total_rows,
                    valid_sequence_count=len(cache.valid_issuance_ts),
                    observed_target_count=cache.observed_target_count,
                    first_valid_timestamp=cache.valid_issuance_ts[0] if cache.valid_issuance_ts else None,
                    last_valid_timestamp=cache.valid_issuance_ts[-1] if cache.valid_issuance_ts else None,
                    split_counts=cache.split_counts,
                )
            )
        if not stations_info:
            return LocalAirQualityStatus(
                enabled=enabled,
                configured=configured,
                available=False,
                reason="no_valid_records",
                message="No station CSV files could be parsed with the expected PRSA schema.",
                split_boundaries_loaded=bounds_loaded,
            )
        return LocalAirQualityStatus(
            enabled=enabled,
            configured=configured,
            available=True,
            reason="ready",
            message=f"Found {len(stations_info)} valid local Beijing PRSA station file(s).",
            station_count=len(stations_info),
            stations=stations_info,
            split_boundaries_loaded=bounds_loaded,
        )

    def get_sequence(self, station: str, timestamp: str) -> LocalAirQualitySequenceResponse:
        dt = _parse_timestamp_hour(timestamp)
        ts_str = dt.strftime("%Y-%m-%d %H:00:00")
        cache = self._require_station_cache(station)
        return self._build_sequence_response(cache, ts_str)

    def get_random_sequence(
        self,
        *,
        station: str | None = None,
        split: str | None = None,
        require_observed_target: bool = True,
    ) -> LocalAirQualitySequenceResponse:
        if split is not None and split not in _VALID_SPLITS:
            raise ValidationApiError(
                f"Invalid split filter {split!r}. Expected train, validation, test, or unknown.",
                code="INVALID_FILTER",
            )
        rng = random.SystemRandom()
        if station is None:
            root_resolved, reason, message = self._availability()
            if root_resolved is None:
                status_code = 403 if reason == "symlink_rejected" else 503
                raise ApiError(status_code=status_code, code=f"LOCAL_DATASET_{reason.upper()}", message=message)
            files = self._discover_station_files(root_resolved)
            if not files:
                raise ApiError(status_code=503, code="LOCAL_DATASET_NO_VALID_RECORDS", message="No station CSV files found.")
            picked_station = rng.choice(sorted(files.keys()))
            cache = self._load_station(root_resolved, picked_station, files[picked_station])
        else:
            cache = self._require_station_cache(station)

        candidates = cache.valid_issuance_ts
        if split is not None:
            candidates = [ts for ts in candidates if cache.split_by_ts.get(ts) == split]
        if require_observed_target:
            with_target = [ts for ts in candidates if cache.target_by_ts.get(ts) is not None]
            if with_target:
                candidates = with_target
        if not candidates:
            raise ApiError(
                status_code=404,
                code="NO_MATCHING_RECORDS",
                message="No valid 168-hour sequences match the requested station/split filter.",
            )
        chosen_ts = rng.choice(candidates)
        return self._build_sequence_response(cache, chosen_ts)

    def build_template(self, fmt: str) -> tuple[str, str, str]:
        """Return (filename, media_type, content) from real demo reference record (always available)."""
        demo_path = self.settings.repo_root / "results" / "regression" / "demo_inputs.json"
        if not demo_path.is_file():
            raise ApiError(status_code=503, code="TEMPLATE_UNAVAILABLE", message="Reference regression template source missing.")
        raw = json.loads(demo_path.read_text(encoding="utf-8"))
        records = raw.get("records") if isinstance(raw, dict) else raw
        if not isinstance(records, list) or not records:
            raise ApiError(status_code=503, code="TEMPLATE_UNAVAILABLE", message="Reference regression template source empty.")
        sample = records[0]
        rec_input = sample.get("input", sample) if isinstance(sample, dict) else {}
        validated = RegressionPredictRequest.model_validate(rec_input)
        if fmt == "json":
            return (
                "ecovision_air_quality_template_168h.json",
                "application/json; charset=utf-8",
                json.dumps(validated.model_dump(mode="json"), indent=2) + "\n",
            )
        if fmt == "csv":
            buf = io.StringIO()
            writer = csv.writer(buf)
            writer.writerow(["timestamp", "pm25", "pm10"])
            for item in validated.history:
                writer.writerow([item.timestamp, "" if item.pm25 is None else item.pm25, "" if item.pm10 is None else item.pm10])
            return (
                "ecovision_air_quality_history_168h_template.csv",
                "text/csv; charset=utf-8",
                buf.getvalue(),
            )
        raise ValidationApiError(f"Unsupported template format {fmt!r}. Use 'json' or 'csv'.", code="INVALID_FORMAT")


# ---------------------------------------------------------------------------
# Forest Cover Local Record Browser (compact streaming byte-offset index)
# ---------------------------------------------------------------------------
@dataclass
class _ForestIndex:
    signature: tuple[int, int]
    file_path: Path
    offsets: array  # uint64 byte offset of each row
    labels: array   # uint8 Cover_Type (1..7)
    class_counts: dict[int, int]
    label_map: dict[int, str]


class LocalForestDatasetService:
    """O(1) seek-based browser for local UCI Covertype ``covtype.data``."""

    def __init__(self, settings: Settings, registry: ArtifactRegistry) -> None:
        self.settings = settings
        self.registry = registry
        self._lock = threading.Lock()
        self._index: _ForestIndex | None = None

    def _label_map(self) -> dict[int, str]:
        try:
            meta = self.registry.get_metadata("classification")
            raw_map = meta.get("class_label_map", {})
            return {int(k): str(v) for k, v in raw_map.items()}
        except Exception:
            return {
                1: "Spruce/Fir",
                2: "Lodgepole Pine",
                3: "Ponderosa Pine",
                4: "Cottonwood/Willow",
                5: "Aspen",
                6: "Douglas-fir",
                7: "Krummholz",
            }

    def _availability(self) -> tuple[Path | None, AvailabilityReason, str]:
        if not self.settings.local_dataset_browser_enabled:
            return (
                None,
                "disabled",
                "Local dataset browsing is disabled by ECOVISION_ENABLE_LOCAL_DATASET_BROWSER=false.",
            )
        configured = self.settings.local_forest_data_path
        if configured is None:
            return (
                None,
                "not_configured",
                (
                    "No local UCI Covertype file is configured. Set "
                    "ECOVISION_LOCAL_FOREST_DATA_PATH to covtype.data (or its directory) "
                    "before starting the backend, or use manual inputs and reference examples."
                ),
            )
        try:
            if configured.is_symlink():
                return None, "symlink_rejected", "Configured Forest Cover path must not be a symbolic link."
            if not configured.exists():
                return None, "file_not_found", "Configured local Covertype file or directory was not found."
            target = configured
            if configured.is_dir():
                root_resolved = configured.resolve(strict=True)
                target = _resolve_contained_file(
                    root_resolved,
                    ("covtype.data",),
                    allowed_extensions=_FOREST_EXTENSIONS,
                )
            else:
                if configured.suffix.lower() not in _FOREST_EXTENSIONS:
                    return None, "invalid_layout", "Configured Covertype file must have .data, .csv, or .txt extension."
                target = configured.resolve(strict=True)
            if not target.is_file():
                return None, "file_not_found", "Configured Covertype path is not a regular file."
            size = target.stat().st_size
            if size <= 0 or size > MAX_LOCAL_FOREST_FILE_BYTES:
                return None, "invalid_layout", "Configured Covertype file size is outside allowed bounds."
            return target, "ready", "Local Covertype dataset is accessible."
        except ApiError as exc:
            reason: AvailabilityReason = "symlink_rejected" if exc.code == "SYMLINK_REJECTED" else "file_not_found"
            return None, reason, exc.message
        except OSError:
            return None, "file_not_found", "Configured Covertype file is not accessible on this host."

    def _get_or_build_index(self) -> tuple[_ForestIndex | None, AvailabilityReason, str]:
        file_path, reason, message = self._availability()
        if file_path is None:
            return None, reason, message
        try:
            stat = file_path.stat()
            sig = (stat.st_size, stat.st_mtime_ns)
        except OSError:
            return None, "file_not_found", "Configured Covertype file could not be inspected."

        with self._lock:
            if self._index is not None and self._index.signature == sig:
                return self._index, "ready", f"Indexed {len(self._index.offsets)} Covertype record(s)."

            offsets = array("Q")
            labels = array("B")
            counts: Counter[int] = Counter()
            try:
                with file_path.open("rb") as fh:
                    while True:
                        pos = fh.tell()
                        line = fh.readline()
                        if not line:
                            break
                        stripped = line.strip()
                        if not stripped:
                            continue
                        # Quick structural check: 54 commas => 55 columns, final token is Cover_Type 1..7.
                        if stripped.count(b",") != 54:
                            continue
                        last_comma = stripped.rfind(b",")
                        try:
                            cls_id = int(stripped[last_comma + 1 :])
                        except ValueError:
                            continue
                        if not (1 <= cls_id <= 7):
                            continue
                        offsets.append(pos)
                        labels.append(cls_id)
                        counts[cls_id] += 1
            except OSError:
                return None, "file_not_found", "Unable to read configured Covertype file."

            if not offsets:
                return (
                    None,
                    "invalid_layout",
                    "No valid 55-column Covertype rows (54 features + Cover_Type 1..7) found.",
                )

            label_map = self._label_map()
            index = _ForestIndex(
                signature=sig,
                file_path=file_path,
                offsets=offsets,
                labels=labels,
                class_counts={c: int(counts.get(c, 0)) for c in range(1, 8)},
                label_map=label_map,
            )
            self._index = index
            return index, "ready", f"Indexed {len(offsets)} Covertype record(s)."

    def _require_index(self) -> _ForestIndex:
        index, reason, message = self._get_or_build_index()
        if index is None:
            status_code = 403 if reason == "symlink_rejected" else 503
            raise ApiError(status_code=status_code, code=f"LOCAL_DATASET_{reason.upper()}", message=message)
        return index

    def _read_row(self, index: _ForestIndex, record_id: int) -> tuple[ClassificationPredictRequest, int]:
        if record_id < 0 or record_id >= len(index.offsets):
            raise ApiError(status_code=404, code="RECORD_NOT_FOUND", message="Forest record ID out of range.")
        offset = index.offsets[record_id]
        try:
            with index.file_path.open("rb") as fh:
                fh.seek(offset)
                raw_line = fh.readline().decode("utf-8").strip()
        except OSError as exc:
            raise ApiError(status_code=503, code="LOCAL_DATASET_READ_ERROR", message="Unable to read Covertype record.") from exc
        parts = raw_line.split(",")
        if len(parts) != 55:
            raise ApiError(status_code=500, code="INVALID_RECORD_SCHEMA", message="Covertype row does not have 55 columns.")
        try:
            vals = [int(p.strip()) for p in parts]
        except ValueError as exc:
            raise ApiError(status_code=500, code="INVALID_RECORD_SCHEMA", message="Covertype row contains non-integer value.") from exc

        wilderness = vals[10:14]
        soil = vals[14:54]
        if sum(wilderness) != 1 or any(v not in (0, 1) for v in wilderness):
            raise ApiError(status_code=500, code="INVALID_RECORD_SCHEMA", message="Wilderness area one-hot group is invalid.")
        if sum(soil) != 1 or any(v not in (0, 1) for v in soil):
            raise ApiError(status_code=500, code="INVALID_RECORD_SCHEMA", message="Soil type one-hot group is invalid.")
        wa_id = wilderness.index(1) + 1
        soil_id = soil.index(1) + 1
        cover_type = vals[54]
        if not (1 <= cover_type <= 7):
            raise ApiError(status_code=500, code="INVALID_RECORD_SCHEMA", message="Cover type target is out of range 1..7.")

        # Target column (vals[54]) is strictly excluded from model input payload.
        req_input = ClassificationPredictRequest(
            Elevation=vals[0],
            Aspect=vals[1],
            Slope=vals[2],
            Horizontal_Distance_To_Hydrology=vals[3],
            Vertical_Distance_To_Hydrology=vals[4],
            Horizontal_Distance_To_Roadways=vals[5],
            Hillshade_9am=vals[6],
            Hillshade_Noon=vals[7],
            Hillshade_3pm=vals[8],
            Horizontal_Distance_To_Fire_Points=vals[9],
            Wilderness_Area=wa_id,
            Soil_Type=soil_id,
        )
        return req_input, cover_type

    def _neighbors(self, index: _ForestIndex, record_id: int, cover_type: int | None) -> tuple[int | None, int | None, int, int]:
        n = len(index.offsets)
        if cover_type is None:
            prev_id = record_id - 1 if record_id > 0 else None
            next_id = record_id + 1 if record_id + 1 < n else None
            return prev_id, next_id, record_id, n

        labels = index.labels
        prev_id = None
        for i in range(record_id - 1, -1, -1):
            if labels[i] == cover_type:
                prev_id = i
                break
        next_id = None
        for i in range(record_id + 1, n):
            if labels[i] == cover_type:
                next_id = i
                break
        # Compute position within filtered class using linear count up to record_id (~<2ms on 581k byte array).
        total_in_class = index.class_counts.get(cover_type, 0)
        pos = 0
        for i in range(record_id):
            if labels[i] == cover_type:
                pos += 1
        return prev_id, next_id, pos, total_in_class

    def get_status(self) -> LocalForestDatasetStatus:
        configured = self.settings.local_forest_data_path is not None
        enabled = self.settings.local_dataset_browser_enabled
        index, reason, message = self._get_or_build_index()
        if index is None:
            return LocalForestDatasetStatus(
                enabled=enabled,
                configured=configured,
                available=False,
                reason=reason,
                message=message,
            )
        return LocalForestDatasetStatus(
            enabled=enabled,
            configured=configured,
            available=True,
            reason="ready",
            message=message,
            total_records=len(index.offsets),
            class_counts=[
                LocalForestClassCount(class_id=cid, label=index.label_map.get(cid, f"Class {cid}"), count=cnt)
                for cid, cnt in sorted(index.class_counts.items())
            ],
        )

    def get_record(self, record_id: int, *, cover_type: int | None = None) -> LocalForestRecordResponse:
        if cover_type is not None and not (1 <= cover_type <= 7):
            raise ValidationApiError("cover_type filter must be an integer between 1 and 7.", code="INVALID_FILTER")
        index = self._require_index()
        req_input, actual_class = self._read_row(index, record_id)
        if cover_type is not None and actual_class != cover_type:
            raise ApiError(
                status_code=404,
                code="RECORD_NOT_IN_FILTER",
                message=f"Record {record_id} does not belong to Cover Type {cover_type}.",
            )
        prev_id, next_id, pos, total_scope = self._neighbors(index, record_id, cover_type)
        return LocalForestRecordResponse(
            record_id=record_id,
            split="unknown",
            split_note=_SPLIT_NOTE_FOREST_UNKNOWN,
            position_in_scope=pos,
            total_in_scope=total_scope,
            prev_record_id=prev_id,
            next_record_id=next_id,
            cover_type_filter=cover_type,
            ground_truth=LocalForestGroundTruth(
                class_id=actual_class,
                label=index.label_map.get(actual_class, f"Class {actual_class}"),
            ),
            input=req_input,
        )

    def get_random_record(self, *, cover_type: int | None = None) -> LocalForestRecordResponse:
        if cover_type is not None and not (1 <= cover_type <= 7):
            raise ValidationApiError("cover_type filter must be an integer between 1 and 7.", code="INVALID_FILTER")
        index = self._require_index()
        rng = random.SystemRandom()
        if cover_type is None:
            chosen_id = rng.randrange(len(index.offsets))
        else:
            count = index.class_counts.get(cover_type, 0)
            if count <= 0:
                raise ApiError(
                    status_code=404,
                    code="NO_MATCHING_RECORDS",
                    message=f"No local Covertype records found for Cover Type {cover_type}.",
                )
            # Reservoir/ordinal selection with zero extra list allocation for 581k rows.
            target_ordinal = rng.randrange(count)
            seen = 0
            chosen_id = 0
            labels = index.labels
            for i in range(len(labels)):
                if labels[i] == cover_type:
                    if seen == target_ordinal:
                        chosen_id = i
                        break
                    seen += 1
        return self.get_record(chosen_id, cover_type=cover_type)

    def build_template(self, fmt: str) -> tuple[str, str, str]:
        """Return (filename, media_type, content) with the 12 user-facing input features ONLY."""
        sample_input = {
            "Elevation": 2596,
            "Aspect": 51,
            "Slope": 3,
            "Horizontal_Distance_To_Hydrology": 258,
            "Vertical_Distance_To_Hydrology": 0,
            "Horizontal_Distance_To_Roadways": 510,
            "Hillshade_9am": 221,
            "Hillshade_Noon": 232,
            "Hillshade_3pm": 148,
            "Horizontal_Distance_To_Fire_Points": 6279,
            "Wilderness_Area": 1,
            "Soil_Type": 29,
        }
        validated = ClassificationPredictRequest.model_validate(sample_input)
        if fmt == "json":
            return (
                "ecovision_forest_cover_template.json",
                "application/json; charset=utf-8",
                json.dumps(validated.model_dump(mode="json"), indent=2) + "\n",
            )
        if fmt == "csv":
            columns = [*clf_features.CONTINUOUS_FEATURES, "Wilderness_Area", "Soil_Type"]
            buf = io.StringIO()
            writer = csv.writer(buf)
            writer.writerow(columns)
            dumped = validated.model_dump(mode="json")
            writer.writerow([dumped[col] for col in columns])
            return (
                "ecovision_forest_cover_template.csv",
                "text/csv; charset=utf-8",
                buf.getvalue(),
            )
        raise ValidationApiError(f"Unsupported template format {fmt!r}. Use 'json' or 'csv'.", code="INVALID_FORMAT")


class LocalDatasetService:
    """Facade combining the three allowlisted local dataset browsers."""

    def __init__(self, settings: Settings, registry: ArtifactRegistry, predictions: PredictionService) -> None:
        self.images = LocalPlantDatasetService(settings, registry, predictions)
        self.regression = LocalAirQualityDatasetService(settings)
        self.classification = LocalForestDatasetService(settings, registry)
