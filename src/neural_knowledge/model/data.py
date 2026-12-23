"""Verified, read-only access to the approved PlantVillage split (no PyTorch).

The committed ``results/images/split_manifest.csv`` is reused verbatim. The
held-out **test partition is sealed** for this extension: this module parses it
for integrity checks, but :func:`rows_for_split` refuses to hand test rows to
any training, evaluation or indexing code.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Sequence

from .spec import (
    CANONICAL_METADATA_PATH,
    DATASET_INVENTORY_DIGEST_SHA256,
    DATASET_MANIFEST_PATH,
    DATASET_SOURCE_REVISION,
    EXPECTED_ELIGIBLE_IMAGES,
    EXPECTED_IMAGES_ON_DISK,
    EXPECTED_SPLIT_COUNTS,
    NUM_CLASSES,
    REPO_ROOT,
    SPLIT_MANIFEST_GIT_BLOB_SHA1,
    SPLIT_MANIFEST_PATH,
    git_blob_sha1,
    sha256_bytes,
)

SPLIT_COLUMNS = (
    "relative_path",
    "class_name",
    "leaf_group",
    "group_source",
    "sequence_key",
    "split",
    "cv_fold",
    "in_tuning_subset",
    "official_test_member",
)
ALL_SPLITS = ("train", "validation", "test")
ACCESSIBLE_SPLITS = ("train", "validation")
DATA_ROOT_ENV = "ECOVISION_LOCAL_PLANT_DATASET_DIR"  # same variable as the backend
DEFAULT_DATA_ROOTS = (".cache/plantvillage/upstream", "data/plant_disease/plantvillage")


class DataVerificationError(ValueError):
    """The dataset, manifest or split does not match the approved contract."""


class SealedTestPartitionError(PermissionError):
    """Raised on any attempt to use the held-out test partition."""


class DatasetUnavailableError(FileNotFoundError):
    """The local PlantVillage raw/color payload could not be located."""


@dataclass(frozen=True)
class SplitRow:
    relative_path: str
    class_name: str
    class_id: int
    leaf_group: str
    group_source: str
    sequence_key: str
    split: str
    cv_fold: int
    in_tuning_subset: bool
    official_test_member: bool


def validate_relative_path(relative_path: str) -> PurePosixPath:
    """Accept only ``<class>/<file>`` POSIX paths without traversal."""
    if not isinstance(relative_path, str) or "\\" in relative_path or "\x00" in relative_path:
        raise DataVerificationError(f"Unsafe relative path: {relative_path!r}")
    path = PurePosixPath(relative_path)
    parts = path.parts
    if path.is_absolute() or len(parts) != 2 or any(part in ("", ".", "..") for part in parts):
        raise DataVerificationError(f"Unsafe relative path: {relative_path!r}")
    if ":" in parts[0] or path.as_posix() != relative_path:
        raise DataVerificationError(f"Unsafe relative path: {relative_path!r}")
    return path


def _parse_bool(value: str) -> bool:
    if value not in ("True", "False"):
        raise DataVerificationError(f"Invalid boolean in split manifest: {value!r}")
    return value == "True"


def load_split_manifest(
    class_names: Sequence[str],
    path: Path = SPLIT_MANIFEST_PATH,
) -> list[SplitRow]:
    class_ids = {name: index for index, name in enumerate(class_names)}
    text = Path(path).read_bytes().decode("utf-8")
    reader = csv.DictReader(io.StringIO(text, newline=""))
    if tuple(reader.fieldnames or ()) != SPLIT_COLUMNS:
        raise DataVerificationError(f"Unexpected split manifest columns: {reader.fieldnames}")
    rows: list[SplitRow] = []
    for line, record in enumerate(reader, start=2):
        relative_path = record["relative_path"]
        posix = validate_relative_path(relative_path)
        class_name = record["class_name"]
        if class_name not in class_ids or posix.parts[0] != class_name:
            raise DataVerificationError(f"Line {line}: unknown or mismatched class {class_name!r}.")
        if record["split"] not in ALL_SPLITS or not record["leaf_group"]:
            raise DataVerificationError(f"Line {line}: invalid split or empty leaf group.")
        rows.append(
            SplitRow(
                relative_path=relative_path,
                class_name=class_name,
                class_id=class_ids[class_name],
                leaf_group=record["leaf_group"],
                group_source=record["group_source"],
                sequence_key=record["sequence_key"],
                split=record["split"],
                cv_fold=int(record["cv_fold"]),
                in_tuning_subset=_parse_bool(record["in_tuning_subset"]),
                official_test_member=_parse_bool(record["official_test_member"]),
            )
        )
    return rows


def split_manifest_hashes(path: Path = SPLIT_MANIFEST_PATH) -> dict[str, str]:
    data = Path(path).read_bytes()
    return {"sha256": sha256_bytes(data), "git_blob_sha1": git_blob_sha1(data)}


def require_pinned_split_manifest(path: Path = SPLIT_MANIFEST_PATH) -> str:
    """Return the file SHA-256 after checking the contract's git blob pin."""
    hashes = split_manifest_hashes(path)
    if hashes["git_blob_sha1"] != SPLIT_MANIFEST_GIT_BLOB_SHA1:
        raise DataVerificationError(
            f"Split manifest blob {hashes['git_blob_sha1']} != pinned {SPLIT_MANIFEST_GIT_BLOB_SHA1}."
        )
    return hashes["sha256"]


def load_inventory(path: Path = DATASET_MANIFEST_PATH) -> tuple[dict[str, tuple[int, str]], dict[str, Any]]:
    """``{relative_path: (size_bytes, sha256)}`` with the manifest digest re-checked."""
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    inventory = manifest.get("inventory", {})
    if inventory.get("columns") != ["relative_path", "size_bytes", "sha256"]:
        raise DataVerificationError("Dataset manifest has an unexpected inventory layout.")
    digest = hashlib.sha256()
    entries: dict[str, tuple[int, str]] = {}
    for relative_path, size, sha in sorted(inventory["rows"], key=lambda row: row[0]):
        validate_relative_path(relative_path)
        digest.update(f"{relative_path}\0{size}\0{sha}\n".encode("utf-8"))
        entries[relative_path] = (int(size), str(sha))
    recorded = manifest.get("integrity", {}).get("inventory_digest_sha256")
    if digest.hexdigest() != recorded or recorded != DATASET_INVENTORY_DIGEST_SHA256:
        raise DataVerificationError("Dataset inventory digest does not match the approved acquisition.")
    if len(entries) != inventory.get("row_count"):
        raise DataVerificationError("Dataset inventory row count mismatch or duplicate paths.")
    revision = manifest.get("acquisition", {}).get("source_revision")
    if revision != DATASET_SOURCE_REVISION:
        raise DataVerificationError(f"Unexpected dataset source revision {revision!r}.")
    return entries, manifest


def verify_split(
    rows: Sequence[SplitRow],
    class_names: Sequence[str],
    inventory: dict[str, tuple[int, str]],
    *,
    expected_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Check counts, group/sequence/duplicate isolation. Raises on violation."""
    expected_counts = EXPECTED_SPLIT_COUNTS if expected_counts is None else expected_counts
    failures: list[str] = []
    paths = [row.relative_path for row in rows]
    if len(set(paths)) != len(paths):
        failures.append("duplicate relative_path rows")
    counts = Counter(row.split for row in rows)
    if dict(counts) != expected_counts:
        failures.append(f"split counts {dict(counts)} != expected {expected_counts}")

    def crossing(key_of) -> int:
        seen: dict[str, set[str]] = defaultdict(set)
        for row in rows:
            key = key_of(row)
            if key:
                seen[key].add(row.split)
        return sum(1 for splits in seen.values() if len(splits) > 1)

    groups_crossing = crossing(lambda row: row.leaf_group)
    sequences_crossing = crossing(lambda row: row.sequence_key)
    missing = [p for p in paths if p not in inventory]
    hash_splits: dict[str, set[str]] = defaultdict(set)
    hash_counts: Counter[str] = Counter()
    for row in rows:
        if row.relative_path in inventory:
            sha = inventory[row.relative_path][1]
            hash_splits[sha].add(row.split)
            hash_counts[sha] += 1
    duplicates_crossing = sum(1 for splits in hash_splits.values() if len(splits) > 1)
    duplicate_copies = sum(count - 1 for count in hash_counts.values() if count > 1)
    if groups_crossing:
        failures.append(f"{groups_crossing} leaf groups cross partitions")
    if sequences_crossing:
        failures.append(f"{sequences_crossing} sequence keys cross partitions")
    if missing:
        failures.append(f"{len(missing)} split paths missing from the dataset inventory")
    if duplicates_crossing or duplicate_copies:
        failures.append(f"byte-identical images: {duplicates_crossing} across splits, {duplicate_copies} copies")

    bad_folds = sum(
        1 for row in rows if (row.split == "train") != (row.cv_fold in (0, 1, 2)) or (row.split != "train" and row.cv_fold != -1)
    )
    if bad_folds:
        failures.append(f"{bad_folds} rows with inconsistent cv_fold")
    if any(row.in_tuning_subset and row.split != "train" for row in rows):
        failures.append("tuning subset contains non-train rows")

    classes_by_split = {split: len({r.class_id for r in rows if r.split == split}) for split in ALL_SPLITS}
    if any(classes_by_split[split] != len(class_names) for split in ALL_SPLITS):
        failures.append(f"not every class present in every split: {classes_by_split}")
    if failures:
        raise DataVerificationError("Split verification failed: " + "; ".join(failures))

    def per_class(split: str) -> dict[str, int]:
        counter = Counter(row.class_name for row in rows if row.split == split)
        return {name: counter.get(name, 0) for name in class_names}

    return {
        "counts": {split: counts.get(split, 0) for split in ALL_SPLITS},
        "eligible_images": len(rows),
        "images_in_inventory": len(inventory),
        "excluded_from_split": len(inventory) - len(rows),
        "groups": len({row.leaf_group for row in rows}),
        "groups_per_split": {s: len({r.leaf_group for r in rows if r.split == s}) for s in ALL_SPLITS},
        "groups_crossing_splits": groups_crossing,
        "sequence_keys_crossing_splits": sequences_crossing,
        "byte_duplicates_crossing_splits": duplicates_crossing,
        "classes_per_split": classes_by_split,
        "train_per_class": per_class("train"),
        "validation_per_class": per_class("validation"),
        "tuning_subset_rows": sum(row.in_tuning_subset for row in rows),
    }


def split_assignment_digest(rows: Sequence[SplitRow]) -> str:
    """Same formula as legacy ``src/images/dataset.py`` (recorded in A3 metadata)."""
    digest = hashlib.sha256()
    for row in sorted(rows, key=lambda r: r.relative_path):
        line = f"{row.relative_path}|{row.split}|{row.cv_fold}|{int(row.in_tuning_subset)}|{row.leaf_group}\n"
        digest.update(line.encode("utf-8"))
    return digest.hexdigest()


def verify_contract_data(class_names: Sequence[str]) -> tuple[list[SplitRow], dict[str, tuple[int, str]], dict[str, Any]]:
    """Full verification of the committed manifests (not the image bytes)."""
    if len(class_names) != NUM_CLASSES:
        raise DataVerificationError("Canonical class map must contain 38 classes.")
    split_sha = require_pinned_split_manifest()
    inventory, manifest = load_inventory()
    if set(manifest["class_distribution"]) != set(class_names):
        raise DataVerificationError("Dataset classes differ from the canonical class map.")
    rows = load_split_manifest(class_names)
    report = verify_split(rows, class_names, inventory)
    if report["images_in_inventory"] != EXPECTED_IMAGES_ON_DISK or report["eligible_images"] != EXPECTED_ELIGIBLE_IMAGES:
        raise DataVerificationError("Unexpected inventory or eligible image count.")
    legacy = json.loads(CANONICAL_METADATA_PATH.read_text(encoding="utf-8")).get("splits", {})
    assignment = split_assignment_digest(rows)
    if assignment != legacy.get("split_assignment_digest_sha256"):
        raise DataVerificationError("Split assignment differs from the one the legacy A3 model was trained on.")
    report["split_assignment_digest_sha256"] = assignment
    report["split_assignment_digest_matches_legacy_metadata"] = True
    report["split_manifest_sha256"] = split_sha
    report["split_manifest_git_blob_sha1"] = SPLIT_MANIFEST_GIT_BLOB_SHA1
    report["inventory_digest_sha256"] = manifest["integrity"]["inventory_digest_sha256"]
    report["source_revision"] = manifest["acquisition"]["source_revision"]
    return rows, inventory, report


def resolve_color_root(data_root: str | Path | None = None, *, repo_root: Path = REPO_ROOT) -> Path:
    """Locate ``raw/color``. Order: argument, env var, repo-local default caches."""
    candidates: list[Path] = []
    if data_root:
        candidates.append(Path(data_root).expanduser())
    elif os.getenv(DATA_ROOT_ENV, "").strip():
        candidates.append(Path(os.environ[DATA_ROOT_ENV].strip()).expanduser())
    else:
        candidates.extend(repo_root / relative for relative in DEFAULT_DATA_ROOTS)
    for candidate in candidates:
        for root in (candidate / "raw" / "color", candidate):
            if root.is_dir() and (root / "Apple___Apple_scab").is_dir():
                return root.resolve()
    raise DatasetUnavailableError(
        "PlantVillage raw/color not found. Pass --data-root, set "
        f"{DATA_ROOT_ENV}, or run scripts/download_plant_disease.py --source github "
        "--work-dir .cache/plantvillage/upstream --manifest-path .cache/plantvillage/manifest.local.json"
    )


def image_path(color_root: Path, relative_path: str) -> Path:
    """Resolve one dataset image, confined to ``color_root``."""
    posix = validate_relative_path(relative_path)
    root = Path(color_root).resolve()
    resolved = (root / posix.parts[0] / posix.parts[1]).resolve()
    if root not in resolved.parents:
        raise DataVerificationError(f"Path escapes the dataset root: {relative_path!r}")
    return resolved


def rows_for_split(rows: Iterable[SplitRow], split: str) -> list[SplitRow]:
    if split == "test":
        raise SealedTestPartitionError(
            "The held-out test partition is sealed until central approval (A6 contract)."
        )
    if split not in ACCESSIBLE_SPLITS:
        raise ValueError(f"split must be one of {ACCESSIBLE_SPLITS}.")
    return sorted((row for row in rows if row.split == split), key=lambda row: row.relative_path)


def subsample_per_class(rows: Sequence[SplitRow], per_class: int | None, seed: int) -> list[SplitRow]:
    """Deterministic per-class subset spread across leaf groups (smoke/pilot only)."""
    if per_class is None:
        return list(rows)
    if per_class < 1:
        raise ValueError("per_class must be >= 1.")
    rng = random.Random(seed)
    by_class: dict[int, dict[str, list[SplitRow]]] = defaultdict(lambda: defaultdict(list))
    for row in sorted(rows, key=lambda r: r.relative_path):
        by_class[row.class_id][row.leaf_group].append(row)
    selected: list[SplitRow] = []
    for class_id in sorted(by_class):
        groups = [by_class[class_id][key] for key in sorted(by_class[class_id])]
        rng.shuffle(groups)
        taken = 0
        depth = 0
        while taken < per_class and any(depth < len(group) for group in groups):
            for group in groups:
                if taken < per_class and depth < len(group):
                    selected.append(group[depth])
                    taken += 1
            depth += 1
    return sorted(selected, key=lambda row: row.relative_path)
