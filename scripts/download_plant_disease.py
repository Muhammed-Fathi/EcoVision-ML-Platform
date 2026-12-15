#!/usr/bin/env python3
"""Acquire the PlantVillage dataset (original RGB color variant) for EcoVision A3.

This script is the single, reproducible entry point for the A3 (Project 3) dataset.
It implements three approved acquisition routes and documents exactly what was
downloaded, from which pinned source revision, and with which integrity digests.

Routes
------
1. ``huggingface`` -- the approved primary source
   https://huggingface.co/datasets/mohanty/PlantVillage (via ``datasets``).
   This route is attempted first in ``auto`` mode and is only used when the
   Hugging Face Hub is actually reachable from the execution environment.
2. ``github`` -- the official author repository
   https://github.com/spMohanty/PlantVillage-Dataset.git
   Only the original color images (``raw/color/``) and the grouping/split
   metadata are fetched, using a pinned commit and a sparse partial clone so
   that the grayscale and segmented copies are never transferred.
3. ``local`` -- an owner-supplied directory or archive that already contains
   the same dataset (no network access required).

Design rules
------------
* Only the original RGB color variant is acquired. ``raw/grayscale`` and
  ``raw/segmented`` are deliberately excluded: they are derived copies of the
  same physical leaves and must never be treated as independent observations.
* No upstream code is executed. The author repository is treated strictly as
  a dataset + metadata source (we only invoke ``git`` on it).
* Acquisitions are idempotent: re-running the script re-verifies an existing
  checkout / manifest instead of downloading again.
* Archives are extracted member-by-member with path-traversal, symlink and
  size guards (``safe_extract_archive``).
* The generated ``manifest.json`` is deterministic. It records the exact source
  revision, the full file inventory (relative path, byte size, SHA-256), the
  observed class distribution, license/attribution notes, grouping metadata
  provenance, excluded content and the reasons for each exclusion.

Usage examples
--------------
::

    # Automatic route selection (Hugging Face probe -> GitHub fallback)
    python scripts/download_plant_disease.py

    # Explicit pinned GitHub acquisition into a local cache directory
    python scripts/download_plant_disease.py --source github \
        --work-dir .cache/plantvillage/upstream

    # Owner-supplied local copy (directory or .zip/.tar archive)
    python scripts/download_plant_disease.py --source local \
        --local-path /path/to/PlantVillage-Dataset

    # Re-verify an existing manifest against the files on disk
    python scripts/download_plant_disease.py --verify-only

Exit codes
----------
0  acquisition/verification succeeded
1  acquisition failed (a clear blocker message is printed)
2  invalid command-line usage (handled by argparse)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.error
import urllib.request
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

# --------------------------------------------------------------------------
# Constants (pinned provenance)
# --------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[1]

DATASET_NAME = "PlantVillage"
DATASET_VARIANT = "raw/color"
UPSTREAM_GITHUB_URL = "https://github.com/spMohanty/PlantVillage-Dataset.git"
UPSTREAM_GITHUB_WEB = "https://github.com/spMohanty/PlantVillage-Dataset"
UPSTREAM_HF_URL = "https://huggingface.co/datasets/mohanty/PlantVillage"
UPSTREAM_HF_API = "https://huggingface.co/api/datasets/mohanty/PlantVillage"

# Pinned author-repository commit inspected for this checkpoint. Using a fixed
# SHA (instead of a moving branch) keeps acquisition reproducible.
PINNED_REVISION = "7f7ecc7e1eaca78107e3affe7cb5abd9427e139a"

HF_DATASET_ID = "mohanty/PlantVillage"
HF_CONFIG_NAME = "color"

# Sparse checkout patterns: only the original color images and the metadata
# needed to reconstruct the grouping / official split are materialized.
SPARSE_PATTERNS = [
    "/raw/color/",
    "/leaf_grouping/",
    "/README.md",
    "/README_HF.md",
    "/CITATION.cff",
    "/plant_village.py",
    "/data_distribution_for_SVM/test_mapping.txt",
    "/data_distribution_for_SVM/train_mapping.txt",
    "/generate_data_for_SVM.py",
    "/scripts/",
]

REQUIRED_UPSTREAM_PATHS = [
    "raw/color",
    "leaf_grouping/leaf-map.json",
    "data_distribution_for_SVM/test_mapping.txt",
    "data_distribution_for_SVM/train_mapping.txt",
]

DEFAULT_WORK_DIR = "data/plant_disease/plantvillage"
DEFAULT_MANIFEST_PATH = "data/plant_disease/manifest.json"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# Archive extraction guard rails.
MAX_ARCHIVE_MEMBERS = 250_000
MAX_ARCHIVE_BYTES = 20 * 1024**3  # 20 GiB (raw color variant is ~0.9 GiB)

ATTRIBUTION_CITATION = (
    "Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). Using deep learning "
    "for image-based plant disease detection. Frontiers in Plant Science, 7, "
    "1419. DOI: 10.3389/fpls.2016.01419"
)

ACQUISITION_STAMP_FILE = ".ecovision_acquisition.json"


class AcquisitionError(RuntimeError):
    """Raised when dataset acquisition cannot be completed safely."""


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run_git(args: list[str], cwd: Path, *, check: bool = True) -> subprocess.CompletedProcess:
    """Run a git command with a neutral, non-interactive environment."""
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    result = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
    )
    if check and result.returncode != 0:
        raise AcquisitionError(
            f"git {' '.join(args)} failed in {cwd} (exit {result.returncode}):\n"
            f"STDOUT: {result.stdout.strip()}\nSTDERR: {result.stderr.strip()}"
        )
    return result


def _resolve(path: str | Path) -> Path:
    """Resolve a path relative to the repository root if not absolute."""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else (REPO_ROOT / candidate)


def _class_metadata(class_name: str) -> dict[str, Any]:
    """Split a PlantVillage folder name into species / condition / health flag."""
    if "___" in class_name:
        species, condition = class_name.split("___", 1)
    else:  # defensive: the 38 official folders all use the 'Species___Condition' form
        species, condition = class_name, "unknown"
    readable_condition = condition.replace("_", " ").strip()
    return {
        "class_name": class_name,
        "species": species,
        "condition": condition,
        "condition_readable": readable_condition,
        "is_healthy": condition.strip().lower() == "healthy",
    }


# --------------------------------------------------------------------------
# Route probing
# --------------------------------------------------------------------------


def probe_huggingface(timeout: float = 10.0) -> tuple[bool, str]:
    """Return (reachable, detail) for the approved Hugging Face dataset page."""
    request = urllib.request.Request(
        UPSTREAM_HF_API,
        headers={"User-Agent": "ecovision-a3-acquisition/1.0"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            status = getattr(response, "status", 200)
            if status == 200:
                return True, f"Hugging Face API reachable (HTTP {status})"
            return False, f"Hugging Face API returned HTTP {status}"
    except (urllib.error.URLError, OSError, ValueError) as exc:  # network/SSL block
        return False, f"Hugging Face unreachable from this environment: {exc}"


# --------------------------------------------------------------------------
# Route 1: Hugging Face (approved primary source)
# --------------------------------------------------------------------------


def acquire_from_huggingface(work_dir: Path) -> dict[str, Any]:
    """Materialize the official Hugging Face dataset into the local layout.

    The dataset builder exposes an ``image_path`` (e.g. ``raw/color/Class/x.JPG``),
    a ``label`` and an author-provided ``leaf_id`` per row. We export the images
    to ``<work_dir>/raw/color/<class>/<basename>`` and persist the author leaf
    identifiers and official split names in ``<work_dir>/hf_grouping.json`` so
    the downstream A3 loader can use the verified grouping directly.
    """
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:  # pragma: no cover - dependency is pinned in requirements.txt
        raise AcquisitionError(
            "The 'datasets' package is required for the Hugging Face route. "
            "Install requirements.txt first."
        ) from exc

    try:
        dataset = load_dataset(HF_DATASET_ID, HF_CONFIG_NAME)
    except Exception as exc:  # network / hub errors
        raise AcquisitionError(
            f"Hugging Face dataset download failed for {HF_DATASET_ID!r} "
            f"(config {HF_CONFIG_NAME!r}): {exc}"
        ) from exc

    color_root = work_dir / "raw" / "color"
    color_root.mkdir(parents=True, exist_ok=True)

    leaf_ids: dict[str, str] = {}
    split_of: dict[str, str] = {}
    class_labels: dict[str, str] = {}

    for split_name in dataset.keys():
        split_ds = dataset[split_name]
        features = getattr(split_ds, "features", {})
        label_feature = features.get("label")
        names = getattr(label_feature, "names", None)
        for row in split_ds:
            image_path = str(row.get("image_path") or "").strip()
            label = row.get("label")
            if isinstance(label, int) and names is not None and 0 <= label < len(names):
                class_name = names[label]
            elif isinstance(label, str):
                class_name = label
            else:
                raise AcquisitionError(
                    f"Unexpected label value {label!r} in Hugging Face row (split {split_name})."
                )
            class_labels[class_name] = class_name
            base_name = Path(image_path).name or f"{abs(hash((split_name, class_name, image_path)))}.jpg"
            rel_path = f"{class_name}/{base_name}"
            target = color_root / class_name / base_name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                image = row["image"]
                image.save(target)
            leaf_ids[rel_path] = str(row.get("leaf_id", ""))
            split_of[rel_path] = str(split_name)

    (work_dir / "hf_grouping.json").write_text(
        json.dumps(
            {"leaf_ids": leaf_ids, "splits": split_of},
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return {
        "route": "huggingface",
        "source_url": UPSTREAM_HF_URL,
        "dataset_id": HF_DATASET_ID,
        "config": HF_CONFIG_NAME,
        "source_revision": _hf_revision(),
        "hf_grouping_file": "hf_grouping.json",
    }


def _hf_revision() -> str:
    """Best-effort lookup of the Hugging Face repository commit SHA."""
    try:
        from huggingface_hub import HfApi  # type: ignore

        info = HfApi().dataset_info(HF_DATASET_ID)
        return str(getattr(info, "sha", "") or "unknown")
    except Exception:
        return "unknown"


# --------------------------------------------------------------------------
# Route 2: Official GitHub dataset repository (pinned, sparse, partial)
# --------------------------------------------------------------------------


def _github_checkout_ready(work_dir: Path, revision: str) -> bool:
    if not (work_dir / ".git").exists():
        return False
    try:
        head = _run_git(["rev-parse", "HEAD"], work_dir).stdout.strip()
    except AcquisitionError:
        return False
    if head != revision:
        return False
    return all((work_dir / rel).exists() for rel in REQUIRED_UPSTREAM_PATHS)


def acquire_from_github(work_dir: Path, revision: str, *, refresh: bool = False) -> dict[str, Any]:
    """Fetch only ``raw/color`` + grouping metadata at a pinned commit.

    A shallow, blob-filtered, sparse checkout is used so that the grayscale and
    segmented variants (and the duplicated SVM sample folders) are never
    transferred. The upstream repository is treated as a data source only; no
    upstream Python code is executed.
    """
    if shutil.which("git") is None:
        raise AcquisitionError("git is required for the GitHub acquisition route.")

    if not refresh and _github_checkout_ready(work_dir, revision):
        return {
            "route": "github_sparse_partial_clone",
            "source_url": UPSTREAM_GITHUB_URL,
            "source_web": UPSTREAM_GITHUB_WEB,
            "source_revision": revision,
            "work_dir": str(work_dir),
            "already_present": True,
        }

    if refresh and (work_dir / ".git").exists():
        # Re-fetch the pinned revision; never force-push (read-only consumer).
        _run_git(["fetch", "--depth", "1", "--filter=blob:none", "origin", revision], work_dir)
        _run_git(["checkout", "-q", revision], work_dir)
        return {
            "route": "github_sparse_partial_clone",
            "source_url": UPSTREAM_GITHUB_URL,
            "source_web": UPSTREAM_GITHUB_WEB,
            "source_revision": revision,
            "work_dir": str(work_dir),
            "already_present": False,
            "refreshed": True,
        }

    if work_dir.exists() and any(work_dir.iterdir()):
        # A non-git directory with unrelated content must not be silently reused.
        raise AcquisitionError(
            f"Work directory exists but is not a verified PlantVillage checkout: {work_dir}. "
            "Use --work-dir to point at an empty/cache directory or --refresh to re-fetch."
        )

    work_dir.mkdir(parents=True, exist_ok=True)
    _run_git(["init", "-q"], work_dir)
    _run_git(["remote", "add", "origin", UPSTREAM_GITHUB_URL], work_dir)
    _run_git(["config", "gc.auto", "0"], work_dir)
    _run_git(["sparse-checkout", "init", "--no-cone"], work_dir)
    _run_git(["sparse-checkout", "set", "--no-cone", *SPARSE_PATTERNS], work_dir)
    _run_git(
        ["fetch", "--depth", "1", "--filter=blob:none", "origin", revision],
        work_dir,
    )
    _run_git(["checkout", "-q", "FETCH_HEAD"], work_dir)

    head = _run_git(["rev-parse", "HEAD"], work_dir).stdout.strip()
    if head != revision:
        raise AcquisitionError(
            f"Checked-out commit {head} does not match the pinned revision {revision}."
        )
    missing = [rel for rel in REQUIRED_UPSTREAM_PATHS if not (work_dir / rel).exists()]
    if missing:
        raise AcquisitionError(
            f"GitHub acquisition is incomplete; missing required paths: {missing}"
        )

    return {
        "route": "github_sparse_partial_clone",
        "source_url": UPSTREAM_GITHUB_URL,
        "source_web": UPSTREAM_GITHUB_WEB,
        "source_revision": revision,
        "work_dir": str(work_dir),
        "already_present": False,
        "sparse_patterns": SPARSE_PATTERNS,
    }


# --------------------------------------------------------------------------
# Route 3: Owner-supplied local directory / archive
# --------------------------------------------------------------------------


def _is_within(base: Path, target: Path) -> bool:
    try:
        target.resolve().relative_to(base.resolve())
        return True
    except ValueError:
        return False


def safe_extract_archive(archive_path: Path, dest_dir: Path) -> int:
    """Safely extract a .zip / .tar(.gz/.bz2/.xz) archive into ``dest_dir``.

    Guards against absolute paths, parent-directory traversal, symlinks/hardlinks
    and zip bombs (member count + total uncompressed size limits). Returns the
    number of extracted regular files.
    """
    if not archive_path.exists():
        raise AcquisitionError(f"Archive not found: {archive_path}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    extracted = 0
    total_bytes = 0
    members = 0

    name = archive_path.name.lower()
    if name.endswith(".zip"):
        with zipfile.ZipFile(archive_path) as zf:
            for info in zf.infolist():
                members += 1
                if members > MAX_ARCHIVE_MEMBERS:
                    raise AcquisitionError("Archive exceeds the member-count safety limit.")
                member_path = Path(info.filename)
                if member_path.is_absolute() or ".." in member_path.parts:
                    raise AcquisitionError(f"Unsafe archive member path: {info.filename!r}")
                if info.is_dir():
                    continue
                # Refuse symlinks encoded in zip external attributes.
                mode = (info.external_attr >> 16) & 0o170000
                if mode == 0o120000:
                    raise AcquisitionError(f"Archive contains a symlink: {info.filename!r}")
                total_bytes += info.file_size
                if total_bytes > MAX_ARCHIVE_BYTES:
                    raise AcquisitionError("Archive exceeds the uncompressed size safety limit.")
                target = (dest_dir / member_path).resolve()
                if not _is_within(dest_dir, target):
                    raise AcquisitionError(f"Archive member escapes destination: {info.filename!r}")
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst, 1024 * 1024)
                extracted += 1
        return extracted

    if name.endswith((".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz")):
        with tarfile.open(archive_path) as tf:
            for member in tf.getmembers():
                members += 1
                if members > MAX_ARCHIVE_MEMBERS:
                    raise AcquisitionError("Archive exceeds the member-count safety limit.")
                member_path = Path(member.name)
                if member_path.is_absolute() or ".." in member_path.parts:
                    raise AcquisitionError(f"Unsafe archive member path: {member.name!r}")
                if member.issym() or member.islnk() or member.isdev():
                    raise AcquisitionError(f"Archive contains a link/device member: {member.name!r}")
                if not member.isfile():
                    continue
                total_bytes += member.size
                if total_bytes > MAX_ARCHIVE_BYTES:
                    raise AcquisitionError("Archive exceeds the uncompressed size safety limit.")
                target = (dest_dir / member_path).resolve()
                if not _is_within(dest_dir, target):
                    raise AcquisitionError(f"Archive member escapes destination: {member.name!r}")
                target.parent.mkdir(parents=True, exist_ok=True)
                source = tf.extractfile(member)
                if source is None:
                    continue
                with source, target.open("wb") as dst:
                    shutil.copyfileobj(source, dst, 1024 * 1024)
                extracted += 1
        return extracted

    raise AcquisitionError(
        f"Unsupported archive type: {archive_path.suffix}. Supported: .zip, .tar, .tar.gz/.tgz, .tar.bz2, .tar.xz."
    )


def _locate_color_root(base: Path) -> Path | None:
    """Find a directory that directly contains the 38 PlantVillage class folders."""
    candidates = [
        base,
        base / "raw" / "color",
        base / "PlantVillage-Dataset-master" / "raw" / "color",
        base / "PlantVillage-Dataset" / "raw" / "color",
    ]
    for candidate in candidates:
        if not candidate.is_dir():
            continue
        subdirs = [p for p in candidate.iterdir() if p.is_dir() and not p.name.startswith(".")]
        if len(subdirs) >= 30 and all(any(p.iterdir()) for p in subdirs[:5]):
            if all("___" in p.name for p in subdirs):
                return candidate
    return None


def acquire_from_local(local_path: Path, work_dir: Path) -> dict[str, Any]:
    """Use an owner-supplied copy of the dataset (directory or archive)."""
    local_path = local_path.expanduser().resolve()
    if not local_path.exists():
        raise AcquisitionError(f"Local dataset path does not exist: {local_path}")

    extracted_from_archive = False
    if local_path.is_file():
        staging = work_dir / "local_extract"
        if not staging.exists():
            n_files = safe_extract_archive(local_path, staging)
            print(f"[local] safely extracted {n_files} files into {staging}")
        extracted_from_archive = True
        source_root = staging
    elif local_path.is_dir():
        source_root = local_path
    else:
        raise AcquisitionError(f"Unsupported local path type: {local_path}")

    color_root = _locate_color_root(source_root)
    if color_root is None:
        raise AcquisitionError(
            "Could not locate the 38 PlantVillage class folders under the supplied path. "
            "Expected either '<root>/raw/color/<Class>/...' or '<root>/<Class>/...'."
        )

    target_color_root = work_dir / "raw" / "color"
    if color_root.resolve() != target_color_root.resolve():
        target_color_root.parent.mkdir(parents=True, exist_ok=True)
        if target_color_root.exists():
            shutil.rmtree(target_color_root)
        shutil.copytree(color_root, target_color_root)

    # Copy grouping metadata when available next to the local dataset.
    metadata_candidates = [source_root / "leaf_grouping", source_root / "raw" / ".." / "leaf_grouping"]
    metadata_copied = False
    for candidate in metadata_candidates:
        if candidate.is_dir() and (candidate / "leaf-map.json").exists():
            target = work_dir / "leaf_grouping"
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(candidate, target)
            metadata_copied = True
            break
    split_candidates = [
        source_root / "data_distribution_for_SVM",
        source_root / "raw" / ".." / "data_distribution_for_SVM",
    ]
    for candidate in split_candidates:
        if candidate.is_dir() and (candidate / "test_mapping.txt").exists():
            target = work_dir / "data_distribution_for_SVM"
            target.mkdir(parents=True, exist_ok=True)
            for fname in ("test_mapping.txt", "train_mapping.txt"):
                src = candidate / fname
                if src.exists():
                    shutil.copy2(src, target / fname)
            break

    return {
        "route": "local_supplied",
        "source_url": str(local_path),
        "source_revision": "local-supplied-copy",
        "work_dir": str(work_dir),
        "extracted_from_archive": extracted_from_archive,
        "grouping_metadata_copied": metadata_copied,
    }


# --------------------------------------------------------------------------
# Inventory + manifest
# --------------------------------------------------------------------------


def resolve_color_root(work_dir: Path) -> Path:
    """Return the directory holding the class folders for the acquired dataset."""
    for candidate in (
        work_dir / "raw" / "color",
        work_dir / "hf_export" / "raw" / "color",
    ):
        if candidate.is_dir():
            return candidate
    raise AcquisitionError(
        f"No color image directory found under {work_dir}. Run an acquisition first."
    )


def _iter_image_files(color_root: Path) -> Iterable[Path]:
    for class_dir in sorted(p for p in color_root.iterdir() if p.is_dir()):
        for file_path in sorted(class_dir.iterdir()):
            if file_path.is_file():
                yield file_path


def build_inventory(color_root: Path) -> dict[str, Any]:
    """Hash every file under ``color_root`` and summarize the class distribution."""
    rows: list[list[Any]] = []
    class_counts: Counter[str] = Counter()
    unexpected_files: list[dict[str, str]] = []

    for file_path in _iter_image_files(color_root):
        class_name = file_path.parent.name
        rel_path = f"{class_name}/{file_path.name}"
        size = file_path.stat().st_size
        sha = _sha256_file(file_path)
        rows.append([rel_path, size, sha])
        class_counts[class_name] += 1
        if file_path.suffix.lower() not in IMAGE_EXTENSIONS:
            unexpected_files.append({"relative_path": rel_path, "reason": "non-image extension"})

    rows.sort(key=lambda row: row[0])

    digest = hashlib.sha256()
    for rel_path, size, sha in rows:
        digest.update(f"{rel_path}\0{size}\0{sha}\n".encode("utf-8"))

    class_metadata = {name: _class_metadata(name) for name in sorted(class_counts)}
    species = sorted({meta["species"] for meta in class_metadata.values()})

    return {
        "inventory": {
            "columns": ["relative_path", "size_bytes", "sha256"],
            "row_count": len(rows),
            "rows": rows,
        },
        "counts": {
            "images": len(rows),
            "classes": len(class_counts),
            "species": len(species),
            "total_bytes": sum(size for _, size, _ in rows),
        },
        "species": species,
        "class_distribution": {name: class_counts[name] for name in sorted(class_counts)},
        "class_metadata": class_metadata,
        "unexpected_files": unexpected_files,
        "integrity": {"inventory_digest_sha256": digest.hexdigest()},
    }


def _grouping_provenance(work_dir: Path) -> dict[str, Any]:
    """Describe the grouping metadata that accompanies the acquired images."""
    provenance: dict[str, Any] = {
        "authors_leaf_map": None,
        "official_split_mapping": None,
        "notes": [
            "The authors provide a leaf-map (leaf_grouping/leaf-map.json) that maps "
            "image filename identifiers to physical-leaf identifiers.",
            "data_distribution_for_SVM/test_mapping.txt is the authors' held-out test "
            "assignment for the color dataset (the train_mapping.txt file is only a "
            "20% SVM-training sample of the train side).",
            "Unmapped images (e.g. classes without leaf-grouping sheets) are handled "
            "explicitly and qualified in the A3 grouping audit; they are never "
            "silently treated as verified distinct physical leaves.",
        ],
    }
    leaf_map = work_dir / "leaf_grouping" / "leaf-map.json"
    if leaf_map.exists():
        try:
            data = json.loads(leaf_map.read_text(encoding="utf-8"))
            provenance["authors_leaf_map"] = {
                "path": "leaf_grouping/leaf-map.json",
                "sha256": _sha256_file(leaf_map),
                "bytes": leaf_map.stat().st_size,
                "entries": len(data) if isinstance(data, dict) else None,
            }
        except json.JSONDecodeError:
            provenance["authors_leaf_map"] = {"path": "leaf_grouping/leaf-map.json", "error": "invalid JSON"}

    test_map = work_dir / "data_distribution_for_SVM" / "test_mapping.txt"
    if test_map.exists():
        lines = [line for line in test_map.read_text(encoding="utf-8").splitlines() if "\t" in line]
        provenance["official_split_mapping"] = {
            "test_mapping": {
                "path": "data_distribution_for_SVM/test_mapping.txt",
                "sha256": _sha256_file(test_map),
                "rows": len(lines),
            }
        }
        train_map = work_dir / "data_distribution_for_SVM" / "train_mapping.txt"
        if train_map.exists():
            train_lines = [line for line in train_map.read_text(encoding="utf-8").splitlines() if "\t" in line]
            provenance["official_split_mapping"]["train_mapping"] = {
                "path": "data_distribution_for_SVM/train_mapping.txt",
                "sha256": _sha256_file(train_map),
                "rows": len(train_lines),
                "note": "20% sample of the authors' train side (generate_data_for_SVM.py), not the full train split.",
            }

    hf_grouping = work_dir / "hf_grouping.json"
    if hf_grouping.exists():
        provenance["hf_grouping"] = {
            "path": "hf_grouping.json",
            "sha256": _sha256_file(hf_grouping),
            "note": "Leaf identifiers and official train/test assignment exported from the Hugging Face builder.",
        }
    return provenance


def build_manifest(
    *,
    work_dir: Path,
    manifest_path: Path,
    acquisition: dict[str, Any],
    acquired_at_utc: str,
) -> dict[str, Any]:
    color_root = resolve_color_root(work_dir)
    inventory_block = build_inventory(color_root)

    manifest: dict[str, Any] = {
        "project": "images",
        "project_name": "EcoVision A3 - Plant Disease Image Classification",
        "dataset_name": DATASET_NAME,
        "dataset_variant": DATASET_VARIANT,
        "dataset_description": (
            "Original RGB color leaf photographs of 38 plant-disease classes across "
            "14 crop species (PlantVillage, Mohanty et al. 2016)."
        ),
        "source": {
            "approved_primary_source": UPSTREAM_HF_URL,
            "official_author_repository": UPSTREAM_GITHUB_WEB,
            "official_author_repository_git": UPSTREAM_GITHUB_URL,
            "paper": "https://doi.org/10.3389/fpls.2016.01419",
        },
        "acquisition": {
            "route": acquisition.get("route"),
            "source_url": acquisition.get("source_url"),
            "source_revision": acquisition.get("source_revision"),
            "pinned_revision": PINNED_REVISION,
            "acquired_at_utc": acquired_at_utc,
            "manifest_generated_at_utc": _utc_now(),
            "work_dir": str(work_dir),
            "sparse_patterns": acquisition.get("sparse_patterns", SPARSE_PATTERNS),
            "local_extract": bool(acquisition.get("extracted_from_archive", False)),
            "upstream_code_executed": False,
            "script": "scripts/download_plant_disease.py",
            "notes": [
                "raw/color only: grayscale and segmented variants were deliberately NOT "
                "downloaded (derived copies of the same physical leaves).",
                "No upstream Python scripts were executed; the repository is used as a "
                "dataset and metadata source only.",
                "huggingface.co is blocked by the execution sandbox network allowlist, so "
                "the pinned official GitHub repository was used as the approved "
                "alternative acquisition route for the same PlantVillage dataset.",
            ],
        },
        "license_and_attribution": {
            "upstream_dataset_card_license": "CC BY-SA 3.0 (declared in README_HF.md and plant_village.py)",
            "upstream_repository_license_file": "not present in the author repository (GitHub API reports license: None)",
            "redistribution_note": (
                "Public accessibility does not grant unrestricted redistribution rights. "
                "EcoVision does not redistribute the images: raw payloads stay local "
                "(gitignored) and only this manifest/derived aggregate artifacts are committed. "
                "Users must verify the upstream license terms independently before any redistribution."
            ),
            "citation": ATTRIBUTION_CITATION,
            "citation_file": "CITATION.cff (author repository)",
        },
        "counts": inventory_block["counts"],
        "species": inventory_block["species"],
        "class_distribution": inventory_block["class_distribution"],
        "class_metadata": inventory_block["class_metadata"],
        "grouping": _grouping_provenance(work_dir),
        "excluded_from_acquisition": [
            {
                "content": "raw/grayscale",
                "reason": "Derived grayscale copies of the same physical leaves; A3 uses the original RGB color variant only.",
            },
            {
                "content": "raw/segmented",
                "reason": "Derived background-removed copies of the same physical leaves; not independent observations.",
            },
            {
                "content": "data_distribution_for_SVM/train/*, test/* image copies",
                "reason": "Re-encoded SVM sample copies (8751 + 10547 images) of images already contained in raw/color; only the text mapping files are used as split metadata.",
            },
            {
                "content": "generated_for_paper/*, logs/*",
                "reason": "Paper figures and Slurm logs; not needed for model training and excluded by the sparse checkout.",
            },
            {
                "content": "leaf_grouping/leaf_maps/*.xlsx, Google Leaf Counts.zip raw spreadsheets",
                "reason": "Author working spreadsheets; the aggregated leaf-map.json (derived from them by the authors) plus filtered_leafmaps CSVs are acquired instead.",
            },
        ],
        "unexpected_files": inventory_block["unexpected_files"],
        "integrity": inventory_block["integrity"],
        "inventory": inventory_block["inventory"],
        "notes": [
            "Counts and digests above were computed from the actual files on disk at acquisition time.",
            "The expected brief count is approximately 54,306; the pinned upstream revision contains 54,305 color images.",
            "The single PNG (RGBA) file in Pepper,_bell___healthy is decoded and converted to RGB by the preprocessing pipeline.",
        ],
    }
    return manifest


_ROWS_MARKER = '"__INVENTORY_ROWS__"'


def serialize_manifest(manifest: dict[str, Any]) -> str:
    """Serialize the manifest deterministically.

    The small, human-reviewable metadata blocks are pretty-printed (indent=2),
    while the 54k-row file inventory is embedded as compact JSON to keep the
    committed manifest at a reasonable size. The result is byte-for-byte stable
    for identical input ordering.
    """
    rows = manifest.get("inventory", {}).get("rows", [])
    meta_view = {
        **{k: v for k, v in manifest.items() if k != "inventory"},
        "inventory": {
            **{k: v for k, v in manifest.get("inventory", {}).items() if k != "rows"},
            "rows": "__INVENTORY_ROWS__",
        },
    }
    pretty = json.dumps(meta_view, indent=2, ensure_ascii=False)
    compact_rows = json.dumps(rows, separators=(",", ":"), ensure_ascii=False)
    serialized = pretty.replace(_ROWS_MARKER, compact_rows, 1)
    return serialized + "\n"


def write_manifest_if_changed(manifest: dict[str, Any], manifest_path: Path) -> bool:
    """Write the manifest deterministically; return True when the file changed.

    Idempotency: if a manifest already exists and everything except the
    ``manifest_generated_at_utc`` stamp is identical, the existing stamp is
    preserved and the file is left untouched.
    """
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            existing_stamp = existing.get("acquisition", {}).get("manifest_generated_at_utc")
            if existing_stamp:
                candidate = json.loads(json.dumps(manifest))
                candidate.setdefault("acquisition", {})["manifest_generated_at_utc"] = existing_stamp
                if serialize_manifest(candidate) == manifest_path.read_text(encoding="utf-8"):
                    return False
        except json.JSONDecodeError:
            pass
    serialized = serialize_manifest(manifest)
    if manifest_path.exists() and manifest_path.read_text(encoding="utf-8") == serialized:
        return False
    manifest_path.write_text(serialized, encoding="utf-8")
    return True


# --------------------------------------------------------------------------
# Verification
# --------------------------------------------------------------------------


def verify_manifest(manifest_path: Path, work_dir: Path) -> dict[str, Any]:
    """Recompute the inventory digest and compare against the recorded manifest."""
    if not manifest_path.exists():
        raise AcquisitionError(f"Manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    color_root = resolve_color_root(work_dir)
    inventory_block = build_inventory(color_root)

    recorded = manifest.get("integrity", {}).get("inventory_digest_sha256")
    actual = inventory_block["integrity"]["inventory_digest_sha256"]
    recorded_counts = manifest.get("counts", {})
    report = {
        "manifest_path": str(manifest_path),
        "manifest_recorded_digest": recorded,
        "recomputed_digest": actual,
        "digest_match": recorded == actual,
        "recorded_counts": recorded_counts,
        "recomputed_counts": inventory_block["counts"],
        "counts_match": recorded_counts == inventory_block["counts"],
    }
    report["verified"] = bool(report["digest_match"] and report["counts_match"])
    return report


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _load_stamp(work_dir: Path) -> dict[str, Any]:
    stamp = work_dir / ACQUISITION_STAMP_FILE
    if stamp.exists():
        try:
            return json.loads(stamp.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def _save_stamp(work_dir: Path, data: dict[str, Any]) -> None:
    stamp = work_dir / ACQUISITION_STAMP_FILE
    stamp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Acquire/verify the PlantVillage RGB color dataset for EcoVision A3.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--source",
        choices=["auto", "huggingface", "github", "local"],
        default="auto",
        help="Acquisition route. 'auto' probes Hugging Face first, then falls back to the pinned GitHub repository.",
    )
    parser.add_argument(
        "--revision",
        default=PINNED_REVISION,
        help="Pinned upstream git commit SHA for the GitHub route.",
    )
    parser.add_argument(
        "--work-dir",
        default=DEFAULT_WORK_DIR,
        help="Local directory where the dataset is materialized (gitignored).",
    )
    parser.add_argument(
        "--local-path",
        default=None,
        help="Owner-supplied dataset directory or archive (required for --source local).",
    )
    parser.add_argument(
        "--manifest-path",
        default=DEFAULT_MANIFEST_PATH,
        help="Path of the JSON provenance/integrity manifest to write.",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Re-fetch the pinned GitHub revision even when a verified checkout already exists.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Do not acquire; only re-verify the existing manifest against the files on disk.",
    )
    parser.add_argument(
        "--hf-timeout",
        type=float,
        default=10.0,
        help="Seconds to wait for the Hugging Face reachability probe.",
    )
    args = parser.parse_args(argv)

    work_dir = _resolve(args.work_dir)
    manifest_path = _resolve(args.manifest_path)

    try:
        if args.verify_only:
            report = verify_manifest(manifest_path, work_dir)
            print(json.dumps(report, indent=2))
            return 0 if report["verified"] else 1

        stamp = _load_stamp(work_dir)
        acquired_at = stamp.get("acquired_at_utc") or _utc_now()

        if args.source == "local":
            if not args.local_path:
                raise AcquisitionError("--local-path is required with --source local.")
            acquisition = acquire_from_local(Path(args.local_path), work_dir)
        elif args.source == "huggingface":
            acquisition = acquire_from_huggingface(work_dir)
        elif args.source == "github":
            acquisition = acquire_from_github(work_dir, args.revision, refresh=args.refresh)
        else:  # auto
            reachable, detail = probe_huggingface(timeout=args.hf_timeout)
            print(f"[auto] Hugging Face probe: {detail}")
            if reachable:
                acquisition = acquire_from_huggingface(work_dir)
            else:
                print("[auto] Falling back to the pinned official GitHub repository.")
                acquisition = acquire_from_github(work_dir, args.revision, refresh=args.refresh)

        _save_stamp(
            work_dir,
            {
                "acquired_at_utc": acquired_at,
                "route": acquisition.get("route"),
                "source_revision": acquisition.get("source_revision"),
            },
        )

        manifest = build_manifest(
            work_dir=work_dir,
            manifest_path=manifest_path,
            acquisition=acquisition,
            acquired_at_utc=acquired_at,
        )
        changed = write_manifest_if_changed(manifest, manifest_path)

        print("=== PlantVillage acquisition summary ===")
        print(f"route              : {acquisition.get('route')}")
        print(f"source_revision    : {acquisition.get('source_revision')}")
        print(f"work_dir           : {work_dir}")
        print(f"manifest_path      : {manifest_path} ({'updated' if changed else 'unchanged'})")
        print(f"images             : {manifest['counts']['images']}")
        print(f"classes            : {manifest['counts']['classes']}")
        print(f"species            : {manifest['counts']['species']}")
        print(f"total_bytes        : {manifest['counts']['total_bytes']}")
        print(f"inventory_digest   : {manifest['integrity']['inventory_digest_sha256']}")
        return 0
    except AcquisitionError as exc:
        print(f"ACQUISITION BLOCKER: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
