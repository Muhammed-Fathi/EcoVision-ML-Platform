"""Cache management for A3 extracted features.

A feature cache is only reused when **all** of the following bindings match:

* the dataset source revision (pinned upstream commit),
* the dataset manifest inventory digest (SHA-256 of the full file inventory),
* the feature-extraction configuration digest (``FeatureConfig.config_sha256()``),
* the split assignment digest (``split_assignment_digest(records)``),
* the cache format version.

Any mismatch invalidates the cache, so stale or incompatible feature matrices
can never be silently reused. Caches live under a gitignored cache directory
and are keyed by the combined binding digest.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .dataset import split_assignment_digest
from .features import FEATURE_EXTRACTION_NAME, FEATURE_EXTRACTION_VERSION

CACHE_FORMAT_VERSION = "a3-feature-cache-v1"


def build_cache_binding(
    *,
    manifest: dict[str, Any],
    feature_config: Any,
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Collect the bindings that uniquely identify a feature matrix."""
    source_revision = manifest.get("acquisition", {}).get("source_revision")
    inventory_digest = manifest.get("integrity", {}).get("inventory_digest_sha256")
    config_digest = feature_config.config_sha256()
    assignment_digest = split_assignment_digest(records)
    binding = {
        "cache_format_version": CACHE_FORMAT_VERSION,
        "source_revision": source_revision,
        "inventory_digest_sha256": inventory_digest,
        "feature_extraction": FEATURE_EXTRACTION_NAME,
        "feature_extraction_version": FEATURE_EXTRACTION_VERSION,
        "feature_config_sha256": config_digest,
        "split_assignment_sha256": assignment_digest,
    }
    return binding


def binding_sha256(binding: dict[str, Any]) -> str:
    import hashlib

    payload = json.dumps(binding, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def cache_paths(cache_dir: str | Path, binding: dict[str, Any]) -> dict[str, Path]:
    root = Path(cache_dir)
    digest = binding_sha256(binding)[:16]
    return {
        "dir": root,
        "features": root / f"features_{digest}.npy",
        "meta": root / f"features_{digest}.json",
        "binding": root / f"binding_{digest}.json",
    }


def cache_is_valid(cache_dir: str | Path, binding: dict[str, Any]) -> bool:
    paths = cache_paths(cache_dir, binding)
    if not paths["features"].exists() or not paths["meta"].exists() or not paths["binding"].exists():
        return False
    try:
        recorded = json.loads(paths["binding"].read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    return recorded == binding


def load_feature_cache(
    cache_dir: str | Path, binding: dict[str, Any], *, mmap_mode: str | None = None
) -> tuple[np.ndarray, dict[str, Any]] | None:
    if not cache_is_valid(cache_dir, binding):
        return None
    paths = cache_paths(cache_dir, binding)
    features = np.load(paths["features"], mmap_mode=mmap_mode)
    meta = json.loads(paths["meta"].read_text(encoding="utf-8"))
    return features, meta


def save_feature_cache(
    cache_dir: str | Path,
    binding: dict[str, Any],
    features: np.ndarray,
    meta: dict[str, Any],
) -> dict[str, Path]:
    paths = cache_paths(cache_dir, binding)
    paths["dir"].mkdir(parents=True, exist_ok=True)
    np.save(paths["features"], features)
    paths["meta"].write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    paths["binding"].write_text(json.dumps(binding, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return paths
