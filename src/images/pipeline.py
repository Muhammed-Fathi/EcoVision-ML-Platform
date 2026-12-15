"""A3 orchestration helpers: cached feature-matrix construction and model specs.

Everything here is deterministic and resource-aware:

* features are extracted image-by-image (batched across worker processes when
  requested) and immediately reduced to the compact feature vector;
* the resulting matrix can be cached and is only reused when the cache binding
  (source revision + inventory digest + feature config + split assignment)
  matches;
* the three required model families are defined as sklearn ``Pipeline`` objects
  that are pure ``scikit-learn`` objects, so the serialised best model never
  depends on notebook-local classes.
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .cache import (
    build_cache_binding,
    load_feature_cache,
    save_feature_cache,
)
from .features import (
    DEFAULT_FEATURE_CONFIG,
    FeatureConfig,
    extract_features,
    feature_dimension,
)


def _extract_chunk(args: tuple) -> tuple[int, np.ndarray, float]:
    root_str, rel_paths, config_dict, start_index = args
    config = FeatureConfig.from_dict(config_dict)
    root = Path(root_str)
    started = time.time()
    rows = []
    for rel in rel_paths:
        rows.append(extract_features(root / rel, config))
    matrix = np.stack(rows, axis=0) if rows else np.zeros((0, feature_dimension(config)), dtype=np.float32)
    return start_index, matrix, time.time() - started


def extract_feature_matrix(
    color_root: str | Path,
    rel_paths: Sequence[str],
    config: FeatureConfig = DEFAULT_FEATURE_CONFIG,
    *,
    n_workers: int = 1,
    chunk_size: int = 512,
    progress: bool = True,
) -> np.ndarray:
    """Extract an (n, dim) float32 feature matrix for the given relative paths."""
    root = Path(color_root)
    rel_paths = list(rel_paths)
    if not rel_paths:
        return np.zeros((0, feature_dimension(config)), dtype=np.float32)

    dim = feature_dimension(config)
    if n_workers <= 1 or len(rel_paths) < chunk_size:
        matrix = np.zeros((len(rel_paths), dim), dtype=np.float32)
        started = time.time()
        for index, rel in enumerate(rel_paths):
            matrix[index] = extract_features(root / rel, config)
            if progress and (index + 1) % 5000 == 0:
                elapsed = time.time() - started
                print(f"  extracted {index + 1}/{len(rel_paths)} images ({elapsed:.0f}s)", flush=True)
        return matrix

    chunks = [
        (str(root), rel_paths[i : i + chunk_size], config.to_dict(), i)
        for i in range(0, len(rel_paths), chunk_size)
    ]
    matrix = np.zeros((len(rel_paths), dim), dtype=np.float32)
    started = time.time()
    completed = 0
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for start_index, chunk_matrix, _ in pool.map(_extract_chunk, chunks):
            matrix[start_index : start_index + len(chunk_matrix)] = chunk_matrix
            completed += len(chunk_matrix)
            if progress and completed % 5000 < chunk_size:
                print(f"  extracted {completed}/{len(rel_paths)} images ({time.time() - started:.0f}s)", flush=True)
    return matrix


def build_or_load_feature_matrix(
    *,
    color_root: str | Path,
    cache_dir: str | Path,
    manifest: dict[str, Any],
    records: list[dict[str, Any]],
    config: FeatureConfig = DEFAULT_FEATURE_CONFIG,
    n_workers: int = 1,
    use_cache: bool = True,
    mmap_mode: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return the feature matrix aligned with ``records`` order, using the cache when valid."""
    binding = build_cache_binding(manifest=manifest, feature_config=config, records=records)
    if use_cache:
        cached = load_feature_cache(cache_dir, binding, mmap_mode=mmap_mode)
        if cached is not None:
            features, meta = cached
            if features.shape == (len(records), feature_dimension(config)):
                meta = dict(meta)
                meta["cache_hit"] = True
                return features, meta

    rel_paths = [record["relative_path"] for record in records]
    started = time.time()
    features = extract_feature_matrix(
        color_root, rel_paths, config, n_workers=n_workers
    )
    elapsed = time.time() - started
    meta = {
        "n_records": len(records),
        "feature_dimension": int(features.shape[1]),
        "extraction_seconds": round(elapsed, 2),
        "seconds_per_image": round(elapsed / max(1, len(records)), 5),
        "n_workers": int(n_workers),
        "cache_hit": False,
        "binding": binding,
    }
    if use_cache:
        save_feature_cache(cache_dir, binding, features, meta)
    return features, meta
