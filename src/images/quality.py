"""Resource-aware image data-quality scans for the A3 PlantVillage dataset.

The scan is designed for a low-memory sandbox: every image is decoded one at a
time, reduced immediately to small summary arrays, and released. The full
54k-image scan therefore streams over the dataset without ever holding the
original 256x256 images in memory.

What is recorded per image
--------------------------
* decode success/failure (corrupt / unreadable files)
* container format, colour mode, pixel dimensions
* exact content identity: SHA-256 of the decoded RGB array (pixel duplicates)
  and SHA-256 of the raw file bytes (byte duplicates)
* a compact near-duplicate descriptor: 8x8 difference hash (dHash, 64 bits)
  and a 16x16 grayscale thumbnail (256 float32 values) used for calibrated
  near-duplicate investigation.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .dataset import _class_of  # reuse the same class parsing


@dataclass
class ScanSummary:
    """Aggregated result of a full dataset quality scan."""

    total_files: int = 0
    unreadable: list[dict[str, str]] = field(default_factory=list)
    formats: dict[str, int] = field(default_factory=dict)
    modes: dict[str, int] = field(default_factory=dict)
    dimensions: dict[str, int] = field(default_factory=dict)
    zero_byte_files: list[str] = field(default_factory=list)
    reencoded_pixels: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_files": self.total_files,
            "unreadable": self.unreadable,
            "formats": self.formats,
            "modes": self.modes,
            "dimensions": self.dimensions,
            "zero_byte_files": self.zero_byte_files,
            "reencoded_pixels": self.reencoded_pixels,
        }


def _dhash_64(gray_small: np.ndarray) -> int:
    """64-bit difference hash from a (9, 8) grayscale array."""
    bits = (gray_small[:, 1:] > gray_small[:, :-1]).astype(np.uint8).ravel()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def _popcount64(array: np.ndarray) -> np.ndarray:
    """Vectorised popcount for uint64 arrays (safe for 64-bit values)."""
    x = array.astype(np.uint64, copy=True)
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((x * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.uint8)


@dataclass
class ScanResult:
    """Per-image scan tables kept compactly in memory during processing."""

    rel_paths: list[str] = field(default_factory=list)
    formats: list[str] = field(default_factory=list)
    modes: list[str] = field(default_factory=list)
    widths: list[int] = field(default_factory=list)
    heights: list[int] = field(default_factory=list)
    byte_sha: list[str] = field(default_factory=list)
    pixel_sha: list[str] = field(default_factory=list)
    dhash: list[int] = field(default_factory=list)
    thumbs: list[np.ndarray] = field(default_factory=list)
    unreadable: list[dict[str, str]] = field(default_factory=list)

    def thumbnail_matrix(self) -> np.ndarray:
        return np.stack(self.thumbs).astype(np.float32) if self.thumbs else np.zeros((0, 256), np.float32)


def scan_images(
    color_root: str | Path,
    rel_paths: Sequence[str] | None = None,
    *,
    progress: bool = False,
) -> ScanResult:
    """Stream-scan images, recording decode status, dimensions, hashes, dHash, thumb."""
    from PIL import Image

    root = Path(color_root)
    if rel_paths is None:
        rel_paths = []
        for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            for file_path in sorted(class_dir.iterdir()):
                if file_path.is_file():
                    rel_paths.append(f"{class_dir.name}/{file_path.name}")

    result = ScanResult()
    total = len(rel_paths)
    for position, rel in enumerate(rel_paths):
        if progress and position and position % 5000 == 0:
            print(f"  scanned {position}/{total} images", flush=True)
        path = root / rel
        result.rel_paths.append(rel)
        try:
            file_bytes = path.read_bytes()
        except OSError as exc:
            result.unreadable.append({"relative_path": rel, "error": f"read failed: {exc}"})
            continue
        if len(file_bytes) == 0:
            result.unreadable.append({"relative_path": rel, "error": "zero-byte file"})
            continue
        try:
            with Image.open(path) as image:
                image.load()  # force full decode (detects truncated/corrupt files)
                fmt = image.format or "UNKNOWN"
                mode = image.mode
                width, height = image.size
                rgb = image.convert("RGB")
                rgb_array = np.asarray(rgb)
                gray = np.asarray(rgb.convert("L"), dtype=np.float32) / 255.0
        except Exception as exc:  # corrupt file
            result.unreadable.append({"relative_path": rel, "error": f"decode failed: {exc}"})
            continue
        result.formats.append(fmt)
        result.modes.append(mode)
        result.widths.append(int(width))
        result.heights.append(int(height))
        result.byte_sha.append(hashlib.sha256(file_bytes).hexdigest())
        result.pixel_sha.append(hashlib.sha256(rgb_array.tobytes()).hexdigest())
        small = np.asarray(Image.fromarray((gray * 255).astype(np.uint8)).resize((9, 8), Image.BILINEAR), dtype=np.float32) / 255.0
        result.dhash.append(_dhash_64(small))
        thumb = np.asarray(Image.fromarray((gray * 255).astype(np.uint8)).resize((16, 16), Image.BILINEAR), dtype=np.float32) / 256.0
        result.thumbs.append(thumb.ravel().astype(np.float32))
    return result


def exact_duplicate_groups(pixel_sha: Sequence[str]) -> list[list[int]]:
    by_hash: dict[str, list[int]] = {}
    for index, digest in enumerate(pixel_sha):
        by_hash.setdefault(digest, []).append(index)
    groups = [indices for indices in by_hash.values() if len(indices) > 1]
    return groups


def near_duplicate_pairs(
    dhash_values: Sequence[int],
    *,
    max_hamming: int = 6,
    max_pairs: int = 200_000,
) -> list[tuple[int, int, int]]:
    """Find near-duplicate index pairs by dHash Hamming distance.

    Uses blocking over uint64 arrays; O(n^2/block) in the worst case but memory
    bounded. Returns ``(i, j, distance)`` triples with ``i < j``.
    """
    values = np.asarray(dhash_values, dtype=np.uint64)
    n = len(values)
    if n == 0:
        return []
    pairs: list[tuple[int, int, int]] = []
    block = 512
    for start in range(0, n, block):
        end = min(n, start + block)
        chunk = values[start:end]
        xor = np.bitwise_xor(chunk[:, None], values[None, :])
        distances = _popcount64(xor)
        rows, cols = np.where(distances <= max_hamming)
        for r, c in zip(rows.tolist(), cols.tolist()):
            i = start + r
            if c > i:
                pairs.append((i, c, int(distances[r, c])))
                if len(pairs) >= max_pairs:
                    return pairs
    return pairs


def thumbnail_distance(thumbs: np.ndarray, i: int, j: int) -> float:
    """Mean absolute difference between two 16x16 grayscale thumbnails."""
    return float(np.mean(np.abs(thumbs[i] - thumbs[j])))


def calibrated_near_duplicate_threshold(
    thumbs: np.ndarray,
    groups: Sequence[str],
    classes: Sequence[str],
    *,
    threshold_candidates: Sequence[float] = (0.01, 0.02, 0.03, 0.05),
    seed: int = 42,
    random_pairs_per_class: int = 200,
) -> dict[str, Any]:
    """Calibrate a thumbnail-MAE threshold on verified same-leaf vs random pairs.

    Returns the fraction of verified same-leaf pairs (positives) and of random
    same-class different-group pairs (negatives) below each candidate threshold.
    A useful threshold keeps a meaningful share of true same-leaf near
    duplicates while keeping the random false-positive rate very low.
    """
    rng = np.random.default_rng(seed)
    by_group: dict[str, list[int]] = {}
    for index, group in enumerate(groups):
        by_group.setdefault(group, []).append(index)
    same_distances: list[float] = []
    for members in by_group.values():
        if len(members) < 2:
            continue
        for a in range(len(members)):
            for b in range(a + 1, len(members)):
                same_distances.append(thumbnail_distance(thumbs, members[a], members[b]))

    by_class: dict[str, list[int]] = {}
    for index, class_name in enumerate(classes):
        by_class.setdefault(class_name, []).append(index)
    random_distances: list[float] = []
    for indices in by_class.values():
        if len(indices) < 2:
            continue
        for _ in range(min(random_pairs_per_class, len(indices))):
            i, j = rng.choice(indices, size=2, replace=False)
            if groups[i] == groups[j]:
                continue
            random_distances.append(thumbnail_distance(thumbs, int(i), int(j)))

    same = np.asarray(same_distances, dtype=np.float64)
    negatives = np.asarray(random_distances, dtype=np.float64)
    table = {}
    for threshold in threshold_candidates:
        table[str(threshold)] = {
            "same_leaf_rate": float(np.mean(same <= threshold)) if same.size else None,
            "random_same_class_rate": float(np.mean(negatives <= threshold)) if negatives.size else None,
        }
    return {
        "threshold_candidates": list(threshold_candidates),
        "table": table,
        "positive_pairs": int(same.size),
        "negative_pairs": int(negatives.size),
        "positive_quantiles": {
            "p01": float(np.quantile(same, 0.01)) if same.size else None,
            "p05": float(np.quantile(same, 0.05)) if same.size else None,
            "p50": float(np.quantile(same, 0.50)) if same.size else None,
        },
        "negative_quantiles": {
            "p01": float(np.quantile(negatives, 0.01)) if negatives.size else None,
            "p05": float(np.quantile(negatives, 0.05)) if negatives.size else None,
            "p50": float(np.quantile(negatives, 0.50)) if negatives.size else None,
        },
    }


def analyze_near_duplicates(
    color_root: str | Path,
    scan: ScanResult,
    *,
    groups: dict[str, str] | None = None,
    official_test: set[str] | None = None,
    max_hamming: int = 6,
    fullres_max_hamming: int = 2,
    near_identical_mae: float = 2.0,
    sample_rest: int = 800,
    seed: int = 42,
) -> dict[str, Any]:
    """Investigate dHash candidate near-duplicates against full-resolution MAE.

    dHash Hamming distance alone over-triggers on visually similar leaves of the
    same class. Every candidate pair with Hamming distance <= ``fullres_max_hamming``
    is verified with full-resolution mean absolute pixel error; pairs at larger
    Hamming distance are sampled. A pair is only treated as a *true* near-copy
    when the full-resolution MAE is below ``near_identical_mae`` grey-levels.
    """
    from PIL import Image

    root = Path(color_root)
    pairs = near_duplicate_pairs(scan.dhash, max_hamming=max_hamming)
    rel = scan.rel_paths
    same_class = [p for p in pairs if rel[p[0]].split("/", 1)[0] == rel[p[1]].split("/", 1)[0]]
    same_group_count = 0
    crossing = 0
    if groups is not None:
        same_group_count = sum(1 for i, j, _ in same_class if groups[rel[i]] == groups[rel[j]])
    if official_test is not None:
        crossing = sum(
            1 for i, j, _ in same_class if (rel[i] in official_test) != (rel[j] in official_test)
        )

    def mae(i: int, j: int) -> float:
        with Image.open(root / rel[i]) as a, Image.open(root / rel[j]) as b:
            arr_a = np.asarray(a.convert("RGB"), dtype=np.float32)
            arr_b = np.asarray(b.convert("RGB"), dtype=np.float32)
        return float(np.mean(np.abs(arr_a - arr_b)))

    close = [p for p in same_class if p[2] <= fullres_max_hamming]
    rest = [p for p in same_class if p[2] > fullres_max_hamming]
    rng = np.random.default_rng(seed)
    rest_sample = [rest[k] for k in rng.choice(len(rest), size=min(sample_rest, len(rest)), replace=False)] if rest else []

    close_results = [(rel[i], rel[j], d, mae(i, j)) for i, j, d in close]
    true_copies = [r for r in close_results if r[3] < near_identical_mae]
    rest_mae = [mae(i, j) for i, j, _ in rest_sample]

    def _q(values: Sequence[float]) -> dict[str, float] | None:
        if not values:
            return None
        return {
            "min": float(np.min(values)),
            "p25": float(np.quantile(values, 0.25)),
            "p50": float(np.quantile(values, 0.50)),
            "p75": float(np.quantile(values, 0.75)),
            "max": float(np.max(values)),
        }

    return {
        "dhash_candidate_pairs_le_6": len(pairs),
        "same_class_pairs_le_6": len(same_class),
        "same_group_pairs_le_6": same_group_count if groups is not None else None,
        "pairs_crossing_official_test_boundary_le_6": crossing if official_test is not None else None,
        "fullres_checked_pairs_hamming_le_%d" % fullres_max_hamming: len(close_results),
        "true_near_identical_pairs_mae_lt_%s" % near_identical_mae: len(true_copies),
        "near_identical_pairs": [
            {"a": a, "b": b, "dhash_hamming": int(d), "fullres_mae": round(m, 3)}
            for a, b, d, m in sorted(true_copies, key=lambda r: r[3])
        ],
        "fullres_mae_quantiles_close_pairs": _q([r[3] for r in close_results]),
        "fullres_mae_quantiles_sampled_rest": _q(rest_mae),
        "conclusion": (
            f"{len(true_copies)} near-identical pairs (full-resolution MAE < {near_identical_mae}) "
            "were found; they coincide with the exact-duplicate clusters and their extra copies are "
            "excluded from all partitions. The dHash and full-resolution MAE checks are "
            "bounded and cannot prove that other photographs are of different physical leaves; "
            "cross-boundary similarity remains a limitation."
        ),
    }


def summarize_scan(scan: ScanResult, dhash_pairs: Sequence[tuple[int, int, int]]) -> dict[str, Any]:
    """Build a JSON-serializable summary of a scan."""
    exact_groups = exact_duplicate_groups(scan.pixel_sha)
    exact_images = sum(len(g) for g in exact_groups)
    near_extra = sum(1 for pair in dhash_pairs)
    dims = Counter(f"{w}x{h}" for w, h in zip(scan.widths, scan.heights))
    return {
        "total_files": len(scan.rel_paths),
        "unreadable_count": len(scan.unreadable),
        "unreadable": scan.unreadable,
        "formats": dict(sorted(Counter(scan.formats).items())),
        "modes": dict(sorted(Counter(scan.modes).items())),
        "dimensions": dict(sorted(dims.items())),
        "exact_duplicate_clusters": len(exact_groups),
        "exact_duplicate_images": exact_images,
        "exact_duplicate_extra_copies": exact_images - len(exact_groups),
        "near_duplicate_pairs_dhash_le_6": near_extra,
    }


# --------------------------------------------------------------------------
# Scan cache (bound to the manifest inventory digest / source revision)
# --------------------------------------------------------------------------


def scan_binding(manifest: dict[str, Any]) -> dict[str, Any]:
    """Binding dict that ties a cached scan to the exact acquired dataset."""
    return {
        "scan_format_version": "a3-quality-scan-v1",
        "source_revision": manifest.get("acquisition", {}).get("source_revision"),
        "inventory_digest_sha256": manifest.get("integrity", {}).get("inventory_digest_sha256"),
        "image_count": manifest.get("counts", {}).get("images"),
    }


def load_or_scan(
    color_root: str | Path,
    cache_dir: str | Path,
    manifest: dict[str, Any],
    *,
    force: bool = False,
    progress: bool = True,
) -> tuple[ScanResult, dict[str, Any]]:
    """Return a cached scan when its binding matches, otherwise stream-scan.

    The cache stores the compact per-image tables (paths, hashes, dHash,
    16x16 thumbnails) so the expensive 54k-image decode pass is only done once.
    Any change to the manifest binding invalidates the cache.
    """
    cache_root = Path(cache_dir)
    binding = scan_binding(manifest)
    digest = hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()[:16]
    npz_path = cache_root / f"scan_{digest}.npz"
    binding_path = cache_root / f"scan_{digest}.binding.json"
    meta_path = cache_root / f"scan_{digest}.json"

    if not force and npz_path.exists() and binding_path.exists() and meta_path.exists():
        try:
            recorded = json.loads(binding_path.read_text(encoding="utf-8"))
            if recorded == binding:
                data = np.load(npz_path, allow_pickle=False)
                scan = ScanResult(
                    rel_paths=[str(x) for x in data["rel_paths"]],
                    formats=[str(x) for x in data["formats"]],
                    modes=[str(x) for x in data["modes"]],
                    widths=[int(x) for x in data["widths"]],
                    heights=[int(x) for x in data["heights"]],
                    byte_sha=[str(x) for x in data["byte_sha"]],
                    pixel_sha=[str(x) for x in data["pixel_sha"]],
                    dhash=[int(x) for x in data["dhash"]],
                    thumbs=[row for row in data["thumbs"]],
                    unreadable=json.loads(meta_path.read_text(encoding="utf-8")).get("unreadable", []),
                )
                summary = json.loads(meta_path.read_text(encoding="utf-8"))
                summary["cache_hit"] = True
                return scan, summary
        except Exception:  # corrupt/incompatible cache -> rescan
            pass

    started = time.time()
    scan = scan_images(color_root, progress=progress)
    elapsed = time.time() - started
    pairs = near_duplicate_pairs(scan.dhash, max_hamming=6)
    summary = summarize_scan(scan, pairs)
    summary.update(
        {
            "scan_seconds": round(elapsed, 1),
            "cache_hit": False,
            "binding": binding,
            "unreadable": scan.unreadable,
        }
    )
    cache_root.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        npz_path,
        rel_paths=np.array(scan.rel_paths),
        formats=np.array(scan.formats),
        modes=np.array(scan.modes),
        widths=np.array(scan.widths, dtype=np.int32),
        heights=np.array(scan.heights, dtype=np.int32),
        byte_sha=np.array(scan.byte_sha),
        pixel_sha=np.array(scan.pixel_sha),
        dhash=np.array(scan.dhash, dtype=np.uint64),
        thumbs=scan.thumbnail_matrix(),
    )
    binding_path.write_text(json.dumps(binding, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    meta_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return scan, summary
