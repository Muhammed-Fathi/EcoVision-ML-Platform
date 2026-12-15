"""Portable SHA-256-verified sample image resolver for A3 backend integration tests.

Resolution order (cross-platform, pathlib-based; no hardcoded OS-specific /tmp paths):
1. Locally acquired PlantVillage dataset under:
   ``<repo_root>/data/plant_disease/plantvillage/raw/color/<relative_path>``
2. Explicit environment directory ``ECOVISION_VERIFIED_IMAGE_SAMPLE_DIR``
   (checks ``<dir>/<relative_path>`` first, then ``<dir>/<filename>``).
3. Local gitignored verified-sample cache populated by ``scripts/fetch_verified_image_samples.py``:
   ``<repo_root>/data/plant_disease/verified_samples/<relative_path>``

Every candidate file is SHA-256-verified against the pinned digest before use.
Set ``ECOVISION_REQUIRE_IMAGE_FIXTURES=1`` for mandatory qualification mode so
missing or corrupted samples fail loudly instead of skipping.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PARITY_REFERENCE_PATH = REPO_ROOT / "docs" / "evidence" / "A4" / "CP01" / "direct_inference_parity.json"
DEFAULT_DATASET_COLOR_DIR = REPO_ROOT / "data" / "plant_disease" / "plantvillage" / "raw" / "color"
DEFAULT_VERIFIED_CACHE_DIR = REPO_ROOT / "data" / "plant_disease" / "verified_samples"
PINNED_DATASET_REVISION = "7f7ecc7e1eaca78107e3affe7cb5abd9427e139a"
PINNED_GITHUB_REPO = "spMohanty/PlantVillage-Dataset"


@dataclass(frozen=True)
class VerifiedSampleSpec:
    sample_id: str
    relative_path: str
    expected_sha256: str
    expected_size_bytes: int | None = None


@dataclass(frozen=True)
class ResolvedSample:
    spec: VerifiedSampleSpec
    path: Path
    source: str
    actual_sha256: str


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_pinned_sample_specs() -> list[VerifiedSampleSpec]:
    """Load exact relative dataset paths and SHA-256 digests from A4-CP01 parity evidence."""
    if PARITY_REFERENCE_PATH.is_file():
        data = json.loads(PARITY_REFERENCE_PATH.read_text(encoding="utf-8"))
        specs: list[VerifiedSampleSpec] = []
        for idx, key in enumerate(("images_sample_1", "images_sample_2"), start=1):
            entry = data.get(key)
            if isinstance(entry, dict) and entry.get("dataset_relative_path") and entry.get("sha256_verified_against_manifest"):
                specs.append(
                    VerifiedSampleSpec(
                        sample_id=f"sample_{idx}",
                        relative_path=str(entry["dataset_relative_path"]),
                        expected_sha256=str(entry["sha256_verified_against_manifest"]),
                        expected_size_bytes=12286 if idx == 1 else 16390,
                    )
                )
        if len(specs) == 2:
            return specs

    # Explicit fallback constants matching A4-CP01 published direct_inference_parity.json.
    return [
        VerifiedSampleSpec(
            sample_id="sample_1",
            relative_path="Apple___Apple_scab/03eccb1a-0368-4ac7-9f48-7546037b775a___FREC_Scab 3334.JPG",
            expected_sha256="56062f3b489873d48b772df7b6bd893aeaee75db9f73c0cfdcdaed8fa2c28e09",
            expected_size_bytes=12286,
        ),
        VerifiedSampleSpec(
            sample_id="sample_2",
            relative_path="Apple___Apple_scab/0395b847-2c73-4674-826f-33a6afb5b4fe___FREC_Scab 3287.JPG",
            expected_sha256="a671f0e6e8195847c34e26cdde6ae579a04a70d06e804ba0513173dc8f7743b8",
            expected_size_bytes=16390,
        ),
    ]


def require_fixtures_mode() -> bool:
    return os.getenv("ECOVISION_REQUIRE_IMAGE_FIXTURES", "").strip().lower() in {"1", "true", "yes"}


def resolve_verified_sample(
    spec: VerifiedSampleSpec,
    *,
    repo_root: Path | None = None,
    env_dir: str | Path | None = None,
) -> tuple[ResolvedSample | None, list[str]]:
    """Locate and SHA-256-verify one pinned PlantVillage sample across portable locations."""
    root = (repo_root or REPO_ROOT).resolve()
    rel_parts = Path(*spec.relative_path.split("/"))
    filename = rel_parts.name

    candidates: list[tuple[str, Path]] = [
        ("dataset_raw_color", root / "data" / "plant_disease" / "plantvillage" / "raw" / "color" / rel_parts),
    ]
    configured_dir = env_dir if env_dir is not None else os.getenv("ECOVISION_VERIFIED_IMAGE_SAMPLE_DIR")
    if configured_dir and str(configured_dir).strip():
        base = Path(str(configured_dir).strip())
        candidates.append(("env_dir_relative", base / rel_parts))
        candidates.append(("env_dir_flat", base / filename))
    candidates.append(("verified_samples_cache", root / "data" / "plant_disease" / "verified_samples" / rel_parts))

    issues: list[str] = []
    for source, candidate in candidates:
        if not candidate.is_file():
            continue
        actual_sha = _sha256_file(candidate)
        if actual_sha != spec.expected_sha256:
            issues.append(
                f"{source} candidate {candidate} failed SHA-256 check "
                f"(expected {spec.expected_sha256}, got {actual_sha})"
            )
            continue
        if spec.expected_size_bytes is not None and candidate.stat().st_size != spec.expected_size_bytes:
            issues.append(
                f"{source} candidate {candidate} failed size check "
                f"(expected {spec.expected_size_bytes} B, got {candidate.stat().st_size} B)"
            )
            continue
        return ResolvedSample(spec=spec, path=candidate, source=source, actual_sha256=actual_sha), issues

    return None, issues
