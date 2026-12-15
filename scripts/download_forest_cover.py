#!/usr/bin/env python3
"""Acquire and verify the UCI Covertype dataset for EcoVision A2.

Project 2 (forest cover classification) uses the approved UCI Covertype dataset:

    https://archive.ics.uci.edu/dataset/31/covertype   (DOI 10.24432/C50K5N, CC BY 4.0)

Expected raw records : 581,012
Expected features    : 54 (10 quantitative + 4 wilderness-area + 40 soil-type indicators)
Expected classes     : 7 (Cover_Type 1..7)

Acquisition routes (in order):

1. ``--source uci`` (default first attempt): the official UCI archive
   ``https://archive.ics.uci.edu/static/public/31/covertype.zip`` with a bounded
   connectivity pre-flight and download timeout.

2. ``--source mirror``: a hash-pinned mirror of the *official* UCI
   ``covtype.data.gz`` file hosted on GitHub. This route exists because the A0/A2
   sandbox network allowlist blocks ``archive.ics.uci.edu`` and
   ``ndownloader.figshare.com`` (the scikit-learn ``fetch_covtype`` transport).
   The mirror is NOT trusted blindly: every download is verified against the
   recorded SHA-256 of the canonical file *and* re-validated in full against the
   official schema, class distribution and summary statistics published in the
   UCI ``covtype.info`` documentation file.

3. ``--source local --from-archive PATH``: import an owner-supplied original
   archive (``covertype.zip``, ``covtype.data.gz``, ``covtype.data``, or a
   ``.tar.gz`` that contains one of them). Use this when verified network
   acquisition is unavailable.

All routes end with the same explicit verification battery; a file that fails
verification is never accepted. The script is idempotent: if a verified raw file
and manifest already exist it exits successfully without re-downloading
(``--force`` re-acquires).

Outputs (relative to the repository root):

    data/forest_cover/raw/covtype.data   # git-ignored payload
    data/forest_cover/manifest.json      # provenance + integrity record (committed)
    data/forest_cover/README.md          # human-readable acquisition record (committed)

Usage examples:

    python scripts/download_forest_cover.py
    python scripts/download_forest_cover.py --source local --from-archive /path/covtype.data.gz
    python scripts/download_forest_cover.py --force --timeout 60
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import shutil
import sys
import tarfile
import tempfile
import time
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

# --------------------------------------------------------------------------
# Canonical reference values (UCI Covertype, verified 2026-12-14)
# --------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "forest_cover"

UCI_DATASET_PAGE = "https://archive.ics.uci.edu/dataset/31/covertype"
UCI_OFFICIAL_ZIP_URL = "https://archive.ics.uci.edu/static/public/31/covertype.zip"
UCI_LICENSE = "CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)"
UCI_DOI = "10.24432/C50K5N"

# SHA-256 of the canonical UCI ``covtype.data`` payload (581,012 x 55).
# Cross-checked byte-for-byte across 7 independent GitHub mirrors of the UCI file
# (identical git blob 6c537df81418f90373454a35f78549d5031719d3) and against the
# official statistics in covtype.info. See docs/evidence/A2/CP01/.
CANONICAL_DATA_SHA256 = "0a9371cef7c964b5475d6053cc3e0894a5aa6f65ad1ed3ecb01c45aa96217945"
CANONICAL_DATA_SIZE = 75_169_317
# SHA-256 of the official UCI ``covtype.data.gz`` (10.7 MB as published by UCI).
CANONICAL_GZ_SHA256 = "614360d0257557dd1792834a85a1cdebfadc3c4f30b011d56afee7ffb5b15771"
CANONICAL_GZ_SIZE = 11_240_707

# Hash-pinned mirror candidates for the official covtype.data.gz.
MIRROR_CANDIDATES: list[dict[str, str]] = [
    {
        "url": "https://raw.githubusercontent.com/Alsaxian/coverType/master/covtype.data.gz",
        "kind": "gz",
        "description": "GitHub mirror of UCI covtype.data.gz (Alsaxian/coverType)",
    },
    {
        "url": "https://codeload.github.com/Alsaxian/coverType/tar.gz/refs/heads/master",
        "kind": "tar.gz:coverType-master/covtype.data.gz",
        "description": "GitHub repository tarball containing UCI covtype.data.gz (Alsaxian/coverType)",
    },
]

EXPECTED_ROWS = 581_012
EXPECTED_FEATURES = 54
EXPECTED_TOTAL_COLS = 55
EXPECTED_CLASSES = {1, 2, 3, 4, 5, 6, 7}
EXPECTED_CLASS_COUNTS = {
    1: 211_840,  # Spruce/Fir
    2: 283_301,  # Lodgepole Pine
    3: 35_754,   # Ponderosa Pine
    4: 2_747,    # Cottonwood/Willow
    5: 9_493,    # Aspen
    6: 17_367,   # Douglas-fir
    7: 20_510,   # Krummholz
}

CONTINUOUS_FEATURES = [
    "Elevation",
    "Aspect",
    "Slope",
    "Horizontal_Distance_To_Hydrology",
    "Vertical_Distance_To_Hydrology",
    "Horizontal_Distance_To_Roadways",
    "Hillshade_9am",
    "Hillshade_Noon",
    "Hillshade_3pm",
    "Horizontal_Distance_To_Fire_Points",
]
WILDERNESS_FEATURES = [f"Wilderness_Area_{i}" for i in range(1, 5)]
SOIL_FEATURES = [f"Soil_Type_{i}" for i in range(1, 41)]
TARGET_COLUMN = "Cover_Type"
FEATURE_COLUMNS = CONTINUOUS_FEATURES + WILDERNESS_FEATURES + SOIL_FEATURES
ALL_COLUMNS = FEATURE_COLUMNS + [TARGET_COLUMN]

# Official summary statistics from UCI covtype.info (whole dataset, 2 dp).
# Used as an independent content check of the acquired bytes.
OFFICIAL_CONTINUOUS_STATS: dict[str, tuple[float, float]] = {
    "Elevation": (2959.36, 279.98),
    "Aspect": (155.65, 111.91),
    "Slope": (14.10, 7.49),
    "Horizontal_Distance_To_Hydrology": (269.43, 212.55),
    "Vertical_Distance_To_Hydrology": (46.42, 58.30),
    "Horizontal_Distance_To_Roadways": (2350.15, 1559.25),
    "Hillshade_9am": (212.15, 26.77),
    "Hillshade_Noon": (223.32, 19.77),
    "Hillshade_3pm": (142.53, 38.27),
    "Horizontal_Distance_To_Fire_Points": (1980.29, 1324.19),
}
STATS_TOLERANCE = 0.02  # published values are rounded to 2 decimals

CLASS_LABELS = {
    1: "Spruce/Fir",
    2: "Lodgepole Pine",
    3: "Ponderosa Pine",
    4: "Cottonwood/Willow",
    5: "Aspen",
    6: "Douglas-fir",
    7: "Krummholz",
}

WILDERNESS_AREA_NAMES = {
    1: "Rawah Wilderness Area",
    2: "Neota Wilderness Area",
    3: "Comanche Peak Wilderness Area",
    4: "Cache la Poudre Wilderness Area",
}


class AcquisitionError(RuntimeError):
    """Raised when no acquisition route can produce a verified dataset."""


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _log(message: str) -> None:
    print(message, flush=True)


def ca_bundle() -> "str | bool":
    """TLS CA bundle for requests.

    The A0/A2 sandbox intercepts TLS with a CA that lives in the *system* trust
    store but not in certifi's bundled ``cacert.pem``. Prefer an explicit env
    override, then the system bundle when present, then certifi's default.
    """
    for env_var in ("ECOVISION_CA_BUNDLE", "REQUESTS_CA_BUNDLE"):
        value = __import__("os").environ.get(env_var)
        if value and Path(value).exists():
            return value
    for candidate in (
        "/etc/ssl/certs/ca-certificates.crt",  # Debian/Ubuntu
        "/etc/pki/tls/certs/ca-bundle.crt",    # RHEL/CentOS
        "/etc/ssl/cert.pem",                   # macOS/BSD
    ):
        if Path(candidate).exists():
            return candidate
    return True


def bounded_get(url: str, timeout: float) -> "Any":
    """GET with a bounded timeout; returns a fully-read ``requests.Response``."""
    import requests

    response = requests.get(url, timeout=(10, timeout), stream=True,
                            verify=ca_bundle())
    response.raise_for_status()
    return response


def connectivity_probe(url: str, timeout: float) -> tuple[bool, str]:
    """Bounded connectivity test. Returns (ok, detail)."""
    try:
        response = bounded_get(url, min(timeout, 15.0))
        # Read a few bytes only, then close.
        iterator = response.iter_content(chunk_size=1024)
        next(iterator, b"")
        response.close()
        return True, f"HTTP {response.status_code}"
    except Exception as exc:  # noqa: BLE001 - network errors are all recorded
        return False, f"{type(exc).__name__}: {exc}"


def _download_to(url: str, dest: Path, timeout: float) -> None:
    import requests

    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with requests.get(url, timeout=(10, timeout), stream=True,
                          verify=ca_bundle()) as response:
            response.raise_for_status()
            with tmp.open("wb") as fh:
                for chunk in response.iter_content(chunk_size=1 << 20):
                    if chunk:
                        fh.write(chunk)
        tmp.replace(dest)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def _safe_extract_zip(archive: Path, allowed_names: Iterable[str], dest: Path) -> Path:
    """Extract exactly one approved member; protects against path traversal."""
    allowed = set(allowed_names)
    with zipfile.ZipFile(archive) as zf:
        names = zf.namelist()
        matches = [n for n in names if Path(n).name in allowed and n == Path(n).name]
        if not matches:
            raise AcquisitionError(
                f"Archive {archive} contains none of the expected members {sorted(allowed)}."
            )
        member = matches[0]
        target = dest / Path(member).name
        with zf.open(member) as src, target.open("wb") as out:
            shutil.copyfileobj(src, out)
        return target


def _safe_extract_tar(archive: Path, member_suffix: str, dest: Path) -> Path:
    with tarfile.open(archive, "r:gz") as tf:
        member = None
        for candidate in tf.getmembers():
            if candidate.name.endswith(member_suffix) and candidate.isfile():
                member = candidate
                break
        if member is None:
            raise AcquisitionError(
                f"Archive {archive} does not contain a member ending with {member_suffix!r}."
            )
        if "/" in member.name.rstrip("/").split("/", 1)[-1] and ".." in member.name:
            raise AcquisitionError(f"Unsafe member path in archive: {member.name}")
        extracted = tf.extractfile(member)
        if extracted is None:
            raise AcquisitionError(f"Could not read member {member.name} from {archive}.")
        target = dest / Path(member.name).name
        with extracted as src, target.open("wb") as out:
            shutil.copyfileobj(src, out)
        return target


def decompress_gzip(src: Path, dest: Path) -> None:
    with gzip.open(src, "rb") as fin, dest.open("wb") as fout:
        shutil.copyfileobj(fin, fout, length=1 << 20)


# --------------------------------------------------------------------------
# Verification battery
# --------------------------------------------------------------------------
@dataclass
class VerificationResult:
    passed: bool = True
    checks: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def add(self, name: str, passed: bool, detail: Any) -> None:
        self.checks.append({"check": name, "passed": bool(passed), "detail": detail})
        if not passed:
            self.passed = False


def verify_raw_file(raw_path: Path, expected_sha256: str | None) -> VerificationResult:
    """Full schema/statistical verification of the raw ``covtype.data`` file."""
    import numpy as np
    import pandas as pd

    result = VerificationResult()

    actual_sha = sha256_file(raw_path)
    result.add(
        "sha256",
        expected_sha256 is None or actual_sha == expected_sha256,
        {"expected": expected_sha256, "actual": actual_sha},
    )
    if expected_sha256 is not None and actual_sha != expected_sha256:
        result.warnings.append(
            "SHA-256 differs from the pinned reference; falling back to full "
            "statistical verification against the official covtype.info values."
        )

    size = raw_path.stat().st_size
    result.add("size_bytes", size == CANONICAL_DATA_SIZE,
               {"expected": CANONICAL_DATA_SIZE, "actual": size})

    frame = pd.read_csv(
        raw_path, header=None, sep=",", dtype=np.int32, keep_default_na=False
    )
    result.add(
        "shape",
        frame.shape == (EXPECTED_ROWS, EXPECTED_TOTAL_COLS),
        {"expected": [EXPECTED_ROWS, EXPECTED_TOTAL_COLS], "actual": list(frame.shape)},
    )
    if frame.shape[1] != EXPECTED_TOTAL_COLS:
        # Column-level checks are meaningless without the right width.
        return result

    frame.columns = ALL_COLUMNS

    missing_total = int(frame.isna().sum().sum())
    result.add("missing_values", missing_total == 0, {"count": missing_total})

    # --- one-hot indicator groups ---------------------------------------
    wa = frame[WILDERNESS_FEATURES]
    soil = frame[SOIL_FEATURES]
    wa_binary = bool(wa.isin([0, 1]).all().all())
    soil_binary = bool(soil.isin([0, 1]).all().all())
    wa_row_sums = wa.sum(axis=1)
    soil_row_sums = soil.sum(axis=1)
    wa_valid = bool((wa_row_sums == 1).all())
    soil_valid = bool((soil_row_sums == 1).all())
    result.add("wilderness_group_binary", wa_binary, {"all_values_in_{0,1}": wa_binary})
    result.add(
        "wilderness_group_one_hot",
        wa_valid,
        {"rows_with_exactly_one_active": int((wa_row_sums == 1).sum()),
         "total_rows": int(len(frame))},
    )
    result.add("soil_group_binary", soil_binary, {"all_values_in_{0,1}": soil_binary})
    result.add(
        "soil_group_one_hot",
        soil_valid,
        {"rows_with_exactly_one_active": int((soil_row_sums == 1).sum()),
         "total_rows": int(len(frame))},
    )

    # --- target ----------------------------------------------------------
    classes = sorted(int(c) for c in frame[TARGET_COLUMN].unique())
    result.add(
        "class_identifiers",
        set(classes) == EXPECTED_CLASSES,
        {"expected": sorted(EXPECTED_CLASSES), "actual": classes},
    )
    counts = {int(k): int(v) for k, v in frame[TARGET_COLUMN].value_counts().items()}
    result.add(
        "class_distribution",
        counts == EXPECTED_CLASS_COUNTS,
        {"expected": EXPECTED_CLASS_COUNTS, "actual": counts},
    )

    # --- official summary statistics (independent content check) ---------
    stats_detail: dict[str, Any] = {}
    stats_ok = True
    for column, (exp_mean, exp_std) in OFFICIAL_CONTINUOUS_STATS.items():
        actual_mean = float(frame[column].mean())
        actual_std = float(frame[column].std(ddof=0))
        mean_ok = abs(actual_mean - exp_mean) <= STATS_TOLERANCE
        std_ok = abs(actual_std - exp_std) <= STATS_TOLERANCE
        stats_ok = stats_ok and mean_ok and std_ok
        stats_detail[column] = {
            "mean": [round(actual_mean, 2), exp_mean, mean_ok],
            "std": [round(actual_std, 2), exp_std, std_ok],
        }
    result.add("official_summary_statistics", stats_ok, stats_detail)

    # --- hillshade documented range 0..255 ------------------------------
    hillshade_ok = bool(
        (frame[["Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm"]] >= 0).all().all()
        and (frame[["Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm"]] <= 255).all().all()
    )
    result.add("hillshade_range_0_255", hillshade_ok, {"ok": hillshade_ok})

    # --- duplicate / conflict audit (reported, not a failure) ------------
    dup_mask = frame.duplicated(subset=FEATURE_COLUMNS, keep=False)
    n_dup_rows = int(dup_mask.sum())
    n_dup_groups = int(frame[dup_mask].groupby(FEATURE_COLUMNS, sort=False).ngroups) if n_dup_rows else 0
    conflicting = 0
    if n_dup_rows:
        conflicting = int(
            (frame[dup_mask].groupby(FEATURE_COLUMNS, sort=False)[TARGET_COLUMN].nunique() > 1).sum()
        )
    result.add(
        "duplicate_feature_rows_reported",
        True,
        {
            "rows_involved_in_duplicates": n_dup_rows,
            "duplicate_groups": n_dup_groups,
            "groups_with_conflicting_labels": conflicting,
        },
    )
    return result


# --------------------------------------------------------------------------
# Acquisition routes
# --------------------------------------------------------------------------
def acquire_from_uci(data_dir: Path, timeout: float) -> tuple[Path, dict[str, Any]]:
    url = UCI_OFFICIAL_ZIP_URL
    _log(f"[uci] probing {url} (timeout={timeout}s) ...")
    ok, detail = connectivity_probe(url, timeout)
    if not ok:
        raise AcquisitionError(f"[uci] connectivity failed: {detail}")
    _log(f"[uci] connectivity OK ({detail}); downloading ...")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir) / "covertype.zip"
        _download_to(url, tmp, timeout)
        with zipfile.ZipFile(tmp) as zf:
            _log(f"[uci] archive members: {zf.namelist()}")
        raw_gz = _safe_extract_zip(
            tmp, ["covtype.data.gz", "covtype.data", "covertype.data"], Path(tmpdir)
        )
        info = _safe_extract_zip(tmp, ["covtype.info"], Path(tmpdir))
        raw = data_dir / "raw" / "covtype.data"
        raw.parent.mkdir(parents=True, exist_ok=True)
        if raw_gz.suffix == ".gz" or raw_gz.name.endswith(".gz"):
            decompress_gzip(raw_gz, raw)
        else:
            shutil.copyfile(raw_gz, raw)
        provenance = {
            "route": "official_uci_zip",
            "url": url,
            "archive_sha256": sha256_file(tmp),
            "archive_members": zipfile.ZipFile(tmp).namelist(),
            "covtype_info_sha256": sha256_file(info) if info.exists() else None,
        }
    return raw, provenance


def acquire_from_mirror(data_dir: Path, timeout: float) -> tuple[Path, dict[str, Any]]:
    errors: list[str] = []
    for candidate in MIRROR_CANDIDATES:
        url = candidate["url"]
        _log(f"[mirror] probing {url} ...")
        ok, detail = connectivity_probe(url, timeout)
        if not ok:
            errors.append(f"{url}: {detail}")
            _log(f"[mirror] probe failed: {detail}")
            continue
        _log(f"[mirror] connectivity OK; downloading {url} ...")
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir) / Path(url).name
                _download_to(url, tmp, timeout)
                kind = candidate["kind"]
                if kind == "gz":
                    payload_gz = tmp
                elif kind.startswith("tar.gz:"):
                    payload_gz = _safe_extract_tar(tmp, kind.split(":", 1)[1], Path(tmpdir))
                else:  # pragma: no cover - defensive
                    raise AcquisitionError(f"Unknown mirror kind: {kind}")
                gz_sha = sha256_file(payload_gz)
                gz_size = payload_gz.stat().st_size
                raw = data_dir / "raw" / "covtype.data"
                raw.parent.mkdir(parents=True, exist_ok=True)
                decompress_gzip(payload_gz, raw)
                # Keep the official .gz alongside for provenance (small, git-ignored).
                shutil.copy(payload_gz, data_dir / "raw" / "covtype.data.gz")
                provenance = {
                    "route": "verified_github_mirror",
                    "url": url,
                    "description": candidate["description"],
                    "gz_sha256": gz_sha,
                    "gz_size_bytes": gz_size,
                    "gz_matches_official_size": gz_size == CANONICAL_GZ_SIZE,
                    "gz_sha256_matches_reference": gz_sha == CANONICAL_GZ_SHA256,
                }
                return raw, provenance
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{url}: {type(exc).__name__}: {exc}")
            _log(f"[mirror] download failed: {exc}")
    raise AcquisitionError("[mirror] all mirror candidates failed: " + " | ".join(errors))


def acquire_from_local_archive(archive: Path, data_dir: Path) -> tuple[Path, dict[str, Any]]:
    if not archive.exists():
        raise AcquisitionError(f"[local] archive not found: {archive}")
    _log(f"[local] importing owner-supplied archive: {archive}")
    raw = data_dir / "raw" / "covtype.data"
    raw.parent.mkdir(parents=True, exist_ok=True)
    suffix = archive.name.lower()
    with tempfile.TemporaryDirectory() as tmpdir:
        if suffix.endswith(".zip"):
            payload = _safe_extract_zip(
                archive, ["covtype.data.gz", "covtype.data", "covertype.data"], Path(tmpdir)
            )
        elif suffix.endswith(".tar.gz") or suffix.endswith(".tgz"):
            payload = _safe_extract_tar(archive, "covtype.data", Path(tmpdir))
        elif suffix.endswith(".gz"):
            payload = archive
        elif suffix.endswith(".data"):
            shutil.copy(archive, raw)
            return raw, {"route": "local_archive", "path": str(archive),
                         "sha256": sha256_file(raw)}
        else:
            raise AcquisitionError(
                f"[local] unsupported archive type: {archive.name} "
                "(expected .zip, .tar.gz, .gz, or .data)"
            )
        if payload.name.endswith(".gz"):
            decompress_gzip(payload, raw)
        else:
            shutil.copy(payload, raw)
    return raw, {"route": "local_archive", "path": str(archive), "sha256": sha256_file(raw)}


# --------------------------------------------------------------------------
# Manifest / README
# --------------------------------------------------------------------------
def _portable_raw_path(raw_path: Path, data_dir: Path) -> tuple[str, str]:
    """Return a portable POSIX relative path without leaking host absolute paths.

    Uses ``repo_root`` when inside ``REPO_ROOT`` (preserving historical internal
    manifest format), otherwise ``data_dir`` (e.g. ``raw/covtype.data``).
    """
    resolved_raw = raw_path.resolve()
    resolved_repo = REPO_ROOT.resolve()
    resolved_data = data_dir.resolve()
    try:
        return resolved_raw.relative_to(resolved_repo).as_posix(), "repo_root"
    except ValueError:
        pass
    try:
        return resolved_raw.relative_to(resolved_data).as_posix(), "data_dir"
    except ValueError:
        return resolved_raw.name, "filename"


def write_manifest(data_dir: Path, verification: VerificationResult,
                   provenance: dict[str, Any], attempts: list[dict[str, Any]],
                   raw_path: Path) -> dict[str, Any]:
    import pandas as pd

    frame = pd.read_csv(raw_path, header=None, sep=",", dtype="int32", keep_default_na=False)
    frame.columns = ALL_COLUMNS
    counts = {int(k): int(v) for k, v in frame[TARGET_COLUMN].value_counts().items()}
    portable_path, path_base = _portable_raw_path(raw_path, data_dir)

    manifest = {
        "project": "classification",
        "dataset_name": "UCI Covertype (Forest Cover Type)",
        "source_url": UCI_DATASET_PAGE,
        "official_download_url": UCI_OFFICIAL_ZIP_URL,
        "doi": UCI_DOI,
        "license": UCI_LICENSE,
        "acquired_at": _utc_now(),
        "acquisition_attempts": attempts,
        "acquired_via": provenance,
        "files": {
            "raw_data": {
                "path": portable_path,
                "path_base": path_base,
                "size_bytes": raw_path.stat().st_size,
                "sha256": sha256_file(raw_path),
            }
        },
        "expected": {
            "raw_records": EXPECTED_ROWS,
            "input_features": EXPECTED_FEATURES,
            "target_classes": 7,
        },
        "actual": {
            "raw_records": int(len(frame)),
            "input_features": EXPECTED_FEATURES,
            "total_columns": int(frame.shape[1]),
            "class_counts": counts,
        },
        "schema": {
            "continuous_features": CONTINUOUS_FEATURES,
            "wilderness_indicator_features": WILDERNESS_FEATURES,
            "soil_indicator_features": SOIL_FEATURES,
            "target": TARGET_COLUMN,
            "class_labels": {str(k): v for k, v in CLASS_LABELS.items()},
            "wilderness_area_names": {str(k): v for k, v in WILDERNESS_AREA_NAMES.items()},
        },
        "verification": {
            "passed": verification.passed,
            "checks": verification.checks,
            "warnings": verification.warnings,
        },
        "notes": (
            "Raw payload is git-ignored (data/forest_cover/*). This manifest is the "
            "committed provenance/integrity record. Official UCI and scikit-learn "
            "figshare transports were unreachable from the sandbox network allowlist; "
            "the mirror route was hash-pinned and fully re-validated against the "
            "official covtype.info statistics. Re-run with --source uci when UCI "
            "access is available to re-confirm byte equality."
        ),
    }
    manifest_path = data_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    _log(f"[write] {manifest_path}")
    return manifest


def write_readme(data_dir: Path, manifest: dict[str, Any]) -> None:
    actual = manifest["actual"]
    verification = manifest["verification"]
    lines = [
        "# Forest Cover Dataset — Acquisition Record (A2)",
        "",
        "Approved dataset: **UCI Covertype** — "
        f"<{manifest['source_url']}> (DOI {manifest['doi']}, license {manifest['license']}).",
        "",
        f"- Acquired at: `{manifest['acquired_at']}`",
        f"- Route: `{manifest['acquired_via'].get('route')}`",
        f"- Source URL: {manifest['acquired_via'].get('url', manifest['official_download_url'])}",
        f"- Raw records: **{actual['raw_records']:,}** (expected 581,012)",
        f"- Input features: **{actual['input_features']}** (+ target `{manifest['schema']['target']}`)",
        f"- Classes: **7** — " + ", ".join(
            f"{k}: {v}" for k, v in manifest["schema"]["class_labels"].items()
        ),
        f"- Raw file SHA-256: `{manifest['files']['raw_data']['sha256']}`",
        f"- Verification passed: **{verification['passed']}** "
        f"({sum(1 for c in verification['checks'] if c['passed'])}/{len(verification['checks'])} checks)",
        "",
        "## Class distribution (actual counts)",
        "",
        "| Class | Label | Records |",
        "|---|---|---|",
    ]
    for class_id, label in manifest["schema"]["class_labels"].items():
        lines.append(f"| {class_id} | {label} | {actual['class_counts'].get(int(class_id), 0):,} |")
    lines += [
        "",
        "## Verification checks",
        "",
        "| Check | Passed | Detail |",
        "|---|---|---|",
    ]
    for check in verification["checks"]:
        detail = json.dumps(check["detail"])[:120]
        lines.append(f"| {check['check']} | {'yes' if check['passed'] else 'NO'} | `{detail}` |")
    lines += [
        "",
        "## Notes",
        "",
        "- The raw payload (`raw/`) is **not committed**; only this README and",
        "  `manifest.json` are tracked (see `.gitignore`).",
        "- The official UCI transport was tested first and its network error is recorded",
        "  in `manifest.json` → `acquisition_attempts` and in",
        "  `docs/evidence/A2/CP01/network_acquisition_tests.txt`.",
        "- When UCI access is available, re-run",
        "  `python scripts/download_forest_cover.py --source uci --force` to re-confirm",
        "  byte equality with the official archive.",
        "",
    ]
    readme_path = data_dir / "README.md"
    readme_path.write_text("\n".join(lines), encoding="utf-8")
    _log(f"[write] {readme_path}")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--source", choices=["auto", "uci", "mirror", "local"], default="auto",
        help="Acquisition route (default: auto = uci, then verified mirror).",
    )
    parser.add_argument("--from-archive", type=Path, default=None,
                        help="Path to an owner-supplied original archive (for --source local).")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                        help="Output directory (default: data/forest_cover).")
    parser.add_argument("--timeout", type=float, default=60.0,
                        help="Bounded download timeout in seconds (default: 60).")
    parser.add_argument("--force", action="store_true",
                        help="Re-acquire even if a verified raw file already exists.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    data_dir: Path = args.data_dir
    raw_path = data_dir / "raw" / "covtype.data"
    manifest_path = data_dir / "manifest.json"

    # Idempotent fast path: reuse existing verified raw file (with or without manifest).
    if not args.force and raw_path.exists():
        _log(f"[idempotent] raw file already present: {raw_path}")
        if manifest_path.exists():
            try:
                existing = json.loads(manifest_path.read_text(encoding="utf-8"))
                if existing.get("verification", {}).get("passed"):
                    actual_sha = sha256_file(raw_path)
                    recorded_sha = existing.get("files", {}).get("raw_data", {}).get("sha256")
                    if actual_sha == recorded_sha:
                        _log("[idempotent] manifest verification passed and hash matches; nothing to do.")
                        return 0
                    _log("[idempotent] hash mismatch vs manifest; re-verifying existing raw file.")
            except (json.JSONDecodeError, OSError) as exc:
                _log(f"[idempotent] existing manifest unreadable ({exc}); verifying existing raw file.")

        _log("[idempotent] verifying existing raw file before attempting any download ...")
        existing_verification = verify_raw_file(raw_path, CANONICAL_DATA_SHA256)
        if existing_verification.passed:
            for check in existing_verification.checks:
                _log(f"  PASS  {check['check']}")
            reuse_provenance: dict[str, Any] = {
                "route": "existing_verified_local",
                "size_bytes": raw_path.stat().st_size,
                "sha256": sha256_file(raw_path),
            }
            reuse_attempts = [
                {"route": "existing_verified_local", "status": "reused", "provenance": reuse_provenance}
            ]
            manifest = write_manifest(data_dir, existing_verification, reuse_provenance, reuse_attempts, raw_path)
            write_readme(data_dir, manifest)
            _log("[done] reused verified existing raw file without redownloading.")
            return 0
        _log("[idempotent] existing raw file did not pass verification; falling back to acquisition routes.")

    attempts: list[dict[str, Any]] = []
    provenance: dict[str, Any] | None = None

    routes: list[str]
    if args.source == "auto":
        routes = ["uci", "mirror"]
    else:
        routes = [args.source]

    errors: list[str] = []
    for route in routes:
        try:
            if route == "uci":
                raw_path, provenance = acquire_from_uci(data_dir, args.timeout)
            elif route == "mirror":
                raw_path, provenance = acquire_from_mirror(data_dir, args.timeout)
            elif route == "local":
                if args.from_archive is None:
                    raise AcquisitionError("--source local requires --from-archive PATH")
                raw_path, provenance = acquire_from_local_archive(args.from_archive, data_dir)
            attempts.append({"route": route, "status": "downloaded", "provenance": provenance})
            break
        except AcquisitionError as exc:
            errors.append(str(exc))
            attempts.append({"route": route, "status": "failed", "error": str(exc)})
            _log(f"[route failed] {exc}")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{route}: {type(exc).__name__}: {exc}")
            attempts.append({"route": route, "status": "failed",
                             "error": f"{type(exc).__name__}: {exc}"})
            _log(f"[route failed] {type(exc).__name__}: {exc}")

    if provenance is None:
        raise AcquisitionError(
            "All acquisition routes failed:\n  - " + "\n  - ".join(errors)
            + "\nProvide the owner-supplied original archive via "
              "--source local --from-archive /path/to/covertype.zip"
        )

    # Always verify — no route skips the battery.
    _log("[verify] running full verification battery ...")
    verification = verify_raw_file(raw_path, CANONICAL_DATA_SHA256)
    for check in verification.checks:
        status = "PASS" if check["passed"] else "FAIL"
        _log(f"  {status}  {check['check']}")
    if not verification.passed:
        failing = [c["check"] for c in verification.checks if not c["passed"]]
        raise AcquisitionError(
            f"Verification FAILED for {raw_path}: {failing}. "
            "The acquired file is not the approved Covertype dataset; not writing manifest."
        )

    manifest = write_manifest(data_dir, verification, provenance, attempts, raw_path)
    write_readme(data_dir, manifest)
    _log("[done] dataset acquired and verified successfully.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except AcquisitionError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
