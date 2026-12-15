"""Dataset provenance/integrity tests for the acquired A1 payload."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "air_quality"
MANIFEST = DATA_DIR / "manifest.json"
RAW_DIR = DATA_DIR / "raw"

PAYLOAD_PRESENT = bool(list(RAW_DIR.rglob("PRSA_Data_*.csv")))
needs_payload = pytest.mark.skipif(
    not PAYLOAD_PRESENT or not MANIFEST.exists(),
    reason="dataset payload/manifest not present in this checkout",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@needs_payload
def test_manifest_records_expected_identity():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert manifest["project"] == "regression"
    assert manifest["dataset_id"] == 501
    assert manifest["observed_records"] == 420_768
    assert manifest["expected_records"] == 420_768
    assert len(manifest["stations"]) == 12
    assert len(manifest["columns"]) == 18
    assert manifest["verification"]["all_passed"] is True
    assert manifest["acquisition"]["original_publisher"].startswith("UCI")
    # Honest provenance: this run did not download from the official host.
    assert manifest["acquisition"]["transport"] != "direct official UCI download"
    assert manifest["acquisition"]["official_archive_byte_identity"].startswith("NOT_VERIFIED")


@needs_payload
def test_manifest_checksums_match_files_on_disk():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    files = {entry["file"]: entry for entry in manifest["files"]}
    on_disk = sorted(RAW_DIR.rglob("PRSA_Data_*.csv"))
    assert len(on_disk) == 12
    total_rows = 0
    for path in on_disk:
        entry = files[path.name]
        assert _sha256(path) == entry["sha256"], f"checksum mismatch for {path.name}"
        assert path.stat().st_size == entry["size_bytes"]
        total_rows += entry["rows"]
    assert total_rows == 420_768


@needs_payload
def test_archive_checksum_recorded_and_present():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    archive = RAW_DIR / manifest["archive"]["name"]
    assert archive.exists(), "imported archive must remain available for re-verification"
    assert _sha256(archive) == manifest["archive"]["sha256"]
    assert archive.stat().st_size == manifest["archive"]["size_bytes"]


@needs_payload
def test_raw_payload_is_not_tracked_by_git():
    """Large raw payloads must stay out of git (only manifest/README are tracked)."""
    import subprocess

    result = subprocess.run(
        ["git", "ls-files", "--", "data/air_quality"],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    tracked = [line for line in result.stdout.splitlines() if line]
    assert tracked, "manifest/README should be tracked"
    assert not any("/raw/" in line for line in tracked), tracked


# ---------------------------------------------------------------------------
# C04 — provenance, attribution and the two acquisition routes
# ---------------------------------------------------------------------------

def test_manifest_records_confirmed_license_and_attribution():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    attribution = manifest["attribution"]
    assert attribution["license"] == "CC BY 4.0"
    assert attribution["license_source"] == (
        "https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data"
    )
    assert "CONFIRMED BY CENTRAL ENGINEERING REVIEW" in attribution["license_verification"]
    assert "10.24432/C5RK5G" in attribution["dataset_citation"]
    assert attribution["license_url"].startswith("https://creativecommons.org/licenses/by/4.0")


def test_publisher_transport_and_byte_identity_are_never_conflated():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    acquisition = manifest["acquisition"]
    assert acquisition["original_publisher"].startswith("UCI Machine Learning Repository")
    assert acquisition["transport"] != acquisition["original_publisher"]
    assert acquisition["official_archive_byte_identity"].startswith("NOT_VERIFIED")
    assert "authoritative checksum" in acquisition["official_archive_byte_identity"]


def test_both_acquisition_routes_are_documented_and_hash_verified():
    script = (REPO_ROOT / "scripts" / "download_air_quality.py").read_text(encoding="utf-8")
    # Route 1: official UCI (blocked here, but implemented and evidence-logged).
    assert "Official UCI acquisition" in script
    assert "fetch_official" in script
    # Route 2: owner-supplied local archive with source url/revision recorded.
    assert "--from-local-archive" in script
    assert "--source-url" in script
    assert "--source-revision" in script
    # Both routes are hash-verified against the committed manifest.
    assert "def pinned_archive_sha256" in script
    assert "archive SHA-256 does not match the committed manifest" in script
