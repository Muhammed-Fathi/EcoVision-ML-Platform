"""Regression tests for external ``--data-dir`` portability in download_forest_cover.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import download_forest_cover as dfc


def _make_sample_csv(path: Path, rows: int = 7) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for i in range(rows):
        cover_type = (i % 7) + 1
        continuous = [2800 + i * 10, 120, 14, 200, 30, 1500, 210, 220, 140, 1800]
        wilderness = [1, 0, 0, 0]
        soil = [0] * 40
        soil[i % 40] = 1
        lines.append(",".join(str(v) for v in (*continuous, *wilderness, *soil, cover_type)))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _passing_verification(sha: str = "a" * 64) -> dfc.VerificationResult:
    return dfc.VerificationResult(
        passed=True,
        checks=[{"check": "sha256", "passed": True, "detail": {"expected": sha, "actual": sha}}],
        warnings=[],
    )


def test_portable_raw_path_internal_and_external(tmp_path: Path) -> None:
    internal_dir = REPO_ROOT / "data" / "forest_cover"
    internal_raw = internal_dir / "raw" / "covtype.data"
    rel_int, scope_int = dfc._portable_raw_path(internal_raw, internal_dir)
    assert rel_int == "data/forest_cover/raw/covtype.data"
    assert scope_int == "repo_root"

    external_dir = tmp_path / "external_covertype"
    external_raw = external_dir / "raw" / "covtype.data"
    external_raw.parent.mkdir(parents=True, exist_ok=True)
    external_raw.write_text("dummy", encoding="utf-8")
    rel_ext, scope_ext = dfc._portable_raw_path(external_raw, external_dir)
    assert rel_ext == "raw/covtype.data"
    assert scope_ext == "data_dir"
    assert str(tmp_path) not in rel_ext

    # Outside both REPO_ROOT and data_dir falls back cleanly to filename only.
    detached = tmp_path / "other_place" / "covtype.data"
    detached.parent.mkdir(parents=True, exist_ok=True)
    detached.write_text("dummy", encoding="utf-8")
    rel_det, scope_det = dfc._portable_raw_path(detached, external_dir)
    assert rel_det == "covtype.data"
    assert scope_det == "filename"


def test_write_manifest_succeeds_for_external_data_dir(tmp_path: Path) -> None:
    ext_dir = tmp_path / "ext_forest_data"
    raw_path = _make_sample_csv(ext_dir / "raw" / "covtype.data", rows=7)
    sha = dfc.sha256_file(raw_path)

    manifest = dfc.write_manifest(
        ext_dir,
        _passing_verification(sha),
        {"route": "test_local"},
        [{"route": "test_local", "status": "downloaded"}],
        raw_path,
    )
    manifest_file = ext_dir / "manifest.json"
    assert manifest_file.exists()
    loaded = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert loaded["files"]["raw_data"]["path"] == "raw/covtype.data"
    assert loaded["files"]["raw_data"]["path_base"] == "data_dir"
    assert loaded["files"]["raw_data"]["sha256"] == sha
    assert str(tmp_path) not in json.dumps(loaded)
    assert loaded["actual"]["raw_records"] == 7
    assert manifest["verification"]["passed"] is True

    dfc.write_readme(ext_dir, loaded)
    assert (ext_dir / "README.md").exists()


def test_main_reuses_existing_verified_raw_file_without_redownload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ext_dir = tmp_path / "ext_reuse"
    raw_path = _make_sample_csv(ext_dir / "raw" / "covtype.data", rows=7)
    sha = dfc.sha256_file(raw_path)

    def _forbid_download(*_args, **_kwargs):
        raise AssertionError("Download route must not be invoked for existing verified raw data.")

    monkeypatch.setattr(dfc, "acquire_from_uci", _forbid_download)
    monkeypatch.setattr(dfc, "acquire_from_mirror", _forbid_download)
    monkeypatch.setattr(dfc, "verify_raw_file", lambda _p, _sha: _passing_verification(sha))

    # No manifest.json exists yet (simulating recovery after external --data-dir crash).
    rc = dfc.main(["--data-dir", str(ext_dir)])
    assert rc == 0
    manifest = json.loads((ext_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["acquired_via"]["route"] == "existing_verified_local"
    assert manifest["files"]["raw_data"]["path"] == "raw/covtype.data"
    assert manifest["files"]["raw_data"]["path_base"] == "data_dir"
    assert (ext_dir / "README.md").exists()

    # Second run hits the fast manifest-verified idempotent path (also zero downloads).
    monkeypatch.setattr(
        dfc,
        "verify_raw_file",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("Should fast-path on matching manifest.")),
    )
    rc2 = dfc.main(["--data-dir", str(ext_dir)])
    assert rc2 == 0
