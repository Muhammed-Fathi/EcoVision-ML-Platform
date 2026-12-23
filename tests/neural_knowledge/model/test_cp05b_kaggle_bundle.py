"""CP05B Parts B/C (bounded): Kaggle source bundle + notebook smoke checks.

These tests build the real bundle with the shipped script and validate the
notebook statically. They do not run Kaggle or any GPU training.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from backend.config import REPO_ROOT

SCRIPT = REPO_ROOT / "scripts" / "neural_training" / "make_kaggle_source_bundle.py"
NOTEBOOK = REPO_ROOT / "notebooks" / "05_kaggle_neural_training.ipynb"

REQUIRED = (
    "src/neural_knowledge/model/cases.py",
    "src/neural_knowledge/model/runtime.py",
    "src/neural_knowledge/knowledge/reasoning.py",
    "src/neural_knowledge/knowledge/retrieval.py",
    "scripts/neural_training/train.py",
    "scripts/neural_training/tune.py",
    "scripts/neural_training/select_model.py",
    "scripts/neural_training/export_case_index.py",
    "scripts/neural_training/run_full_pipeline.py",
    "scripts/neural_training/make_kaggle_source_bundle.py",
    "scripts/neural_knowledge/select_policy.py",
    "scripts/download_plant_disease.py",
    "data/plant_disease/manifest.json",
    "results/images/split_manifest.csv",
    "models/images/metadata.json",
    "requirements-neural.txt",
)


def _build(tmp_path: Path) -> Path:
    bundle = tmp_path / "bundle"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--output-dir",
            str(bundle),
            "--source-revision",
            "cp05b-test-revision",
            "--allow-dirty",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return bundle


def test_bundle_manifest_verifies_and_excludes_forbidden_files(tmp_path):
    bundle = _build(tmp_path)
    manifest = json.loads((bundle / "bundle_manifest.json").read_text(encoding="utf-8"))
    assert manifest["source_revision"] == "cp05b-test-revision"
    paths = {entry["path"] for entry in manifest["files"]}
    assert set(REQUIRED) <= paths
    for entry in manifest["files"]:
        path = bundle / entry["path"]
        assert path.is_file(), entry["path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"], entry["path"]
        assert path.stat().st_size == entry["size_bytes"], entry["path"]
        assert not entry["path"].endswith((".pt", ".pth", ".joblib", ".pkl")), entry["path"]
        assert ".git" not in Path(entry["path"]).parts, entry["path"]


def test_bundle_code_imports_standalone(tmp_path):
    bundle = _build(tmp_path)
    env = {**os.environ, "PYTHONPATH": str(bundle)}
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from src.neural_knowledge.model.cases import export_case_index, export_validation_outputs\n"
            "from src.neural_knowledge.knowledge.reasoning import reason, verify_validation_evidence\n"
            "from scripts.neural_knowledge.select_policy import summarize\n"
            "print('bundle imports ok')",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "bundle imports ok" in result.stdout


def test_notebook_is_syntactically_valid_and_complete():
    import nbformat

    notebook = nbformat.read(str(NOTEBOOK), as_version=4)
    nbformat.validate(notebook)
    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    assert code_cells
    for cell in code_cells:
        compile(cell.source, "kaggle_notebook_cell", "exec")
    source = "\n".join(cell.source for cell in notebook.cells)
    # Predeclared CP05B targets, GPU hard stop, sealed test partition.
    assert "MIN_ACCURACY = 0.90" in source
    assert "MIN_COVERAGE = 0.50" in source
    assert "sealed" in source
    # CP05B-R1: exact owner Kaggle runtime verified, no Python 3.11 pins.
    assert "EXPECTED_PYTHON = (3, 13, 16)" in source
    assert 'EXPECTED_TORCH = "2.11.0"' in source
    assert 'EXPECTED_TORCHVISION = "0.26.0"' in source
    assert "Do NOT pip-install the Python 3.11" in source
    assert "capture_output=True" not in source  # live streaming (item 5)
    # CP05B-R1: provenance, serialization/CPU smoke, benchmark, resume.
    for needle in (
        "ECOVISION_SOURCE_REVISION",
        "forward_with_embedding",
        "export_artifacts",
        'device="cpu"',
        "runtime_budget.json",
        "images_per_second",
        "cuda:0 (single-GPU protocol",
        "_stage_valid",
        "best_state_sha256",
        "incremental_exports",
        "a6_evidence",
        "selection_done.json",
        "re-verified",
        "unrecoverable",
    ):
        assert needle in source, needle
    # Existing pipeline orchestration (no second implementation).
    for needle in (
        "bundle_manifest.json",
        "verify_data.py",
        "fetch_pretrained_weights.py",
        "train.py",
        "tune.py",
        "select_model.py",
        "export_case_index.py",
        "select_policy.py",
        "--run-kind",
        "smoke",
        "last_checkpoint.pt",
        "--resume",
        "CANDIDATE_PENDING_CENTRAL_REVIEW",
        "artifact_inventory.json",
        "a6_result_bundle.zip",
    ):
        assert needle in source, needle


def test_source_revision_comes_from_bundle_manifest_without_git(tmp_path, monkeypatch):
    """CP05B-R1 item 3: standalone bundle training never reports 'unknown'."""
    pytest.importorskip("torch")
    monkeypatch.delenv("ECOVISION_SOURCE_REVISION", raising=False)
    from src.neural_knowledge.model.training import source_revision

    (tmp_path / "bundle_manifest.json").write_text(
        json.dumps({"source_revision": "abc123rev", "file_count": 39}), encoding="utf-8"
    )
    info = source_revision(tmp_path)
    assert info["git_head"] == "abc123rev"
    assert info["provenance"] == "kaggle_source_bundle"
    assert info["bundle_file_count"] == 39

    monkeypatch.setenv("ECOVISION_SOURCE_REVISION", "envrev789")
    assert source_revision(tmp_path)["git_head"] == "envrev789"


def test_source_revision_unknown_only_without_bundle_or_git(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.delenv("ECOVISION_SOURCE_REVISION", raising=False)
    from src.neural_knowledge.model.training import source_revision

    bare = tmp_path / "bare"
    bare.mkdir()
    assert source_revision(bare)["git_head"] == "unknown"
