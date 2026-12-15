"""Tests for liveness, readiness, artifact hash verification, missing/corrupt artifacts,
invalid metadata, cross-platform paths, and OpenAPI availability.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil

from fastapi.testclient import TestClient
import pytest

from backend.config import PROJECT_SPECS, ProjectSpec, REPO_ROOT, Settings
from backend.main import create_app
from backend.services.artifacts import ArtifactRegistry


def _make_isolated_specs(base_model_bytes: bytes = b"dummy") -> dict[str, ProjectSpec]:
    return {
        pid: ProjectSpec(
            project=spec.project,
            title=spec.title,
            phase=spec.phase,
            required_model_families=spec.required_model_families,
            model_rel_path=spec.model_rel_path,
            metadata_rel_path=spec.metadata_rel_path,
            results_rel_dir=spec.results_rel_dir,
            figures_rel_dir=spec.figures_rel_dir,
            manifest_rel_path=spec.manifest_rel_path,
            expected_artifact_sha256="0" * 64,
            expected_artifact_size_bytes=len(base_model_bytes),
            expected_selected_model_label=spec.expected_selected_model_label,
            selection_metric=spec.selection_metric,
        )
        for pid, spec in PROJECT_SPECS.items()
    }


def test_liveness_and_readiness_real_artifacts():
    app = create_app(Settings(repo_root=REPO_ROOT))
    with TestClient(app) as client:
        live = client.get("/api/v1/health/live")
        assert live.status_code == 200
        assert live.json()["status"] == "ok"
        assert live.json()["service"] == "ecovision-backend"

        ready = client.get("/api/v1/health/ready")
        assert ready.status_code == 200
        body = ready.json()
        assert body["ready"] is True
        assert body["status"] == "ready"
        assert set(body["projects"].keys()) == {"regression", "classification", "images"}
        for pid, spec in PROJECT_SPECS.items():
            proj = body["projects"][pid]
            assert proj["ready"] is True
            assert proj["sha256_match"] is True
            assert proj["size_match"] is True
            assert proj["actual_sha256"] == spec.expected_artifact_sha256
            assert proj["actual_size_bytes"] == spec.expected_artifact_size_bytes
            assert proj["metadata_valid"] is True
            assert proj["errors"] == []
            # Cross-platform POSIX relative path invariant (no backslashes or absolute paths).
            assert "\\" not in proj["artifact_path"]
            assert not proj["artifact_path"].startswith("/")


def test_liveness_independent_and_missing_artifacts_return_503(tmp_path: Path):
    app = create_app(Settings(repo_root=tmp_path))
    with TestClient(app) as client:
        live = client.get("/api/v1/health/live")
        assert live.status_code == 200
        assert live.json()["status"] == "ok"

        ready = client.get("/api/v1/health/ready")
        assert ready.status_code == 503
        body = ready.json()
        assert body["ready"] is False
        assert body["status"] == "not_ready"
        for pid in ("regression", "classification", "images"):
            assert body["projects"][pid]["status"] == "missing_artifact"
            assert body["projects"][pid]["ready"] is False

        # Prediction must fail safely with 503 (never fabricate predictions).
        clf_resp = client.post(
            "/api/v1/predict/classification",
            json={
                "Elevation": 2596,
                "Aspect": 51,
                "Slope": 3,
                "Horizontal_Distance_To_Hydrology": 258,
                "Vertical_Distance_To_Hydrology": 0,
                "Horizontal_Distance_To_Roadways": 510,
                "Hillshade_9am": 221,
                "Hillshade_Noon": 232,
                "Hillshade_3pm": 148,
                "Horizontal_Distance_To_Fire_Points": 6279,
                "Wilderness_Area": 1,
                "Soil_Type": 29,
            },
        )
        assert clf_resp.status_code == 503
        assert clf_resp.json()["error"]["code"] == "ARTIFACT_UNAVAILABLE"


def test_corrupted_artifact_detected_by_hash(tmp_path: Path):
    # Copy real metadata files, put corrupted bytes in place of model binaries.
    for pid, spec in PROJECT_SPECS.items():
        dst_model = tmp_path / Path(*spec.model_rel_path.split("/"))
        dst_meta = tmp_path / Path(*spec.metadata_rel_path.split("/"))
        dst_model.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / Path(*spec.metadata_rel_path.split("/")), dst_meta)
        dst_model.write_bytes(b"CORRUPTED_NOT_A_JOBLIB_MODEL")

    app = create_app(Settings(repo_root=tmp_path))
    with TestClient(app) as client:
        ready = client.get("/api/v1/health/ready")
        assert ready.status_code == 503
        body = ready.json()
        for pid in ("regression", "classification", "images"):
            assert body["projects"][pid]["status"] == "integrity_mismatch"
            assert body["projects"][pid]["sha256_match"] is False
            assert body["projects"][pid]["size_match"] is False

        # Prediction must refuse corrupted artifact with structured 503.
        pred = client.post(
            "/api/v1/predict/classification",
            json={
                "Elevation": 2596,
                "Aspect": 51,
                "Slope": 3,
                "Horizontal_Distance_To_Hydrology": 258,
                "Vertical_Distance_To_Hydrology": 0,
                "Horizontal_Distance_To_Roadways": 510,
                "Hillshade_9am": 221,
                "Hillshade_Noon": 232,
                "Hillshade_3pm": 148,
                "Horizontal_Distance_To_Fire_Points": 6279,
                "Wilderness_Area": 1,
                "Soil_Type": 29,
            },
        )
        assert pred.status_code == 503
        assert pred.json()["error"]["code"] == "ARTIFACT_INTEGRITY_ERROR"


def test_invalid_metadata_malformed_json_and_wrong_project(tmp_path: Path):
    spec_reg = PROJECT_SPECS["regression"]
    reg_model = tmp_path / Path(*spec_reg.model_rel_path.split("/"))
    reg_meta = tmp_path / Path(*spec_reg.metadata_rel_path.split("/"))
    reg_model.parent.mkdir(parents=True, exist_ok=True)
    reg_model.write_bytes(b"x")
    reg_meta.write_text("{not valid json", encoding="utf-8")

    spec_clf = PROJECT_SPECS["classification"]
    clf_model = tmp_path / Path(*spec_clf.model_rel_path.split("/"))
    clf_meta = tmp_path / Path(*spec_clf.metadata_rel_path.split("/"))
    clf_model.parent.mkdir(parents=True, exist_ok=True)
    clf_model.write_bytes(b"x")
    clf_meta.write_text(
        json.dumps({"project": "wrong_project", "task_type": "multiclass_classification"}),
        encoding="utf-8",
    )

    registry = ArtifactRegistry(repo_root=tmp_path, specs=_make_isolated_specs(b"x"))
    registry.initialize()
    reg_status = registry.get_status("regression")
    assert reg_status.status == "invalid_metadata"
    assert reg_status.metadata_valid is False
    assert any("not valid JSON" in err for err in reg_status.errors)

    clf_status = registry.get_status("classification")
    assert clf_status.status == "invalid_metadata"
    assert any("project mismatch" in err.lower() for err in clf_status.errors)


def test_registry_resolves_repo_root_regardless_of_cwd(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert Path.cwd() == tmp_path
    registry = ArtifactRegistry(verify_hashes=False)
    paths = registry.paths_for("regression")
    assert paths.model_path == (REPO_ROOT / "models" / "regression" / "best_model.joblib").resolve()
    assert paths.model_path.is_file()
    status = registry.get_status("regression")
    assert status.artifact_path == "models/regression/best_model.joblib"
    assert os.sep not in status.artifact_path or os.sep == "/"


def test_openapi_schema_and_docs_available(tmp_path: Path):
    # Test backend-only contract explicitly when no frontend/dist build is present.
    app = create_app(Settings(repo_root=REPO_ROOT, frontend_dist_dir=tmp_path / "missing_dist"))
    with TestClient(app) as client:
        docs = client.get("/docs")
        assert docs.status_code == 200
        assert "swagger" in docs.text.lower() or "openapi" in docs.text.lower()

        openapi = client.get("/openapi.json")
        assert openapi.status_code == 200
        schema = openapi.json()
        paths = set(schema["paths"].keys())
        expected_paths = {
            "/api/v1/health/live",
            "/api/v1/health/ready",
            "/api/v1/models",
            "/api/v1/models/{project}",
            "/api/v1/models/{project}/schema",
            "/api/v1/models/{project}/metrics",
            "/api/v1/models/{project}/comparison",
            "/api/v1/datasets",
            "/api/v1/datasets/{project}",
            "/api/v1/datasets/{project}/quality",
            "/api/v1/datasets/{project}/splits",
            "/api/v1/datasets/{project}/examples",
            "/api/v1/datasets/{project}/figures/{asset_name}",
            "/api/v1/predict/regression",
            "/api/v1/predict/classification",
            "/api/v1/predict/images",
        }
        assert expected_paths.issubset(paths)

        root = client.get("/")
        assert root.status_code == 200
        assert root.json()["openapi_url"] == "/openapi.json"
        assert root.json()["frontend_build_available"] is False
