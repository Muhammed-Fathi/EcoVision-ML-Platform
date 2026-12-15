"""Tests for model/dataset reporting, metric parity, 15 model families, unknown project IDs,
allowlisted figure path-traversal protection, and structured error handling.
"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from backend.config import REPO_ROOT, Settings
from backend.main import create_app


@pytest.fixture(scope="module")
def client():
    app = create_app(Settings(repo_root=REPO_ROOT))
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


def test_models_list_and_15_required_model_families(client: TestClient):
    resp = client.get("/api/v1/models")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_projects"] == 3
    assert data["total_required_model_families"] == 15
    assert data["total_evaluated_model_families"] == 15

    by_proj = {item["project"]: item for item in data["models"]}
    assert by_proj["regression"]["evaluated_model_families"] == 6
    assert by_proj["classification"]["evaluated_model_families"] == 6
    assert by_proj["images"]["evaluated_model_families"] == 3


def test_comparison_separates_baselines_and_selects_expected_winners(client: TestClient):
    reg = client.get("/api/v1/models/regression/comparison").json()
    assert len(reg["models"]) == 6
    assert reg["evaluated_model_families"] == 6
    assert reg["selected_model"] == "Random Forest"
    assert len(reg["reference_baselines"]) == 1
    assert reg["reference_baselines"][0]["is_reference_baseline"] is True
    assert reg["reference_baselines"][0]["is_persistence"] is True

    clf = client.get("/api/v1/models/classification/comparison").json()
    assert len(clf["models"]) == 6
    assert clf["evaluated_model_families"] == 6
    assert clf["selected_model"] == "HistGradientBoosting"
    assert len(clf["reference_baselines"]) == 1
    assert clf["reference_baselines"][0]["model_key"] == "majority_baseline"

    img = client.get("/api/v1/models/images/comparison").json()
    assert len(img["models"]) == 3
    assert img["evaluated_model_families"] == 3
    assert "RandomForestClassifier" in img["selected_model"]
    assert img["reference_baselines"] == []


def test_metrics_parity_and_cross_checks(client: TestClient):
    reg = client.get("/api/v1/models/regression/metrics")
    assert reg.status_code == 200
    r = reg.json()
    assert r["cross_check"]["matches_comparison_csv"] is True
    assert r["test"]["R2"] == pytest.approx(0.9529531516123045, rel=1e-9)
    assert "MAE" in r["test"] and "MSE" in r["test"] and "RMSE" in r["test"] and "R2" in r["test"]
    assert "MAE" in r["validation"] and "RMSE" in r["validation"]
    assert r["additional_populations"]["evaluation_populations"]["full_test"]["n"] == 61711
    assert r["additional_populations"]["evaluation_populations"]["matched_test"]["n"] == 61238
    assert any("202171f7" in item for item in r["limitations"])

    clf = client.get("/api/v1/models/classification/metrics")
    assert clf.status_code == 200
    c = clf.json()
    assert c["cross_check"]["matches_comparison_csv"] is True
    assert c["test"]["accuracy"] == pytest.approx(0.9469088489076556, rel=1e-9)
    for key in ("accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"):
        assert key in c["validation"]
        assert key in c["test"]

    img = client.get("/api/v1/models/images/metrics")
    assert img.status_code == 200
    i = img.json()
    assert i["cross_check"]["matches_comparison_csv"] is True
    assert i["test"]["accuracy"] == pytest.approx(0.7986472424557752, rel=1e-9)
    assert i["test"]["macro_f1"] == pytest.approx(0.7046084561133746, rel=1e-9)
    for key in ("accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"):
        assert key in i["validation"]
        assert key in i["test"]


def test_model_detail_and_schemas_expose_choices_and_qualifications(client: TestClient):
    reg_detail = client.get("/api/v1/models/regression").json()
    assert reg_detail["training_source_revision"] == "202171f7af48fa2db262b103b079ffec9bf576d6"
    assert len(reg_detail["figures"]) == 7

    reg_schema = client.get("/api/v1/models/regression/schema").json()
    assert reg_schema["extra"]["history_hours"] == 168
    assert len(reg_schema["extra"]["stations"]) == 12
    assert len(reg_schema["extra"]["engineered_feature_names"]) == 37

    clf_schema = client.get("/api/v1/models/classification/schema").json()
    user_facing = clf_schema["input_schema"]["user_facing"]
    assert len(user_facing["wilderness_area"]["choices"]) == 4
    assert len(user_facing["soil_type"]["choices"]) == 40
    assert len(user_facing["continuous_features"]) == 10

    img_schema = client.get("/api/v1/models/images/schema").json()
    assert img_schema["input_schema"]["image_size"] == [64, 64]
    assert img_schema["input_schema"]["feature_dimension"] == 1808
    assert len(img_schema["extra"]["class_names"]) == 38
    assert img_schema["extra"]["api_limits"]["max_upload_bytes"] <= 64 * 1024 * 1024
    assert "field" in img_schema["extra"]["field_limitation"].lower()


def test_datasets_reporting_and_scientific_qualifications(client: TestClient):
    ds_list = client.get("/api/v1/datasets").json()
    assert ds_list["total_datasets"] == 3

    for pid in ("regression", "classification", "images"):
        detail = client.get(f"/api/v1/datasets/{pid}")
        assert detail.status_code == 200
        d = detail.json()
        assert len(d["limitations"]) >= 4
        assert len(d["figures"]) >= 7

        quality = client.get(f"/api/v1/datasets/{pid}/quality")
        assert quality.status_code == 200
        assert quality.json()["record_count_before"] is not None

        splits = client.get(f"/api/v1/datasets/{pid}/splits")
        assert splits.status_code == 200
        assert splits.json()["random_state"] == 42

        examples = client.get(f"/api/v1/datasets/{pid}/examples")
        assert examples.status_code == 200
        assert examples.json()["count"] >= 2

    # Ensure 8.8 MB PlantVillage inventory array is NOT dumped into API response.
    img_ds = client.get("/api/v1/datasets/images")
    assert len(img_ds.content) < 100_000
    assert "inventory" not in img_ds.json()["manifest_summary"]
    assert img_ds.json()["manifest_summary"]["inventory_omitted_count"] == 54305

    # Ensure A3 ambiguous grouping candidates and incomplete leaf IDs are exposed.
    img_splits = client.get("/api/v1/datasets/images/splits").json()
    audit = img_splits["grouping_audit_summary"]
    assert audit["remaining_unverified_non_singleton_images"] == 1344
    assert len(audit["cross_class_ambiguous_candidates"]) == 2

    # Ensure A3 examples honestly note raw images are not bundled locally.
    img_ex = client.get("/api/v1/datasets/images/examples").json()
    assert all(item["image_available_locally"] is False for item in img_ex["examples"])


def test_unknown_project_identifier_returns_structured_404(client: TestClient):
    endpoints = [
        "/api/v1/models/unknown",
        "/api/v1/models/unknown/schema",
        "/api/v1/models/unknown/metrics",
        "/api/v1/models/unknown/comparison",
        "/api/v1/datasets/unknown",
        "/api/v1/datasets/unknown/quality",
        "/api/v1/datasets/unknown/splits",
        "/api/v1/datasets/unknown/examples",
        "/api/v1/datasets/unknown/figures/chart.png",
    ]
    for url in endpoints:
        resp = client.get(url)
        assert resp.status_code == 404, url
        body = resp.json()
        assert body["error"]["code"] == "UNKNOWN_PROJECT"
        assert "message" in body["error"]


def test_allowlisted_figure_serving_and_path_traversal_rejection(client: TestClient):
    # Valid allowlisted PNG serves inline image/png bytes.
    ok = client.get("/api/v1/datasets/regression/figures/01_missing_values.png")
    assert ok.status_code == 200
    assert ok.headers["content-type"].startswith("image/png")
    assert ok.content[:8] == b"\x89PNG\r\n\x1a\n"
    assert ok.headers.get("x-content-type-options") == "nosniff"

    # Non-allowlisted / traversal attempts must be blocked cleanly.
    traversal_cases = [
        "%2e%2e%2f%2e%2e%2fmodels%2fregression%2fbest_model.joblib",
        "..%5c..%5crequirements.txt",
        "subdir/01_missing_values.png",
        ".hidden.png",
        "nonexistent_figure.png",
        "data_quality.json",
    ]
    for bad in traversal_cases:
        resp = client.get(f"/api/v1/datasets/regression/figures/{bad}")
        assert resp.status_code in (400, 404), (bad, resp.status_code, resp.text)
        if resp.status_code == 400:
            assert resp.json()["error"]["code"] == "INVALID_ASSET_NAME"
        else:
            assert resp.json()["error"]["code"] in {"ASSET_NOT_FOUND", "NOT_FOUND"}


def test_symlink_escape_rejected_by_figure_resolver(tmp_path: Path):
    from backend.services.artifacts import ArtifactRegistry
    from backend.services.results import ResultsService
    from backend.schemas.common import NotFoundError

    secret = tmp_path / "secret.png"
    secret.write_bytes(b"\x89PNG\r\n\x1a\nsecret")
    fig_dir = tmp_path / "results" / "regression" / "figures"
    fig_dir.mkdir(parents=True)
    link = fig_dir / "escape.png"
    try:
        link.symlink_to(secret)
    except OSError:
        pytest.skip("Symlinks not supported on this filesystem")

    reg = ArtifactRegistry(repo_root=tmp_path, verify_hashes=False)
    svc = ResultsService(reg)
    assert svc.list_figures("regression") == []
    with pytest.raises(NotFoundError):
        svc.resolve_figure_path("regression", "escape.png")


def test_unhandled_internal_error_hides_stack_trace():
    app = create_app(Settings(repo_root=REPO_ROOT))

    @app.get("/api/v1/_test_boom")
    def boom():
        raise RuntimeError("sensitive internal detail /secret/path")

    with TestClient(app, raise_server_exceptions=False) as c:
        resp = c.get("/api/v1/_test_boom")
        assert resp.status_code == 500
        body = resp.json()
        assert body["error"]["code"] == "INTERNAL_ERROR"
        assert "Traceback" not in resp.text
        assert "/secret/path" not in resp.text
