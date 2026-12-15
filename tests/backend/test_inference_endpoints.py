"""Integration and negative tests for real inference endpoints and direct-inference parity."""

from __future__ import annotations

import copy
import io
import json
from pathlib import Path

from fastapi.testclient import TestClient
import joblib
import numpy as np
from PIL import Image
import pytest
from sklearn.svm import LinearSVC

from backend.config import REPO_ROOT, Settings
from backend.main import create_app
from src.classification import inference as clf_inference
from src.images import inference as img_inference
from src.regression import inference as reg_inference
from tests.backend.image_fixtures import (
    load_pinned_sample_specs,
    require_fixtures_mode,
    resolve_verified_sample,
)


def _get_verified_sample_or_skip_or_fail(index: int):
    specs = load_pinned_sample_specs()
    spec = specs[index]
    resolved, issues = resolve_verified_sample(spec)
    if resolved is not None:
        return resolved
    detail = "; ".join(issues) if issues else "file not present in any portable lookup directory"
    msg = (
        f"Verified PlantVillage {spec.sample_id} ({spec.relative_path}, sha256={spec.expected_sha256}) "
        f"unavailable ({detail}). Acquire with: python scripts/fetch_verified_image_samples.py "
        f"or set ECOVISION_VERIFIED_IMAGE_SAMPLE_DIR."
    )
    if require_fixtures_mode():
        pytest.fail(msg)
    pytest.skip(msg)


@pytest.fixture(scope="module")
def client():
    app = create_app(Settings(repo_root=REPO_ROOT))
    with TestClient(app) as c:
        yield c


def _load_reg_demo() -> dict:
    demos = json.loads((REPO_ROOT / "results/regression/demo_inputs.json").read_text(encoding="utf-8"))
    return demos[0]


def _load_clf_demo() -> dict:
    meta = json.loads((REPO_ROOT / "models/classification/metadata.json").read_text(encoding="utf-8"))
    return meta["input_schema"]["user_facing"]["examples"][0]


def test_real_regression_prediction_and_direct_parity(client: TestClient):
    demo = _load_reg_demo()
    direct = reg_inference.predict(demo)

    resp = client.post("/api/v1/predict/regression", json=demo)
    assert resp.status_code == 200
    body = resp.json()
    assert body["project"] == "regression"
    assert body["model_name"] == direct["model_name"]
    assert body["station"] == demo["station"]
    assert body["issuance_timestamp"] == demo["timestamp"]
    assert body["forecast_timestamp"] == "2015-06-01 13:00:00"
    assert body["timezone"] == "Asia/Shanghai (UTC+8)"
    assert body["horizon_hours"] == 1
    assert body["units"] == "ug/m^3"
    assert body["history_hours_used"] == 168
    assert body["n"] == 1
    assert body["prediction"] == pytest.approx(direct["predictions"][0], rel=1e-12, abs=1e-9)
    assert body["elapsed_ms"] >= 0.0

    # Timezone-aware ISO-8601 input converts to Beijing UTC+8 (04:00Z == 12:00+08:00).
    tz_demo = copy.deepcopy(demo)
    tz_demo["timestamp"] = "2015-06-01T04:00:00+00:00"
    tz_resp = client.post("/api/v1/predict/regression", json=tz_demo)
    assert tz_resp.status_code == 200
    assert tz_resp.json()["issuance_timestamp"] == "2015-06-01 12:00:00"
    assert tz_resp.json()["forecast_timestamp"] == "2015-06-01 13:00:00"
    assert tz_resp.json()["prediction"] == pytest.approx(direct["predictions"][0], rel=1e-12, abs=1e-9)


def test_invalid_regression_inputs_rejected_with_422(client: TestClient):
    base = _load_reg_demo()

    # 1. Too short history
    short = copy.deepcopy(base)
    short["history"] = short["history"][:-1]
    r = client.post("/api/v1/predict/regression", json=short)
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "VALIDATION_ERROR"

    # 2. Non-consecutive gap in history
    gap = copy.deepcopy(base)
    gap["history"][10]["timestamp"] = gap["history"][9]["timestamp"]
    r = client.post("/api/v1/predict/regression", json=gap)
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "INVALID_INPUT"

    # 3. Future observation in history
    future = copy.deepcopy(base)
    future["history"][-1]["timestamp"] = "2015-06-01 13:00:00"
    r = client.post("/api/v1/predict/regression", json=future)
    assert r.status_code == 422

    # 4. Unknown station
    bad_station = copy.deepcopy(base)
    bad_station["station"] = "Atlantis"
    assert client.post("/api/v1/predict/regression", json=bad_station).status_code == 422

    # 5. Invalid wind direction
    bad_wd = copy.deepcopy(base)
    bad_wd["wd"] = "NORTHWEST"
    assert client.post("/api/v1/predict/regression", json=bad_wd).status_code == 422

    # 6. Off-hour issuance timestamp
    off_hour = copy.deepcopy(base)
    off_hour["timestamp"] = "2015-06-01 12:30:00"
    assert client.post("/api/v1/predict/regression", json=off_hour).status_code == 422

    # 7. Boolean rejected where numeric measurement is required
    bool_val = copy.deepcopy(base)
    bool_val["pm25"] = True
    assert client.post("/api/v1/predict/regression", json=bool_val).status_code == 422


def test_real_classification_prediction_and_direct_parity(client: TestClient):
    demo = _load_clf_demo()
    direct = clf_inference.predict(demo)

    resp = client.post("/api/v1/predict/classification", json=demo)
    assert resp.status_code == 200
    body = resp.json()
    assert body["project"] == "classification"
    assert body["model_name"] == direct["model_name"]
    assert body["predicted_label"] == direct["predictions"][0]
    assert body["predictions"] == direct["predictions"]
    assert isinstance(body["predicted_class_id"], int)
    assert 1 <= body["predicted_class_id"] <= 7
    assert body["n"] == 1

    # Genuine probabilities check.
    probs = body["probabilities"]
    assert isinstance(probs, dict) and len(probs) == 7
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-6)
    for k, v in probs.items():
        assert 0.0 <= v <= 1.0
        assert v == pytest.approx(direct["probabilities"][0][k], rel=1e-12, abs=1e-12)
    assert "not calibrated certainty" in body["probabilities_note"].lower()
    assert body["validation"]["encoded_feature_count"] == 54

    # Named wilderness area produces identical prediction.
    named = copy.deepcopy(demo)
    named["Wilderness_Area"] = "Rawah Wilderness Area"
    named_resp = client.post("/api/v1/predict/classification", json=named)
    assert named_resp.status_code == 200
    assert named_resp.json()["predicted_label"] == body["predicted_label"]


def test_invalid_classification_inputs_rejected_with_422(client: TestClient):
    base = _load_clf_demo()

    bad_wa_id = copy.deepcopy(base)
    bad_wa_id["Wilderness_Area"] = 99
    assert client.post("/api/v1/predict/classification", json=bad_wa_id).status_code == 422

    bad_wa_name = copy.deepcopy(base)
    bad_wa_name["Wilderness_Area"] = "Unknown Wilderness"
    assert client.post("/api/v1/predict/classification", json=bad_wa_name).status_code == 422

    bad_soil_id = copy.deepcopy(base)
    bad_soil_id["Soil_Type"] = 41
    assert client.post("/api/v1/predict/classification", json=bad_soil_id).status_code == 422

    bad_bool = copy.deepcopy(base)
    bad_bool["Wilderness_Area"] = True
    assert client.post("/api/v1/predict/classification", json=bad_bool).status_code == 422

    out_of_range = copy.deepcopy(base)
    out_of_range["Elevation"] = 9000
    r = client.post("/api/v1/predict/classification", json=out_of_range)
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "INVALID_INPUT"


def test_real_image_prediction_and_direct_parity(client: TestClient):
    sample_1 = _get_verified_sample_or_skip_or_fail(0)
    raw_bytes = sample_1.path.read_bytes()
    direct = img_inference.predict(raw_bytes)
    direct_pred = direct["predictions"][0]

    resp = client.post(
        "/api/v1/predict/images",
        files={"file": (sample_1.path.name, raw_bytes, "image/jpeg")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["project"] == "images"
    assert body["model_name"] == direct["model_name"]
    assert body["n"] == 1
    pred = body["prediction"]
    assert pred["class_id"] == direct_pred["class_id"]
    assert pred["class_name"] == direct_pred["class_name"]
    assert pred["label"] == direct_pred["label"]
    assert pred["plant"] == direct_pred["plant"]
    assert pred["disease"] == direct_pred["disease"]
    assert pred["is_healthy"] == direct_pred["is_healthy"]
    assert pred["confidence"] == pytest.approx(direct_pred["confidence"], rel=1e-12, abs=1e-12)
    assert body["preprocessing"] == {
        "image_size": [64, 64],
        "color_mode": "RGB",
        "feature_extraction": "hog_color_texture",
        "feature_dimension": 1808,
    }
    assert "laboratory" in body["field_limitation"].lower()
    assert "not independently validated" in body["field_limitation"].lower()
    assert "not calibrated certainty" in body["confidence_note"].lower()

    # Cross-check against committed demo_examples.json reference prediction.
    demo_meta = json.loads((REPO_ROOT / "results/images/demo_examples.json").read_text(encoding="utf-8"))
    ref_0 = demo_meta["examples"][0]
    assert pred["class_name"] == ref_0["class_name"]
    assert pred["confidence"] == pytest.approx(ref_0["confidence"], rel=1e-9, abs=1e-9)

    sample_2 = _get_verified_sample_or_skip_or_fail(1)
    raw_bytes_2 = sample_2.path.read_bytes()
    resp_2 = client.post(
        "/api/v1/predict/images",
        files={"file": (sample_2.path.name, raw_bytes_2, "image/jpeg")},
    )
    assert resp_2.status_code == 200
    ref_1 = demo_meta["examples"][1]
    assert resp_2.json()["prediction"]["class_name"] == ref_1["class_name"]
    assert resp_2.json()["prediction"]["confidence"] == pytest.approx(
        ref_1["confidence"], rel=1e-9, abs=1e-9
    )


def test_portable_sample_resolver_rejects_wrong_sha256(tmp_path: Path):
    spec = load_pinned_sample_specs()[0]
    bad_file = tmp_path / Path(*spec.relative_path.split("/"))
    bad_file.parent.mkdir(parents=True)
    bad_file.write_bytes(b"corrupted image bytes")
    resolved, issues = resolve_verified_sample(spec, repo_root=tmp_path, env_dir=tmp_path)
    assert resolved is None
    assert any("failed SHA-256 check" in item for item in issues)


def test_image_rejections_corrupt_empty_unsupported_oversized_and_pixels(client: TestClient):
    # Empty upload
    r_empty = client.post(
        "/api/v1/predict/images",
        files={"file": ("empty.jpg", b"", "image/jpeg")},
    )
    assert r_empty.status_code == 422
    assert r_empty.json()["error"]["code"] == "EMPTY_UPLOAD"

    # Corrupt bytes
    r_corrupt = client.post(
        "/api/v1/predict/images",
        files={"file": ("corrupt.jpg", b"not-a-real-image-payload", "image/jpeg")},
    )
    assert r_corrupt.status_code == 422
    assert r_corrupt.json()["error"]["code"] == "CORRUPT_IMAGE"

    # Unsupported MIME type
    r_mime = client.post(
        "/api/v1/predict/images",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
    )
    assert r_mime.status_code == 415
    assert r_mime.json()["error"]["code"] == "UNSUPPORTED_MEDIA_TYPE"

    # Unsupported image format (GIF disguised as octet-stream)
    gif_buf = io.BytesIO()
    Image.new("RGB", (8, 8), color=(0, 128, 0)).save(gif_buf, format="GIF")
    r_gif = client.post(
        "/api/v1/predict/images",
        files={"file": ("leaf.gif", gif_buf.getvalue(), "application/octet-stream")},
    )
    assert r_gif.status_code == 415
    assert r_gif.json()["error"]["code"] == "UNSUPPORTED_MEDIA_TYPE"

    # Reject JSON payload attempting to supply a server-side file path.
    r_json = client.post("/api/v1/predict/images", json={"path": "/etc/passwd"})
    assert r_json.status_code in (415, 422)

    # Oversized upload rejected via chunked read guard (413) with small app limit.
    tiny_app = create_app(Settings(repo_root=REPO_ROOT, max_image_upload_bytes=1024, verify_hashes_on_startup=False))
    with TestClient(tiny_app) as tiny_client:
        big_buf = io.BytesIO()
        Image.fromarray(np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)).save(big_buf, format="PNG")
        assert len(big_buf.getvalue()) > 1024
        r_big = tiny_client.post(
            "/api/v1/predict/images",
            files={"file": ("big.png", big_buf.getvalue(), "image/png")},
        )
        assert r_big.status_code == 413
        assert r_big.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"

        # Content-Length middleware rejects oversized requests before multipart parsing.
        r_cl = tiny_client.post(
            "/api/v1/predict/images",
            content=b"x",
            headers={
                "Content-Type": "multipart/form-data; boundary=abc",
                "Content-Length": str(2 * 1024 * 1024),
            },
        )
        assert r_cl.status_code == 413
        assert r_cl.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"

    # Pixel budget exceeded (image byte size tiny, dimensions > max_image_pixels).
    pixel_app = create_app(Settings(repo_root=REPO_ROOT, max_image_pixels=100, verify_hashes_on_startup=False))
    with TestClient(pixel_app) as pixel_client:
        wide_buf = io.BytesIO()
        Image.new("RGB", (20, 20), color=(0, 0, 0)).save(wide_buf, format="PNG")
        r_px = pixel_client.post(
            "/api/v1/predict/images",
            files={"file": ("wide.png", wide_buf.getvalue(), "image/png")},
        )
        assert r_px.status_code == 413
        assert r_px.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"


def test_decision_function_only_image_model_returns_null_confidence(tmp_path: Path):
    """Negative unit test proving decision scores are never converted to probabilities."""
    import hashlib
    from backend.config import PROJECT_SPECS, ProjectSpec
    from backend.services.artifacts import ArtifactRegistry
    from backend.services.predictions import PredictionService

    # Train a tiny LinearSVC (has decision_function, NO predict_proba) using flatten_rgb schema.
    X = np.vstack([np.zeros((3, 12), dtype=np.float32), np.ones((3, 12), dtype=np.float32)])
    y = np.array(["class_a", "class_a", "class_a", "class_b", "class_b", "class_b"])
    svc = LinearSVC(random_state=42).fit(X, y)
    assert not hasattr(svc, "predict_proba")
    assert hasattr(svc, "decision_function")

    model_dir = tmp_path / "models" / "images"
    model_dir.mkdir(parents=True)
    model_file = model_dir / "best_model.joblib"
    meta_file = model_dir / "metadata.json"
    joblib.dump(svc, model_file)
    meta_file.write_text(
        json.dumps(
            {
                "project": "images",
                "task_type": "image_classification",
                "model_name": "LinearSVC-decision-only-test",
                "target": "synthetic_class",
                "class_names": ["class_a", "class_b"],
                "input_schema": {"image_size": [2, 2], "feature_extraction": "flatten_rgb"},
                "output_schema": {"predictions": "list"},
            }
        ),
        encoding="utf-8",
    )

    buf = io.BytesIO()
    Image.new("RGB", (4, 4), color=(255, 255, 255)).save(buf, format="PNG")
    raw = buf.getvalue()

    # 1. Direct inference check.
    out = img_inference.predict(raw, model_path=model_file, metadata_path=meta_file)
    assert out["predictions"][0]["confidence"] is None

    # 2. HTTP backend service check (confirms API preserves null confidence end-to-end).
    raw_sha = hashlib.sha256(model_file.read_bytes()).hexdigest()
    raw_size = model_file.stat().st_size
    base_spec = PROJECT_SPECS["images"]
    specs = {
        **PROJECT_SPECS,
        "images": ProjectSpec(
            project="images",
            title=base_spec.title,
            phase=base_spec.phase,
            required_model_families=base_spec.required_model_families,
            model_rel_path=base_spec.model_rel_path,
            metadata_rel_path=base_spec.metadata_rel_path,
            results_rel_dir=base_spec.results_rel_dir,
            figures_rel_dir=base_spec.figures_rel_dir,
            manifest_rel_path=base_spec.manifest_rel_path,
            expected_artifact_sha256=raw_sha,
            expected_artifact_size_bytes=raw_size,
            expected_selected_model_label="LinearSVC-decision-only-test",
            selection_metric=base_spec.selection_metric,
        ),
    }
    registry = ArtifactRegistry(repo_root=tmp_path, specs=specs, verify_hashes=True)
    registry.initialize()
    svc_api = PredictionService(registry, Settings(repo_root=tmp_path))
    validated = svc_api.validate_image_bytes(raw)
    resp = svc_api.predict_images(validated)
    assert resp.prediction.confidence is None
    assert "never converted" in resp.confidence_note.lower()
