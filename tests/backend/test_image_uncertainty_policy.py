"""Focused A5.1 CP03 tests for bounded image uncertainty governance & integration."""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
import shutil

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

from backend.config import PROJECT_SPECS, REPO_ROOT, Settings
from backend.main import create_app
from backend.services.uncertainty import (
    QUALIFIED_GLOBAL_THRESHOLD,
    evaluate_confidence_decision,
    extract_supported_class_count,
    extract_supported_plants,
    is_valid_probability_score,
    validate_uncertainty_policy_binding,
)
from tests.backend.image_fixtures import (
    load_pinned_sample_specs,
    require_fixtures_mode,
    resolve_verified_sample,
)

CP02_POLICY_DIR = REPO_ROOT / "docs" / "evidence" / "A5" / "CP02" / "local_qualification"
CP02_POLICY_PATH = CP02_POLICY_DIR / "uncertainty_policy_candidate.json"


def _copy_cp02_policy_bundle(dst_dir: Path) -> Path:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for name in (
        "uncertainty_policy_candidate.json",
        "validation_confidence_report.json",
        "validation_predictions.csv",
    ):
        shutil.copy2(CP02_POLICY_DIR / name, dst_dir / name)
    return dst_dir / "uncertainty_policy_candidate.json"


def _make_png_bytes(color: tuple[int, int, int] = (40, 140, 60)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=color).save(buf, format="PNG")
    return buf.getvalue()


def _get_verified_sample(index: int) -> Path:
    spec = load_pinned_sample_specs()[index]
    resolved, issues = resolve_verified_sample(spec)
    if resolved is not None:
        return resolved.path
    msg = f"Verified sample {spec.sample_id} unavailable: {issues}"
    if require_fixtures_mode():
        pytest.fail(msg)
    pytest.skip(msg)


def _real_metadata_and_binding(*, enabled: bool, policy_path: Path | None = None):
    meta_path = REPO_ROOT / "models" / "images" / "metadata.json"
    model_path = REPO_ROOT / "models" / "images" / "best_model.joblib"
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    spec = PROJECT_SPECS["images"]
    settings = Settings(
        repo_root=REPO_ROOT,
        experimental_image_uncertainty_enabled=enabled,
        image_uncertainty_policy_path=policy_path,
    )
    binding = validate_uncertainty_policy_binding(
        settings=settings,
        metadata=metadata,
        model_path=model_path,
        metadata_path=meta_path,
        actual_model_sha256=spec.expected_artifact_sha256,
        actual_model_size_bytes=spec.expected_artifact_size_bytes,
    )
    return metadata, binding


def test_default_env_is_disabled_and_malformed_env_fails_closed(monkeypatch):
    monkeypatch.delenv("ECOVISION_EXPERIMENTAL_IMAGE_UNCERTAINTY_ENABLED", raising=False)
    assert Settings.from_env(repo_root=REPO_ROOT).experimental_image_uncertainty_enabled is False

    monkeypatch.setenv("ECOVISION_EXPERIMENTAL_IMAGE_UNCERTAINTY_ENABLED", "maybe")
    assert Settings.from_env(repo_root=REPO_ROOT).experimental_image_uncertainty_enabled is False

    monkeypatch.setenv("ECOVISION_EXPERIMENTAL_IMAGE_UNCERTAINTY_ENABLED", "true")
    assert Settings.from_env(repo_root=REPO_ROOT).experimental_image_uncertainty_enabled is True


def test_probability_validator_and_threshold_boundaries():
    for valid in (0, 0.0, 0.199999, 0.2, 0.200001, 0.5, 1, 1.0):
        assert is_valid_probability_score(valid) is True, valid

    for invalid in (
        None,
        True,
        False,
        "0.5",
        "NaN",
        float("nan"),
        float("inf"),
        float("-inf"),
        -1e-9,
        1.0 + 1e-9,
        {},
        [],
    ):
        assert is_valid_probability_score(invalid) is False, repr(invalid)

    metadata, binding = _real_metadata_and_binding(enabled=True)
    assert binding.binding_valid is True
    assert binding.policy_active is True
    assert binding.threshold == pytest.approx(0.20, abs=0.0)
    assert binding.candidate_policy_file_enabled is False
    plants = extract_supported_plants(metadata)
    n_classes = extract_supported_class_count(metadata)
    assert len(plants) == 14
    assert n_classes == 38

    # Below threshold -> abstained_low_confidence
    conf_low, a_low = evaluate_confidence_decision(
        raw_confidence=0.199999,
        binding=binding,
        supported_plants=plants,
        supported_class_count=n_classes,
    )
    assert conf_low == pytest.approx(0.199999, abs=1e-12)
    assert a_low.decision == "abstained_low_confidence"
    assert a_low.abstained is True
    assert a_low.suppress_diagnosis is True
    assert a_low.production_activation_authorized is False
    assert "not calibrated" in a_low.message.lower() or "uncalibrated" in a_low.message.lower()

    # Exact threshold equality (0.20) -> accepted_prediction
    conf_eq, a_eq = evaluate_confidence_decision(
        raw_confidence=0.20,
        binding=binding,
        supported_plants=plants,
        supported_class_count=n_classes,
    )
    assert conf_eq == pytest.approx(0.20, abs=0.0)
    assert a_eq.decision == "accepted_prediction"
    assert a_eq.abstained is False
    assert a_eq.suppress_diagnosis is False
    assert "not guaranteed correct" in a_eq.message.lower()

    # Above threshold -> accepted_prediction
    conf_hi, a_hi = evaluate_confidence_decision(
        raw_confidence=0.85,
        binding=binding,
        supported_plants=plants,
        supported_class_count=n_classes,
    )
    assert conf_hi == pytest.approx(0.85, abs=1e-12)
    assert a_hi.decision == "accepted_prediction"
    assert a_hi.abstained is False

    # Missing score (None) -> sanitized None & abstained_invalid_score
    conf_none, a_none = evaluate_confidence_decision(
        raw_confidence=None,
        binding=binding,
        supported_plants=plants,
        supported_class_count=n_classes,
    )
    assert conf_none is None
    assert a_none.score_status == "missing"
    assert a_none.decision == "abstained_invalid_score"
    assert a_none.abstained is True
    assert a_none.suppress_diagnosis is True

    # Malformed / non-finite / out-of-range scores -> sanitized None & abstained_invalid_score
    for bad in (float("nan"), float("inf"), float("-inf"), -0.05, 1.05, "0.95", True, False):
        conf_bad, a_bad = evaluate_confidence_decision(
            raw_confidence=bad,
            binding=binding,
            supported_plants=plants,
            supported_class_count=n_classes,
        )
        assert conf_bad is None
        assert a_bad.score_status == "invalid"
        assert a_bad.decision == "abstained_invalid_score"
        assert a_bad.abstained is True
        assert a_bad.suppress_diagnosis is True


def test_default_disabled_api_preserves_baseline_and_exposes_schema():
    app = create_app(Settings(repo_root=REPO_ROOT))
    with TestClient(app) as client:
        schema = client.get("/api/v1/models/images/schema")
        assert schema.status_code == 200
        policy = schema.json()["extra"]["uncertainty_policy"]
        assert policy["mode"] == "disabled"
        assert policy["experimental_enabled"] is False
        assert policy["policy_active"] is False
        assert policy["binding_valid"] is True
        assert policy["status"] == "DISABLED_BY_DEFAULT"
        assert policy["production_activation_authorized"] is False
        assert policy["candidate_policy_file_enabled"] is False
        assert policy["threshold"] is None
        assert policy["candidate_threshold"] == pytest.approx(0.20)
        assert len(policy["supported_plants"]) == 14
        assert policy["supported_class_count"] == 38
        assert policy["validation_summary"]["accepted_subset_accuracy"] == pytest.approx(0.9178)
        assert policy["validation_summary"]["baseline_validation_accuracy"] == pytest.approx(
            0.8091531021467328
        )

        s1 = _get_verified_sample(0)
        resp = client.post(
            "/api/v1/predict/images",
            files={"file": (s1.name, s1.read_bytes(), "image/jpeg")},
        )
        assert resp.status_code == 200
        body = resp.json()
        # All original fields intact and unthresholded.
        assert body["prediction"]["class_name"] == "Apple___Apple_scab"
        assert body["prediction"]["confidence"] == pytest.approx(0.14556820512820512, abs=1e-9)
        assert body["uncertainty"]["mode"] == "disabled"
        assert body["uncertainty"]["policy_active"] is False
        assert body["uncertainty"]["decision"] == "not_evaluated"
        assert body["uncertainty"]["abstained"] is False
        assert body["uncertainty"]["suppress_diagnosis"] is False
        assert body["uncertainty"]["threshold"] is None


def test_experimental_mode_abstains_real_below_threshold_samples_and_preserves_invalid_handling():
    app = create_app(
        Settings(
            repo_root=REPO_ROOT,
            experimental_image_uncertainty_enabled=True,
        )
    )
    with TestClient(app) as client:
        schema = client.get("/api/v1/models/images/schema").json()
        policy = schema["extra"]["uncertainty_policy"]
        assert policy["mode"] == "experimental"
        assert policy["experimental_enabled"] is True
        assert policy["policy_active"] is True
        assert policy["binding_valid"] is True
        assert policy["status"] == "EXPERIMENTAL_ACTIVE"
        assert policy["threshold"] == pytest.approx(QUALIFIED_GLOBAL_THRESHOLD)
        assert policy["production_activation_authorized"] is False
        assert policy["candidate_policy_file_enabled"] is False
        assert policy["policy_binding_sha256"] == (
            "1fe593461b889ae35cbe56a83106ebcafc47558f6cfeac566818022abf8b5c00"
        )

        # Both verified PlantVillage samples score below 0.20 (0.1456 and 0.1225).
        for idx, expected_class in (
            (0, "Apple___Apple_scab"),
            (1, "Tomato___Tomato_Yellow_Leaf_Curl_Virus"),
        ):
            sample = _get_verified_sample(idx)
            resp = client.post(
                "/api/v1/predict/images",
                files={"file": (sample.name, sample.read_bytes(), "image/jpeg")},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["prediction"]["class_name"] == expected_class
            assert body["prediction"]["confidence"] < 0.20
            u = body["uncertainty"]
            assert u["mode"] == "experimental"
            assert u["policy_active"] is True
            assert u["threshold"] == pytest.approx(0.20)
            assert u["decision"] == "abstained_low_confidence"
            assert u["abstained"] is True
            assert u["suppress_diagnosis"] is True
            assert u["production_activation_authorized"] is False
            assert u["candidate_policy_file_enabled"] is False
            assert "no definitive disease diagnosis" in u["message"].lower()
            assert "unsupported-species" in u["message"].lower()

        # Invalid image handling remains intact under experimental mode.
        assert (
            client.post(
                "/api/v1/predict/images",
                files={"file": ("empty.png", b"", "image/png")},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/v1/predict/images",
                files={"file": ("corrupt.png", b"bad-bytes", "image/png")},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/v1/predict/images",
                files={"file": ("bad.txt", b"hello", "text/plain")},
            ).status_code
            == 415
        )


def test_experimental_mode_http_accepts_exact_threshold_and_sanitizes_invalid_scores(monkeypatch):
    from src.images import inference as img_inference

    app = create_app(
        Settings(
            repo_root=REPO_ROOT,
            experimental_image_uncertainty_enabled=True,
        )
    )
    png = _make_png_bytes()

    with TestClient(app) as client:
        for raw_score, exp_conf, exp_decision, exp_abstained, exp_status in (
            (0.1999, 0.1999, "abstained_low_confidence", True, "valid"),
            (0.20, 0.20, "accepted_prediction", False, "valid"),
            (0.67, 0.67, "accepted_prediction", False, "valid"),
            (None, None, "abstained_invalid_score", True, "missing"),
            (float("nan"), None, "abstained_invalid_score", True, "invalid"),
            (float("inf"), None, "abstained_invalid_score", True, "invalid"),
            (1.25, None, "abstained_invalid_score", True, "invalid"),
            (-0.1, None, "abstained_invalid_score", True, "invalid"),
            ("0.99", None, "abstained_invalid_score", True, "invalid"),
        ):

            def _fake_predict(_raw, *, model_path=None, metadata_path=None, _score=raw_score):
                return {
                    "project": "images",
                    "model_name": "StubRF",
                    "n": 1,
                    "predictions": [
                        {
                            "class_id": 3,
                            "class_name": "Apple___healthy",
                            "label": "Apple | healthy",
                            "plant": "Apple",
                            "disease": "healthy",
                            "is_healthy": True,
                            "confidence": _score,
                        }
                    ],
                }

            monkeypatch.setattr(img_inference, "predict", _fake_predict)
            resp = client.post(
                "/api/v1/predict/images",
                files={"file": ("leaf.png", png, "image/png")},
            )
            assert resp.status_code == 200, repr(raw_score)
            body = resp.json()
            if exp_conf is None:
                assert body["prediction"]["confidence"] is None
            else:
                assert math.isclose(body["prediction"]["confidence"], exp_conf, abs_tol=1e-12)
            assert body["uncertainty"]["decision"] == exp_decision
            assert body["uncertainty"]["abstained"] is exp_abstained
            assert body["uncertainty"]["suppress_diagnosis"] is exp_abstained
            assert body["uncertainty"]["score_status"] == exp_status


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_file",
        "malformed_json",
        "wrong_model_sha",
        "wrong_metadata_sha",
        "wrong_feature_cfg_sha",
        "wrong_split_digest",
        "wrong_validation_count",
        "threshold_drift",
        "class_thresholds_forbidden",
        "candidate_enabled_true",
        "corrupt_predictions_csv",
        "report_uses_test_partition",
    ],
)
def test_invalid_policy_bindings_fail_closed_safely(tmp_path: Path, mutation: str):
    policy_path = _copy_cp02_policy_bundle(tmp_path / "policy")

    if mutation == "missing_file":
        policy_path.unlink()
    elif mutation == "malformed_json":
        policy_path.write_text("{broken json", encoding="utf-8")
    elif mutation == "corrupt_predictions_csv":
        (policy_path.parent / "validation_predictions.csv").write_text("tampered\n", encoding="utf-8")
    elif mutation == "report_uses_test_partition":
        report_file = policy_path.parent / "validation_confidence_report.json"
        report = json.loads(report_file.read_text(encoding="utf-8"))
        report["provenance"]["test_partition_used"] = True
        report_file.write_text(json.dumps(report), encoding="utf-8")
    else:
        data = json.loads(policy_path.read_text(encoding="utf-8"))
        if mutation == "wrong_model_sha":
            data["model_sha256"] = "0" * 64
        elif mutation == "wrong_metadata_sha":
            data["metadata_sha256"] = "1" * 64
        elif mutation == "wrong_feature_cfg_sha":
            data["feature_config_sha256"] = "2" * 64
        elif mutation == "wrong_split_digest":
            data["validation_split_digest_sha256"] = "3" * 64
        elif mutation == "wrong_validation_count":
            data["validation_count"] = 100
        elif mutation == "threshold_drift":
            data["selected_threshold"] = 0.25
        elif mutation == "class_thresholds_forbidden":
            data["class_thresholds"] = {"Apple___Apple_scab": 0.5}
        elif mutation == "candidate_enabled_true":
            data["enabled"] = True
        policy_path.write_text(json.dumps(data), encoding="utf-8")

    app = create_app(
        Settings(
            repo_root=REPO_ROOT,
            experimental_image_uncertainty_enabled=True,
            image_uncertainty_policy_path=policy_path,
        )
    )
    with TestClient(app) as client:
        schema = client.get("/api/v1/models/images/schema")
        assert schema.status_code == 200
        up = schema.json()["extra"]["uncertainty_policy"]
        assert up["experimental_enabled"] is True
        assert up["policy_active"] is False
        assert up["binding_valid"] is False
        assert up["status"] == "INVALID_POLICY_BINDING"
        assert len(up["binding_errors"]) >= 1

        # Image prediction MUST refuse safely with 503 POLICY_BINDING_INVALID.
        pred = client.post(
            "/api/v1/predict/images",
            files={"file": ("leaf.png", _make_png_bytes(), "image/png")},
        )
        assert pred.status_code == 503
        assert pred.json()["error"]["code"] == "POLICY_BINDING_INVALID"


def test_model_unavailable_returns_503_when_experimental_mode_enabled(tmp_path: Path):
    app = create_app(
        Settings(
            repo_root=tmp_path,
            experimental_image_uncertainty_enabled=True,
            image_uncertainty_policy_path=CP02_POLICY_PATH,
        )
    )
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/predict/images",
            files={"file": ("leaf.png", _make_png_bytes(), "image/png")},
        )
        assert resp.status_code == 503
        assert resp.json()["error"]["code"] == "ARTIFACT_UNAVAILABLE"


def test_candidate_policy_file_remains_untouched_and_disabled():
    raw = json.loads(CP02_POLICY_PATH.read_text(encoding="utf-8"))
    assert raw["enabled"] is False
    assert raw["status"] == "CANDIDATE_PENDING_CENTRAL_REVIEW"
    assert raw["selected_threshold"] == 0.2
    # Check no class-specific threshold entries exist.
    for key in ("class_thresholds", "per_class_thresholds", "class_specific_thresholds"):
        assert key not in raw
