"""Foundation contract tests for A1 regression inference module (C03)."""

from __future__ import annotations

import importlib
import inspect
import json
from pathlib import Path

import joblib
import pytest
from sklearn.dummy import DummyRegressor


REPO_ROOT = Path(__file__).resolve().parents[2]


def _valid_metadata(**overrides):
    meta = {
        "project": "regression",
        "task_type": "regression",
        "model_name": "TestRegressor",
        "target": "pm25",
        "feature_names": ["f1", "f2"],
        "input_schema": {"type": "tabular", "feature_names": ["f1", "f2"]},
        "output_schema": {"predictions": "list[float]", "n": "int"},
    }
    meta.update(overrides)
    return meta


def _write_artifact(tmp_path, metadata, model=None):
    if model is None:
        model = DummyRegressor(strategy="mean")
        model.fit([[1, 2], [3, 4]], [10.0, 20.0])
    model_path = tmp_path / "model.joblib"
    joblib.dump(model, model_path)
    meta_path = tmp_path / "metadata.json"
    meta_path.write_text(json.dumps(metadata), encoding="utf-8")
    return model_path, meta_path


def test_regression_inference_module_importable():
    mod = importlib.import_module("src.regression.inference")
    assert hasattr(mod, "predict")
    assert callable(mod.predict)


def test_predict_signature_exposes_input_data():
    mod = importlib.import_module("src.regression.inference")
    sig = inspect.signature(mod.predict)
    params = list(sig.parameters.keys())
    assert params[0] == "input_data"


def test_predict_raises_file_not_found_when_artifact_missing(tmp_path):
    mod = importlib.import_module("src.regression.inference")
    missing_model = tmp_path / "nope.joblib"
    missing_meta = tmp_path / "meta.json"
    with pytest.raises(FileNotFoundError) as exc:
        mod.predict({"f1": 1, "f2": 2}, model_path=missing_model, metadata_path=missing_meta)
    assert "artifact not found" in str(exc.value).lower()


def test_predict_rejects_invalid_input_type(tmp_path):
    mod = importlib.import_module("src.regression.inference")
    with pytest.raises(TypeError):
        mod._normalize_input("not-a-valid-tabular-input")


def test_predict_rejects_empty_dict():
    mod = importlib.import_module("src.regression.inference")
    with pytest.raises(ValueError):
        mod._normalize_input({})


def test_predict_rejects_empty_list():
    mod = importlib.import_module("src.regression.inference")
    with pytest.raises(ValueError):
        mod._normalize_input([])


def test_default_contract_paths():
    mod = importlib.import_module("src.regression.inference")
    assert str(mod.DEFAULT_MODEL_PATH).replace("\\", "/") == "models/regression/best_model.joblib"
    assert str(mod.DEFAULT_METADATA_PATH).replace("\\", "/") == "models/regression/metadata.json"


# --- C03: required metadata validation ---

def test_missing_metadata_with_existing_artifact_raises(tmp_path):
    mod = importlib.import_module("src.regression.inference")
    model = DummyRegressor(strategy="mean")
    model.fit([[1, 2], [3, 4]], [10.0, 20.0])
    model_path = tmp_path / "model.joblib"
    joblib.dump(model, model_path)
    missing_meta = tmp_path / "metadata.json"
    with pytest.raises(FileNotFoundError) as exc:
        mod.predict({"f1": 1, "f2": 2}, model_path=model_path, metadata_path=missing_meta)
    assert "metadata" in str(exc.value).lower()


def test_invalid_metadata_json_raises(tmp_path):
    mod = importlib.import_module("src.regression.inference")
    model = DummyRegressor(strategy="mean")
    model.fit([[1, 2], [3, 4]], [10.0, 20.0])
    model_path = tmp_path / "model.joblib"
    joblib.dump(model, model_path)
    meta_path = tmp_path / "metadata.json"
    meta_path.write_text("{broken", encoding="utf-8")
    with pytest.raises(ValueError) as exc:
        mod.predict({"f1": 1, "f2": 2}, model_path=model_path, metadata_path=meta_path)
    assert "json" in str(exc.value).lower()


def test_wrong_project_metadata_raises(tmp_path):
    mod = importlib.import_module("src.regression.inference")
    model_path, meta_path = _write_artifact(tmp_path, _valid_metadata(project="classification"))
    with pytest.raises(ValueError) as exc:
        mod.predict({"f1": 1, "f2": 2}, model_path=model_path, metadata_path=meta_path)
    assert "project" in str(exc.value).lower()


def test_missing_required_schema_fields_raises(tmp_path):
    mod = importlib.import_module("src.regression.inference")
    bad = _valid_metadata()
    del bad["feature_names"]
    model_path, meta_path = _write_artifact(tmp_path, bad)
    with pytest.raises(ValueError) as exc:
        mod.predict({"f1": 1, "f2": 2}, model_path=model_path, metadata_path=meta_path)
    assert "feature_names" in str(exc.value)


def test_missing_target_metadata_raises(tmp_path):
    mod = importlib.import_module("src.regression.inference")
    bad = _valid_metadata()
    del bad["target"]
    model_path, meta_path = _write_artifact(tmp_path, bad)
    with pytest.raises(ValueError) as exc:
        mod.predict({"f1": 1, "f2": 2}, model_path=model_path, metadata_path=meta_path)
    assert "target" in str(exc.value).lower()


def test_predict_happy_path_with_valid_metadata(tmp_path):
    mod = importlib.import_module("src.regression.inference")
    model = DummyRegressor(strategy="mean")
    model.fit([[1, 2], [3, 4]], [10.0, 20.0])
    model_path, meta_path = _write_artifact(tmp_path, _valid_metadata(), model=model)
    result = mod.predict({"f1": 5, "f2": 6}, model_path=model_path, metadata_path=meta_path)
    assert result["project"] == "regression"
    assert result["model_name"] == "TestRegressor"
    assert result["n"] == 1
    assert len(result["predictions"]) == 1
    assert isinstance(result["predictions"][0], float)


def test_predict_reorders_features_by_metadata(tmp_path):
    mod = importlib.import_module("src.regression.inference")
    # Model trained with f1, f2 order.
    model = DummyRegressor(strategy="mean")
    model.fit([[1, 10], [2, 20]], [100.0, 200.0])
    model_path, meta_path = _write_artifact(tmp_path, _valid_metadata(), model=model)
    # Input provided in reverse order should still work (reordered by metadata).
    result = mod.predict({"f2": 99, "f1": 1}, model_path=model_path, metadata_path=meta_path)
    assert result["n"] == 1
    assert isinstance(result["predictions"][0], float)
