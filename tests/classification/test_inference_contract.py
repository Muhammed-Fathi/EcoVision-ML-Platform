"""Foundation contract tests for A2 classification inference module (C03/C04)."""

from __future__ import annotations

import importlib
import inspect
import json

import joblib
import numpy as np
import pytest
from sklearn.dummy import DummyClassifier


class ProbClassifier:
    """Small classifier with predict_proba (module-level for pickle)."""

    def __init__(self, classes, probabilities):
        self.classes_ = np.array(classes)
        self._probabilities = np.array(probabilities, dtype=float)

    def predict(self, X):
        indices = np.argmax(self._probabilities, axis=1)
        if len(indices) == 1 and len(X) > 1:
            indices = np.repeat(indices, len(X))
        return self.classes_[indices[: len(X)]]

    def predict_proba(self, X):
        if len(self._probabilities) == 1 and len(X) > 1:
            return np.repeat(self._probabilities, len(X), axis=0)
        return self._probabilities[: len(X)]


class PredictOnlyClassifier:
    """Classifier with predict only (no predict_proba)."""

    def __init__(self, classes, predictions):
        self.classes_ = np.array(classes)
        self._predictions = np.array(predictions)

    def predict(self, X):
        preds = self._predictions
        if len(preds) == 1 and len(X) > 1:
            preds = np.repeat(preds, len(X))
        return preds[: len(X)]


def _valid_metadata(**overrides):
    meta = {
        "project": "classification",
        "task_type": "multiclass_classification",
        "model_name": "TestClassifier",
        "target": "Cover_Type",
        "feature_names": ["f1", "f2"],
        "class_names": ["a", "b"],
        "input_schema": {"type": "tabular", "feature_names": ["f1", "f2"]},
        "output_schema": {"predictions": "list[label]", "n": "int"},
    }
    meta.update(overrides)
    return meta


def _write_artifact(tmp_path, metadata, model=None):
    if model is None:
        model = DummyClassifier(strategy="most_frequent")
        model.fit([[1, 2], [3, 4]], ["a", "b"])
    model_path = tmp_path / "model.joblib"
    joblib.dump(model, model_path)
    meta_path = tmp_path / "metadata.json"
    meta_path.write_text(json.dumps(metadata), encoding="utf-8")
    return model_path, meta_path


# --- Basic contract tests ---

def test_classification_inference_module_importable():
    mod = importlib.import_module("src.classification.inference")
    assert hasattr(mod, "predict")
    assert callable(mod.predict)


def test_predict_signature_exposes_input_data():
    mod = importlib.import_module("src.classification.inference")
    sig = inspect.signature(mod.predict)
    params = list(sig.parameters.keys())
    assert params[0] == "input_data"


def test_predict_raises_file_not_found_when_artifact_missing(tmp_path):
    mod = importlib.import_module("src.classification.inference")
    missing_model = tmp_path / "nope.joblib"
    missing_meta = tmp_path / "meta.json"
    with pytest.raises(FileNotFoundError) as exc:
        mod.predict({"f1": 1, "f2": 2}, model_path=missing_model, metadata_path=missing_meta)
    assert "artifact not found" in str(exc.value).lower()


def test_predict_rejects_invalid_input_type():
    mod = importlib.import_module("src.classification.inference")
    with pytest.raises(TypeError):
        mod._normalize_input("not-a-valid-tabular-input")


def test_predict_rejects_empty_dict():
    mod = importlib.import_module("src.classification.inference")
    with pytest.raises(ValueError):
        mod._normalize_input({})


def test_predict_rejects_empty_list():
    mod = importlib.import_module("src.classification.inference")
    with pytest.raises(ValueError):
        mod._normalize_input([])


def test_default_contract_paths():
    mod = importlib.import_module("src.classification.inference")
    assert str(mod.DEFAULT_MODEL_PATH).replace("\\", "/") == "models/classification/best_model.joblib"
    assert str(mod.DEFAULT_METADATA_PATH).replace("\\", "/") == "models/classification/metadata.json"


# --- C03: required metadata validation ---

def test_missing_metadata_with_existing_artifact_raises(tmp_path):
    mod = importlib.import_module("src.classification.inference")
    model = DummyClassifier(strategy="most_frequent")
    model.fit([[1, 2], [3, 4]], ["a", "b"])
    model_path = tmp_path / "model.joblib"
    joblib.dump(model, model_path)
    missing_meta = tmp_path / "metadata.json"
    with pytest.raises(FileNotFoundError) as exc:
        mod.predict({"f1": 1, "f2": 2}, model_path=model_path, metadata_path=missing_meta)
    assert "metadata" in str(exc.value).lower()


def test_invalid_metadata_json_raises(tmp_path):
    mod = importlib.import_module("src.classification.inference")
    model = DummyClassifier(strategy="most_frequent")
    model.fit([[1, 2], [3, 4]], ["a", "b"])
    model_path = tmp_path / "model.joblib"
    joblib.dump(model, model_path)
    meta_path = tmp_path / "metadata.json"
    meta_path.write_text("{bad json", encoding="utf-8")
    with pytest.raises(ValueError) as exc:
        mod.predict({"f1": 1, "f2": 2}, model_path=model_path, metadata_path=meta_path)
    assert "json" in str(exc.value).lower()


def test_wrong_project_metadata_raises(tmp_path):
    mod = importlib.import_module("src.classification.inference")
    model_path, meta_path = _write_artifact(tmp_path, _valid_metadata(project="images"))
    with pytest.raises(ValueError) as exc:
        mod.predict({"f1": 1, "f2": 2}, model_path=model_path, metadata_path=meta_path)
    assert "project" in str(exc.value).lower()


def test_missing_required_schema_fields_raises(tmp_path):
    mod = importlib.import_module("src.classification.inference")
    bad = _valid_metadata()
    del bad["feature_names"]
    model_path, meta_path = _write_artifact(tmp_path, bad)
    with pytest.raises(ValueError) as exc:
        mod.predict({"f1": 1, "f2": 2}, model_path=model_path, metadata_path=meta_path)
    assert "feature_names" in str(exc.value)


# --- C04: class mapping / probability alignment ---

def test_predict_happy_path_with_probabilities(tmp_path):
    mod = importlib.import_module("src.classification.inference")
    model = ProbClassifier(classes=["a", "b"], probabilities=[[0.25, 0.75]])
    model_path, meta_path = _write_artifact(
        tmp_path, _valid_metadata(class_names=["a", "b"]), model=model
    )
    result = mod.predict({"f1": 1, "f2": 2}, model_path=model_path, metadata_path=meta_path)
    assert result["project"] == "classification"
    assert result["predictions"] == ["b"]
    assert result["n"] == 1
    assert result["probabilities"][0]["b"] == pytest.approx(0.75)
    assert result["probabilities"][0]["a"] == pytest.approx(0.25)


def test_predict_proba_alignment_uses_model_classes_non_contiguous(tmp_path):
    mod = importlib.import_module("src.classification.inference")
    # Non-zero-based, non-contiguous integer class IDs (e.g. Covertype-style).
    model = ProbClassifier(classes=[2, 7, 1], probabilities=[[0.1, 0.7, 0.2]])
    meta = _valid_metadata(
        class_names=None,
        class_label_map={"1": "label-1", "2": "label-2", "7": "label-7"},
        feature_names=["f1", "f2"],
    )
    del meta["class_names"]
    model_path, meta_path = _write_artifact(tmp_path, meta, model=model)
    result = mod.predict({"f1": 1, "f2": 2}, model_path=model_path, metadata_path=meta_path)

    assert result["predictions"] == ["label-7"]
    probs = result["probabilities"][0]
    assert probs["label-2"] == pytest.approx(0.1)
    assert probs["label-7"] == pytest.approx(0.7)
    assert probs["label-1"] == pytest.approx(0.2)


def test_string_class_labels_with_predict_proba(tmp_path):
    mod = importlib.import_module("src.classification.inference")
    model = ProbClassifier(classes=["Spruce/Fir", "Lodgepole Pine"], probabilities=[[0.8, 0.2]])
    meta = _valid_metadata(class_names=["Spruce/Fir", "Lodgepole Pine"])
    model_path, meta_path = _write_artifact(tmp_path, meta, model=model)
    result = mod.predict({"f1": 1, "f2": 2}, model_path=model_path, metadata_path=meta_path)
    assert result["predictions"] == ["Spruce/Fir"]
    assert result["probabilities"][0]["Spruce/Fir"] == pytest.approx(0.8)


def test_ambiguous_class_names_order_rejected(tmp_path):
    mod = importlib.import_module("src.classification.inference")
    model = ProbClassifier(classes=[1, 2, 3], probabilities=[[0.1, 0.2, 0.7]])
    # Same length but different values/order than model.classes_ => ambiguous.
    meta = _valid_metadata(class_names=["three", "one", "two"])
    model_path, meta_path = _write_artifact(tmp_path, meta, model=model)
    with pytest.raises(ValueError) as exc:
        mod.predict({"f1": 1, "f2": 2}, model_path=model_path, metadata_path=meta_path)
    assert "class_label_map" in str(exc.value) or "differs" in str(exc.value).lower()


def test_incompatible_metadata_mapping_rejected(tmp_path):
    mod = importlib.import_module("src.classification.inference")
    model = ProbClassifier(classes=[1, 2, 3], probabilities=[[0.1, 0.2, 0.7]])
    meta = _valid_metadata(class_label_map={"1": "one", "2": "two"})  # missing 3
    del meta["class_names"]
    model_path, meta_path = _write_artifact(tmp_path, meta, model=model)
    with pytest.raises(ValueError) as exc:
        mod.predict({"f1": 1, "f2": 2}, model_path=model_path, metadata_path=meta_path)
    assert "missing" in str(exc.value).lower()


def test_duplicate_class_label_values_rejected(tmp_path):
    mod = importlib.import_module("src.classification.inference")
    model = ProbClassifier(classes=[1, 2], probabilities=[[0.4, 0.6]])
    meta = _valid_metadata(class_label_map={"1": "same", "2": "same"})
    del meta["class_names"]
    model_path, meta_path = _write_artifact(tmp_path, meta, model=model)
    with pytest.raises(ValueError) as exc:
        mod.predict({"f1": 1, "f2": 2}, model_path=model_path, metadata_path=meta_path)
    assert "duplicate" in str(exc.value).lower()


def test_invalid_probability_output_rejected(tmp_path):
    mod = importlib.import_module("src.classification.inference")
    bad = ProbClassifier(classes=["a", "b"], probabilities=[[1.5, -0.5]])
    model_path, meta_path = _write_artifact(tmp_path, _valid_metadata(), model=bad)
    with pytest.raises(ValueError) as exc:
        mod.predict({"f1": 1, "f2": 2}, model_path=model_path, metadata_path=meta_path)
    assert "probability" in str(exc.value).lower() or "outside" in str(exc.value).lower()


def test_no_fabricated_probabilities_when_predict_proba_missing(tmp_path):
    mod = importlib.import_module("src.classification.inference")
    model = PredictOnlyClassifier(classes=["a", "b"], predictions=["b"])
    model_path, meta_path = _write_artifact(tmp_path, _valid_metadata(), model=model)
    result = mod.predict({"f1": 1, "f2": 2}, model_path=model_path, metadata_path=meta_path)
    assert result["predictions"] == ["b"]
    assert "probabilities" not in result  # no fake probabilities
