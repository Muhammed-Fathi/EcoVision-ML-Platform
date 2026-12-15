"""Foundation contract tests for A3 image inference module (C01/C03/C04)."""

from __future__ import annotations

import importlib
import inspect
import json

import joblib
import numpy as np
import pytest
from PIL import Image


class ProbClassifier:
    """Small test classifier with predict_proba (module-level for pickle)."""

    def __init__(self, classes, probabilities):
        self.classes_ = np.array(classes)
        self._probabilities = np.array(probabilities, dtype=float)

    def predict(self, X):
        indices = np.argmax(self._probabilities, axis=1)
        # Repeat/trim to match batch size.
        if len(indices) == 1 and len(X) > 1:
            indices = np.repeat(indices, len(X))
        return self.classes_[indices[: len(X)]]

    def predict_proba(self, X):
        if len(self._probabilities) == 1 and len(X) > 1:
            return np.repeat(self._probabilities, len(X), axis=0)
        return self._probabilities[: len(X)]


class DecisionOnlyClassifier:
    """Classifier with decision_function but no predict_proba."""

    def __init__(self, classes, decision_scores):
        self.classes_ = np.array(classes)
        self._decision_scores = np.array(decision_scores, dtype=float)

    def predict(self, X):
        scores = self._decision_scores
        if scores.ndim == 1:
            # binary: positive score -> class 1
            indices = (scores > 0).astype(int)
        else:
            indices = np.argmax(scores, axis=1)
        if len(indices) == 1 and len(X) > 1:
            indices = np.repeat(indices, len(X))
        return self.classes_[indices[: len(X)]]

    def decision_function(self, X):
        if len(self._decision_scores) == 1 and len(X) > 1:
            return np.repeat(self._decision_scores, len(X), axis=0)
        return self._decision_scores[: len(X)]


class PredictOnlyClassifier:
    """Classifier with predict only (no predict_proba, no decision_function)."""

    def __init__(self, classes, predictions):
        self.classes_ = np.array(classes)
        self._predictions = np.array(predictions)

    def predict(self, X):
        preds = self._predictions
        if len(preds) == 1 and len(X) > 1:
            preds = np.repeat(preds, len(X))
        return preds[: len(X)]


def _make_image(tmp_path, name="sample.png", size=(8, 8), color=(0, 128, 0)):
    img = Image.new("RGB", size, color=color)
    path = tmp_path / name
    img.save(path)
    return path


def _valid_metadata(**overrides):
    meta = {
        "project": "images",
        "task_type": "image_classification",
        "model_name": "TestImageModel",
        "target": "disease_label",
        "class_names": ["healthy", "rust"],
        "input_schema": {
            "image_size": [8, 8],
            "feature_extraction": "flatten_rgb",
            "color_mode": "RGB",
        },
        "output_schema": {
            "predictions": "list of {label, confidence|null}",
        },
    }
    meta.update(overrides)
    return meta


def _write_artifact(tmp_path, model, metadata, name="model.joblib"):
    model_path = tmp_path / name
    joblib.dump(model, model_path)
    meta_path = tmp_path / "metadata.json"
    meta_path.write_text(json.dumps(metadata), encoding="utf-8")
    return model_path, meta_path


def _predict_with(model, metadata, image_path, tmp_path, name="model.joblib"):
    mod = importlib.import_module("src.images.inference")
    model_path, meta_path = _write_artifact(tmp_path, model, metadata, name=name)
    return mod.predict(str(image_path), model_path=model_path, metadata_path=meta_path)


# --- Existing/basic contract tests ---

def test_images_inference_module_importable():
    mod = importlib.import_module("src.images.inference")
    assert hasattr(mod, "predict")
    assert callable(mod.predict)


def test_predict_signature_exposes_input_data():
    mod = importlib.import_module("src.images.inference")
    sig = inspect.signature(mod.predict)
    params = list(sig.parameters.keys())
    assert params[0] == "input_data"


def test_predict_raises_file_not_found_when_artifact_missing(tmp_path):
    mod = importlib.import_module("src.images.inference")
    img_path = _make_image(tmp_path)
    missing_model = tmp_path / "nope.joblib"
    missing_meta = tmp_path / "meta.json"
    with pytest.raises(FileNotFoundError) as exc:
        mod.predict(str(img_path), model_path=missing_model, metadata_path=missing_meta)
    assert "artifact not found" in str(exc.value).lower()


def test_predict_rejects_invalid_input_type():
    mod = importlib.import_module("src.images.inference")
    with pytest.raises(TypeError):
        mod._load_pil_image(12345)


def test_predict_rejects_missing_image_path():
    mod = importlib.import_module("src.images.inference")
    with pytest.raises(ValueError):
        mod._load_pil_image("/tmp/this_image_does_not_exist_12345.png")


def test_predict_rejects_empty_list():
    mod = importlib.import_module("src.images.inference")
    with pytest.raises(ValueError):
        mod._normalize_input([])


def test_default_contract_paths():
    mod = importlib.import_module("src.images.inference")
    assert str(mod.DEFAULT_MODEL_PATH).replace("\\", "/") == "models/images/best_model.joblib"
    assert str(mod.DEFAULT_METADATA_PATH).replace("\\", "/") == "models/images/metadata.json"


# --- C03: metadata validation ---

def test_missing_metadata_with_existing_artifact_raises(tmp_path):
    mod = importlib.import_module("src.images.inference")
    img_path = _make_image(tmp_path)
    model = PredictOnlyClassifier(classes=["healthy", "rust"], predictions=["healthy"])
    model_path = tmp_path / "model.joblib"
    joblib.dump(model, model_path)
    missing_meta = tmp_path / "metadata.json"
    with pytest.raises(FileNotFoundError) as exc:
        mod.predict(str(img_path), model_path=model_path, metadata_path=missing_meta)
    assert "metadata" in str(exc.value).lower()


def test_invalid_metadata_json_raises(tmp_path):
    mod = importlib.import_module("src.images.inference")
    img_path = _make_image(tmp_path)
    model = PredictOnlyClassifier(classes=["healthy", "rust"], predictions=["healthy"])
    model_path = tmp_path / "model.joblib"
    joblib.dump(model, model_path)
    meta_path = tmp_path / "metadata.json"
    meta_path.write_text("{not-json", encoding="utf-8")
    with pytest.raises(ValueError) as exc:
        mod.predict(str(img_path), model_path=model_path, metadata_path=meta_path)
    assert "json" in str(exc.value).lower()


def test_wrong_project_metadata_raises(tmp_path):
    mod = importlib.import_module("src.images.inference")
    img_path = _make_image(tmp_path)
    model = PredictOnlyClassifier(classes=["healthy", "rust"], predictions=["healthy"])
    meta = _valid_metadata(project="classification")
    model_path, meta_path = _write_artifact(tmp_path, model, meta)
    with pytest.raises(ValueError) as exc:
        mod.predict(str(img_path), model_path=model_path, metadata_path=meta_path)
    assert "project" in str(exc.value).lower()


def test_missing_required_schema_field_raises(tmp_path):
    mod = importlib.import_module("src.images.inference")
    img_path = _make_image(tmp_path)
    model = PredictOnlyClassifier(classes=["healthy", "rust"], predictions=["healthy"])
    meta = _valid_metadata()
    del meta["input_schema"]["image_size"]
    model_path, meta_path = _write_artifact(tmp_path, model, meta)
    with pytest.raises(ValueError) as exc:
        mod.predict(str(img_path), model_path=model_path, metadata_path=meta_path)
    assert "image_size" in str(exc.value).lower()


def test_missing_feature_extraction_raises(tmp_path):
    mod = importlib.import_module("src.images.inference")
    img_path = _make_image(tmp_path)
    model = PredictOnlyClassifier(classes=["healthy", "rust"], predictions=["healthy"])
    meta = _valid_metadata()
    del meta["input_schema"]["feature_extraction"]
    model_path, meta_path = _write_artifact(tmp_path, model, meta)
    with pytest.raises(ValueError) as exc:
        mod.predict(str(img_path), model_path=model_path, metadata_path=meta_path)
    assert "feature_extraction" in str(exc.value).lower()


def test_unsupported_feature_extraction_raises(tmp_path):
    mod = importlib.import_module("src.images.inference")
    img_path = _make_image(tmp_path)
    model = PredictOnlyClassifier(classes=["healthy", "rust"], predictions=["healthy"])
    meta = _valid_metadata()
    meta["input_schema"]["feature_extraction"] = "hog_svm_magic"
    model_path, meta_path = _write_artifact(tmp_path, model, meta)
    with pytest.raises(ValueError) as exc:
        mod.predict(str(img_path), model_path=model_path, metadata_path=meta_path)
    assert "unsupported" in str(exc.value).lower()


# --- C01: no fake confidence / probability behavior ---

def test_predict_proba_classifier_returns_real_probability(tmp_path):
    img_path = _make_image(tmp_path)
    model = ProbClassifier(classes=["healthy", "rust"], probabilities=[[0.2, 0.8]])
    meta = _valid_metadata()
    result = _predict_with(model, meta, img_path, tmp_path, name="proba.joblib")

    assert result["project"] == "images"
    assert result["n"] == 1
    pred = result["predictions"][0]
    assert pred["label"] == "rust"
    assert pred["confidence"] == pytest.approx(0.8)
    assert isinstance(pred["confidence"], float)


def test_decision_function_only_returns_null_confidence(tmp_path):
    img_path = _make_image(tmp_path)
    model = DecisionOnlyClassifier(classes=["healthy", "rust"], decision_scores=[[ -1.2, 3.4 ]])
    meta = _valid_metadata()
    result = _predict_with(model, meta, img_path, tmp_path, name="decision.joblib")

    pred = result["predictions"][0]
    assert pred["label"] == "rust"
    assert pred["confidence"] is None
    assert "confidence" in pred  # consistent nullable field


def test_predict_only_returns_null_confidence(tmp_path):
    img_path = _make_image(tmp_path)
    model = PredictOnlyClassifier(classes=["healthy", "rust"], predictions=["healthy"])
    meta = _valid_metadata()
    result = _predict_with(model, meta, img_path, tmp_path, name="predict_only.joblib")

    pred = result["predictions"][0]
    assert pred["label"] == "healthy"
    assert pred["confidence"] is None
    assert "confidence" in pred


def test_no_fabricated_confidence_for_decision_function(tmp_path):
    # Even very large decision scores must not be converted to fake 1.0 probabilities.
    img_path = _make_image(tmp_path)
    model = DecisionOnlyClassifier(classes=["healthy", "rust"], decision_scores=[[ -999.0, 999.0 ]])
    meta = _valid_metadata()
    result = _predict_with(model, meta, img_path, tmp_path, name="decision_large.joblib")

    pred = result["predictions"][0]
    assert pred["label"] == "rust"
    assert pred["confidence"] is None
    assert pred["confidence"] != 1.0


def test_predict_proba_alignment_uses_model_classes(tmp_path):
    # model.classes_ order is authoritative; metadata must map by class id.
    img_path = _make_image(tmp_path)
    # classes_ are non-zero-based and non-contiguous
    model = ProbClassifier(classes=[2, 7, 1], probabilities=[[0.1, 0.7, 0.2]])
    meta = _valid_metadata(
        class_names=None,
        class_label_map={"1": "one", "2": "two", "7": "seven"},
    )
    # Remove class_names=None cleanly
    del meta["class_names"]
    result = _predict_with(model, meta, img_path, tmp_path, name="mapped.joblib")

    pred = result["predictions"][0]
    # highest probability is index 1 => class 7 => label "seven"
    assert pred["label"] == "seven"
    assert pred["confidence"] == pytest.approx(0.7)


def test_invalid_probability_output_raises(tmp_path):
    img_path = _make_image(tmp_path)

    # probabilities outside [0,1]
    bad = ProbClassifier(classes=["healthy", "rust"], probabilities=[[1.2, -0.2]])
    meta = _valid_metadata()
    with pytest.raises(ValueError) as exc:
        _predict_with(bad, meta, img_path, tmp_path, name="bad_prob.joblib")
    assert "probability" in str(exc.value).lower() or "outside [0, 1]" in str(exc.value).lower()


def test_nonfinite_probability_output_raises(tmp_path):
    img_path = _make_image(tmp_path)
    bad = ProbClassifier(classes=["healthy", "rust"], probabilities=[[np.nan, 1.0]])
    meta = _valid_metadata()
    with pytest.raises(ValueError) as exc:
        _predict_with(bad, meta, img_path, tmp_path, name="nan_prob.joblib")
    assert "finite" in str(exc.value).lower()


def test_probability_row_sum_mismatch_raises(tmp_path):
    img_path = _make_image(tmp_path)
    bad = ProbClassifier(classes=["healthy", "rust"], probabilities=[[0.2, 0.2]])
    meta = _valid_metadata()
    with pytest.raises(ValueError) as exc:
        _predict_with(bad, meta, img_path, tmp_path, name="sum_prob.joblib")
    assert "sum" in str(exc.value).lower()


# --- C04: class mapping ---

def test_ambiguous_class_names_order_rejected(tmp_path):
    # Same length as model.classes_ but different values/order -> must be rejected without map.
    img_path = _make_image(tmp_path)
    model = ProbClassifier(classes=[1, 2, 3], probabilities=[[0.1, 0.2, 0.7]])
    meta = _valid_metadata(class_names=["three", "one", "two"])
    with pytest.raises(ValueError) as exc:
        _predict_with(model, meta, img_path, tmp_path, name="ambiguous.joblib")
    assert "class_label_map" in str(exc.value) or "differs" in str(exc.value).lower()


def test_incomplete_class_label_map_rejected(tmp_path):
    img_path = _make_image(tmp_path)
    model = ProbClassifier(classes=[1, 2, 3], probabilities=[[0.1, 0.2, 0.7]])
    meta = _valid_metadata(class_label_map={"1": "one", "2": "two"})  # missing 3
    del meta["class_names"]
    with pytest.raises(ValueError) as exc:
        _predict_with(model, meta, img_path, tmp_path, name="incomplete_map.joblib")
    assert "missing" in str(exc.value).lower()


def test_duplicate_class_label_map_values_rejected(tmp_path):
    img_path = _make_image(tmp_path)
    model = ProbClassifier(classes=[1, 2], probabilities=[[0.4, 0.6]])
    meta = _valid_metadata(class_label_map={"1": "same", "2": "same"})
    del meta["class_names"]
    with pytest.raises(ValueError) as exc:
        _predict_with(model, meta, img_path, tmp_path, name="dup_map.joblib")
    assert "duplicate" in str(exc.value).lower()


def test_string_class_labels_with_predict_proba(tmp_path):
    img_path = _make_image(tmp_path)
    model = ProbClassifier(
        classes=["Apple___Black_rot", "Apple___healthy", "Tomato___Leaf_Mold"],
        probabilities=[[0.05, 0.90, 0.05]],
    )
    meta = _valid_metadata(
        class_names=["Apple___Black_rot", "Apple___healthy", "Tomato___Leaf_Mold"],
    )
    result = _predict_with(model, meta, img_path, tmp_path, name="string_classes.joblib")
    pred = result["predictions"][0]
    assert pred["label"] == "Apple___healthy"
    assert pred["confidence"] == pytest.approx(0.90)


def test_class_names_identical_to_model_classes_accepted(tmp_path):
    img_path = _make_image(tmp_path)
    model = ProbClassifier(classes=[1, 2, 3], probabilities=[[0.7, 0.2, 0.1]])
    # class_names identical to model.classes_ values/order is unambiguous.
    meta = _valid_metadata(class_names=[1, 2, 3])
    result = _predict_with(model, meta, img_path, tmp_path, name="identical_classes.joblib")
    pred = result["predictions"][0]
    assert pred["label"] == "1"
    assert pred["confidence"] == pytest.approx(0.7)


def test_class_label_map_overrides_display_but_preserves_alignment(tmp_path):
    # Model classes are in a non-trivial order; mapping must follow model.classes_.
    img_path = _make_image(tmp_path)
    model = ProbClassifier(classes=["b", "a", "c"], probabilities=[[0.1, 0.8, 0.1]])
    meta = _valid_metadata(
        class_label_map={"a": "Label-A", "b": "Label-B", "c": "Label-C"},
    )
    del meta["class_names"]
    result = _predict_with(model, meta, img_path, tmp_path, name="map_alignment.joblib")
    pred = result["predictions"][0]
    # Index 1 is highest prob => model.classes_[1] == "a" => "Label-A"
    assert pred["label"] == "Label-A"
    assert pred["confidence"] == pytest.approx(0.8)
