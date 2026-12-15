"""Input validation tests for the A2 inference contract.

Covers invalid user-facing input (types, missing keys, unknown choices,
out-of-range values), the explicit conversion path, and contract error types.
"""

from __future__ import annotations

import importlib
import json

import joblib
import numpy as np
import pytest
from sklearn.dummy import DummyClassifier

from src.classification.features import (
    CONTINUOUS_FEATURES,
    FEATURE_COLUMNS,
    SOIL_TYPE_NAMES,
    WILDERNESS_AREA_NAMES,
    encode_user_record,
    is_user_facing,
)


# --------------------------------------------------------------------------
# encode_user_record (conversion layer, no artifact needed)
# --------------------------------------------------------------------------
VALID_RECORD = {
    "Elevation": 2596,
    "Aspect": 51,
    "Slope": 3,
    "Horizontal_Distance_To_Hydrology": 258,
    "Vertical_Distance_To_Hydrology": 0,
    "Horizontal_Distance_To_Roadways": 510,
    "Hillshade_9am": 221,
    "Hillshade_Noon": 239,
    "Hillshade_3pm": 148,
    "Horizontal_Distance_To_Fire_Points": 627,
    "Wilderness_Area": 1,
    "Soil_Type": 29,
}


def test_encode_user_record_produces_valid_one_hot_output():
    encoded = encode_user_record(VALID_RECORD)
    assert list(encoded) == FEATURE_COLUMNS
    assert sum(encoded[f"Wilderness_Area_{i}"] for i in range(1, 5)) == 1
    assert encoded["Wilderness_Area_1"] == 1
    assert sum(encoded[f"Soil_Type_{i}"] for i in range(1, 41)) == 1
    assert encoded["Soil_Type_29"] == 1
    assert encoded["Elevation"] == 2596


def test_encode_accepts_names_and_ids_for_choices():
    by_name = encode_user_record(
        {**VALID_RECORD, "Wilderness_Area": "Rawah Wilderness Area",
         "Soil_Type": "Cathedral family - Rock outcrop complex, extremely stony"}
    )
    assert by_name["Wilderness_Area_1"] == 1
    assert by_name["Soil_Type_1"] == 1
    by_prefix = encode_user_record({**VALID_RECORD, "Wilderness_Area": "Comanche"})
    assert by_prefix["Wilderness_Area_3"] == 1


def test_encode_rejects_missing_soil_type():
    record = {k: v for k, v in VALID_RECORD.items() if k != "Soil_Type"}
    with pytest.raises(ValueError, match="Soil_Type"):
        encode_user_record(record)


def test_encode_rejects_missing_continuous_feature():
    record = {k: v for k, v in VALID_RECORD.items() if k != "Elevation"}
    with pytest.raises(ValueError, match="Elevation"):
        encode_user_record(record)


def test_encode_rejects_non_numeric_continuous_value():
    with pytest.raises(TypeError, match="Elevation"):
        encode_user_record({**VALID_RECORD, "Elevation": "high"})


def test_encode_rejects_non_finite_value():
    with pytest.raises(ValueError, match="finite"):
        encode_user_record({**VALID_RECORD, "Slope": float("nan")})


def test_encode_rejects_unknown_choice_name():
    with pytest.raises(ValueError, match="Wilderness_Area"):
        encode_user_record({**VALID_RECORD, "Wilderness_Area": "Mordor"})
    with pytest.raises(ValueError, match="Soil_Type"):
        encode_user_record({**VALID_RECORD, "Soil_Type": 99})


def test_encode_rejects_out_of_range_when_ranges_supplied():
    ranges = {"Elevation": [1859, 3858]}
    with pytest.raises(ValueError, match="outside the valid range"):
        encode_user_record({**VALID_RECORD, "Elevation": 99999}, feature_ranges=ranges)


def test_encode_rejects_unknown_extra_keys():
    with pytest.raises(ValueError, match="Unrecognized"):
        encode_user_record({**VALID_RECORD, "temperatur": 12.0})


def test_is_user_facing_heuristic():
    assert is_user_facing(VALID_RECORD.keys()) is True
    assert is_user_facing(["Elevation", "Aspect"]) is True
    assert is_user_facing(FEATURE_COLUMNS) is False
    assert is_user_facing(["f1", "f2"]) is False


def test_choice_tables_are_complete():
    assert len(WILDERNESS_AREA_NAMES) == 4
    assert len(SOIL_TYPE_NAMES) == 40
    assert len(CONTINUOUS_FEATURES) == 10


# --------------------------------------------------------------------------
# predict() error contract with fixture artifacts
# --------------------------------------------------------------------------
def _fixture(tmp_path, feature_names, metadata_overrides=None):
    mod = importlib.import_module("src.classification.inference")
    model = DummyClassifier(strategy="most_frequent")
    model.fit([[1, 2], [3, 4]], ["a", "b"])
    model_path = tmp_path / "model.joblib"
    joblib.dump(model, model_path)
    meta = {
        "project": "classification",
        "task_type": "multiclass_classification",
        "model_name": "Fixture",
        "target": "Cover_Type",
        "feature_names": feature_names,
        "class_names": ["a", "b"],
        "input_schema": {"type": "tabular"},
        "output_schema": {"predictions": "list[label]", "n": "int"},
    }
    meta.update(metadata_overrides or {})
    meta_path = tmp_path / "metadata.json"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    return mod, model_path, meta_path


def test_predict_missing_feature_raises_value_error(tmp_path):
    mod, model_path, meta_path = _fixture(tmp_path, ["f1", "f2"])
    with pytest.raises(ValueError, match="Missing required feature"):
        mod.predict({"f1": 1}, model_path=model_path, metadata_path=meta_path)


def test_predict_rejects_wrong_container_type(tmp_path):
    mod, model_path, meta_path = _fixture(tmp_path, ["f1", "f2"])
    with pytest.raises(TypeError):
        mod.predict(42, model_path=model_path, metadata_path=meta_path)


def test_predict_user_facing_path_used_when_encoded_keys_missing(tmp_path):
    """A user-facing record triggers the documented conversion, then the
    missing-features error still names the model schema (conversion cannot
    invent model features that the fixture metadata declares)."""
    mod, model_path, meta_path = _fixture(tmp_path, ["f1", "f2"])
    with pytest.raises(ValueError, match="Missing required feature"):
        mod.predict(VALID_RECORD, model_path=model_path, metadata_path=meta_path)
