"""Real-artifact contract tests: metadata schema, class mapping, inference parity.

These tests run against the exported A2 artifacts
(``models/classification/best_model.joblib`` + ``metadata.json``) and the
verified raw payload. They skip with a clear reason when the artifacts have
not been produced yet (the raw data and the trained model are not committed
as large payloads — see ``data/forest_cover/README.md`` and the A2 handoff).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
METADATA_PATH = REPO_ROOT / "models" / "classification" / "metadata.json"
MODEL_PATH = REPO_ROOT / "models" / "classification" / "best_model.joblib"
RAW_PATH = REPO_ROOT / "data" / "forest_cover" / "raw" / "covtype.data"

artifacts_skip = pytest.mark.skipif(
    not (METADATA_PATH.exists() and MODEL_PATH.exists()),
    reason="A2 artifacts not exported yet (models/classification/*)",
)
data_skip = pytest.mark.skipif(
    not RAW_PATH.exists(),
    reason="Covertype raw payload not acquired",
)


def _load_metadata() -> dict:
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------
# metadata.json contract
# --------------------------------------------------------------------------
@artifacts_skip
def test_metadata_required_fields():
    meta = _load_metadata()
    for field in ("project", "task_type", "model_name", "target",
                  "feature_names", "class_names", "class_label_map",
                  "input_schema", "output_schema", "metrics",
                  "training_source_revision", "dataset_manifest"):
        assert field in meta, f"metadata missing required field {field!r}"
    assert meta["project"] == "classification"
    assert meta["task_type"] == "multiclass_classification"
    assert len(meta["feature_names"]) == 54
    assert len(set(meta["feature_names"])) == 54
    assert all(isinstance(name, str) and name for name in meta["feature_names"])


@artifacts_skip
def test_metadata_class_mapping_is_complete_and_ordered():
    import joblib

    meta = _load_metadata()
    model = joblib.load(MODEL_PATH)
    model_classes = [str(c) for c in model.classes_]
    label_map = meta["class_label_map"]
    # class_label_map must cover every model class exactly once
    assert set(label_map.keys()) == set(model_classes)
    assert len(set(label_map.values())) == len(model_classes)
    # class_names is only allowed to be identical to model.classes_
    assert [str(c) for c in meta["class_names"]] == model_classes
    # predictions resolve through the map
    assert set(label_map.values()) == {
        "Spruce/Fir", "Lodgepole Pine", "Ponderosa Pine", "Cottonwood/Willow",
        "Aspen", "Douglas-fir", "Krummholz",
    }


@artifacts_skip
def test_metadata_input_schema_documents_user_facing_contract():
    meta = _load_metadata()
    schema = meta["input_schema"]
    assert "continuous_feature_ranges" in schema
    ranges = schema["continuous_feature_ranges"]
    assert len(ranges) == 10
    for name, bounds in ranges.items():
        assert len(bounds) == 2 and bounds[0] < bounds[1], name

    user_facing = schema["user_facing"]
    assert "wilderness_area" in user_facing
    assert "soil_type" in user_facing
    assert "conversion" in user_facing
    assert len(user_facing["wilderness_area"]["choices"]) == 4
    assert len(user_facing["soil_type"]["choices"]) == 40
    assert user_facing.get("examples"), "at least one real dataset example required"


@artifacts_skip
def test_metadata_metrics_cover_validation_and_test():
    metrics = _load_metadata()["metrics"]
    assert "validation" in metrics and "test" in metrics
    for split in ("validation", "test"):
        for key in ("accuracy", "macro_f1", "weighted_f1", "balanced_accuracy"):
            assert key in metrics[split], f"{split}.{key} missing"
            assert 0.0 <= metrics[split][key] <= 1.0


@artifacts_skip
def test_model_artifact_is_loadable_and_predicts():
    import joblib
    import pandas as pd

    meta = _load_metadata()
    model = joblib.load(MODEL_PATH)
    assert hasattr(model, "predict") and hasattr(model, "classes_")
    row = pd.DataFrame(
        [[2596, 51, 3, 258, 0, 510, 221, 239, 148, 627] + [1, 0, 0, 0]
         + [0] * 9 + [1] + [0] * 30],
        columns=meta["feature_names"],
    )
    pred = model.predict(row)
    assert len(pred) == 1
    assert str(pred[0]) in meta["class_label_map"]


# --------------------------------------------------------------------------
# inference module against the real artifacts
# --------------------------------------------------------------------------
@artifacts_skip
def test_predict_returns_contract_output_with_probabilities():
    import importlib

    mod = importlib.import_module("src.classification.inference")
    result = mod.predict(_user_facing_example())
    assert result["project"] == "classification"
    assert result["n"] == 1
    assert len(result["predictions"]) == 1
    assert result["model_name"]
    if "probabilities" in result:
        probs = result["probabilities"][0]
        assert abs(sum(probs.values()) - 1.0) < 1e-6
        assert all(0.0 <= v <= 1.0 for v in probs.values())


@artifacts_skip
@data_skip
def test_user_facing_and_encoded_predictions_match():
    """Identical record through both accepted encodings must agree."""
    import importlib

    import pandas as pd

    from src.classification.data import load_covertype
    from src.classification.features import FEATURE_COLUMNS, TARGET_COLUMN

    mod = importlib.import_module("src.classification.inference")
    frame = load_covertype()
    row = frame.iloc[12345]
    encoded = {name: int(row[name]) for name in FEATURE_COLUMNS}
    user_facing = _row_to_user_facing(row)

    result_encoded = mod.predict(encoded)
    result_user = mod.predict(user_facing)
    assert result_encoded["predictions"] == result_user["predictions"]
    if "probabilities" in result_encoded:
        assert result_encoded["probabilities"] == result_user["probabilities"]


@artifacts_skip
@data_skip
def test_fresh_process_inference_parity():
    """A brand-new Python process must reproduce the in-process prediction."""
    import importlib

    from src.classification.data import load_covertype
    from src.classification.features import TARGET_COLUMN

    mod = importlib.import_module("src.classification.inference")
    frame = load_covertype()
    sample_rows = [frame.iloc[i] for i in (0, 4242, 300000, 581011)]
    batch = [_row_to_user_facing(row) for row in sample_rows]
    in_process = mod.predict(batch)

    code = (
        "import json, sys; "
        "sys.path.insert(0, r'" + str(REPO_ROOT) + "'); "
        "from src.classification.inference import predict; "
        "print(json.dumps(predict(json.loads(sys.argv[1]))))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code, json.dumps(batch)],
        capture_output=True, text=True, cwd=str(REPO_ROOT), timeout=300,
    )
    assert proc.returncode == 0, proc.stderr
    fresh = json.loads(proc.stdout)
    assert fresh["predictions"] == in_process["predictions"]
    assert fresh["n"] == in_process["n"]
    assert fresh.get("probabilities") == in_process.get("probabilities")


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _row_to_user_facing(row) -> dict:
    from src.classification.features import (
        CONTINUOUS_FEATURES,
        SOIL_FEATURES,
        WILDERNESS_FEATURES,
    )

    record = {name: int(row[name]) for name in CONTINUOUS_FEATURES}
    wa = [i for i, name in enumerate(WILDERNESS_FEATURES, start=1) if int(row[name]) == 1]
    soil = [i for i, name in enumerate(SOIL_FEATURES, start=1) if int(row[name]) == 1]
    assert len(wa) == 1 and len(soil) == 1
    record["Wilderness_Area"] = wa[0]
    record["Soil_Type"] = soil[0]
    return record


def _user_facing_example() -> dict:
    return {
        "Elevation": 2596, "Aspect": 51, "Slope": 3,
        "Horizontal_Distance_To_Hydrology": 258,
        "Vertical_Distance_To_Hydrology": 0,
        "Horizontal_Distance_To_Roadways": 510,
        "Hillshade_9am": 221, "Hillshade_Noon": 239, "Hillshade_3pm": 148,
        "Horizontal_Distance_To_Fire_Points": 627,
        "Wilderness_Area": 1, "Soil_Type": 29,
    }
