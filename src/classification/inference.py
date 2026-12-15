"""Inference entry point for the EcoVision forest-cover classification project (A2).

Contract (see docs/INTERFACE_CONTRACT.md):
- Exposes `predict(input_data, *, model_path=None, metadata_path=None)`.
- Accepts a single record (dict), a batch (list[dict]), or a pandas.DataFrame.
- Returns a dict with project/model_name/predictions/n (and probabilities when supported).
- Raises FileNotFoundError when the trained artifact or required metadata is missing.
- Raises ValueError/TypeError for invalid input or invalid metadata.

Two accepted input encodings (documented explicitly):

1. **Model-encoded records** — every key of ``metadata.feature_names`` (the 54
   encoded Covertype features, one-hot indicator groups already expanded) is
   present; rows are passed to the model as-is in the declared order.
2. **User-facing geographical records** — realistic inputs: the 10 continuous
   cartographic measurements (``Elevation``, ``Aspect``, ... with their units
   and valid ranges) plus a single ``Wilderness_Area`` choice and a single
   ``Soil_Type`` choice (integer id or documented name). The conversion to the
   54 encoded features is performed by
   ``src.classification.features.encode_user_record`` (explicit one-hot
   expansion, validated ranges) and documented in
   ``metadata.json.input_schema.user_facing``.

No trained model is shipped in A0. This module becomes fully operational once A2
produces `models/classification/best_model.joblib` and `models/classification/metadata.json`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import json

from src.classification import features as feature_schema

PROJECT_NAME = "classification"
EXPECTED_TASK_TYPES = {"classification", "multiclass_classification"}
DEFAULT_MODEL_PATH = Path("models/classification/best_model.joblib")
DEFAULT_METADATA_PATH = Path("models/classification/metadata.json")


def _repo_root() -> Path:
    # src/classification/inference.py -> src/classification -> src -> repo root
    return Path(__file__).resolve().parents[2]


def _resolve_path(path: str | Path | None, default: Path) -> Path:
    if path is None:
        return _repo_root() / default
    p = Path(path)
    return p if p.is_absolute() else (_repo_root() / p)


def _load_metadata(metadata_path: Path) -> dict[str, Any]:
    if not metadata_path.exists():
        raise FileNotFoundError(
            "Classification metadata file not found. "
            f"Expected: {metadata_path}. "
            "A2 must export 'models/classification/metadata.json' alongside the trained model "
            "(see docs/INTERFACE_CONTRACT.md)."
        )
    try:
        with metadata_path.open("r", encoding="utf-8") as f:
            metadata = json.load(f)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Classification metadata file is not valid JSON: {metadata_path}. "
            "Re-export metadata.json from the A2 training workflow."
        ) from exc
    if not isinstance(metadata, dict):
        raise ValueError(
            f"Classification metadata must be a JSON object/dict: {metadata_path}."
        )
    return metadata


def _require_non_empty_string(metadata: dict[str, Any], field: str) -> str:
    value = metadata.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"Metadata field '{field}' is required and must be a non-empty string."
        )
    return value


def _require_dict(metadata: dict[str, Any], field: str) -> dict[str, Any]:
    value = metadata.get(field)
    if not isinstance(value, dict):
        raise ValueError(f"Metadata field '{field}' is required and must be an object/dict.")
    return value


def _require_feature_names(metadata: dict[str, Any]) -> list[str]:
    feature_names = metadata.get("feature_names")
    if not isinstance(feature_names, list) or not feature_names:
        raise ValueError(
            "Metadata field 'feature_names' is required and must be a non-empty list of strings."
        )
    cleaned: list[str] = []
    seen: set[str] = set()
    for index, name in enumerate(feature_names):
        if not isinstance(name, str) or not name.strip():
            raise ValueError(
                f"Metadata field 'feature_names[{index}]' must be a non-empty string."
            )
        if name in seen:
            raise ValueError(
                f"Metadata field 'feature_names' contains a duplicate feature: {name!r}."
            )
        seen.add(name)
        cleaned.append(name)
    return cleaned


def _validate_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    project = _require_non_empty_string(metadata, "project")
    if project != PROJECT_NAME:
        raise ValueError(
            f"Metadata project mismatch: expected {PROJECT_NAME!r}, got {project!r}."
        )

    task_type = _require_non_empty_string(metadata, "task_type")
    if task_type not in EXPECTED_TASK_TYPES:
        raise ValueError(
            "Metadata task_type mismatch: expected one of "
            f"{sorted(EXPECTED_TASK_TYPES)!r}, got {task_type!r}."
        )

    _require_non_empty_string(metadata, "model_name")
    _require_non_empty_string(metadata, "target")
    _require_feature_names(metadata)
    _require_dict(metadata, "input_schema")
    _require_dict(metadata, "output_schema")

    # Class mapping info must be present (validated fully when model.classes_ is known).
    has_class_names = isinstance(metadata.get("class_names"), list) and len(metadata.get("class_names")) > 0
    has_class_label_map = isinstance(metadata.get("class_label_map"), dict) and len(metadata.get("class_label_map")) > 0
    if not has_class_names and not has_class_label_map:
        raise ValueError(
            "Metadata must provide 'class_names' (list) or 'class_label_map' (object) "
            "for classification inference."
        )
    return metadata


def _normalize_input(input_data: Any):
    """Return a pandas.DataFrame for model input and the original record count."""
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "pandas is required for classification inference. Install project dependencies first."
        ) from exc

    if isinstance(input_data, pd.DataFrame):
        if input_data.empty:
            raise ValueError("input_data DataFrame is empty.")
        return input_data.copy(), len(input_data)

    if isinstance(input_data, dict):
        if not input_data:
            raise ValueError("input_data dict is empty.")
        return pd.DataFrame([input_data]), 1

    if isinstance(input_data, list):
        if not input_data:
            raise ValueError("input_data list is empty.")
        if not all(isinstance(row, dict) for row in input_data):
            raise TypeError("When input_data is a list, every item must be a dict record.")
        return pd.DataFrame(input_data), len(input_data)

    raise TypeError(
        "input_data must be a dict, list[dict], or pandas.DataFrame for tabular classification inference."
    )


def _to_jsonable(value: Any) -> Any:
    """Convert numpy/scalar values to plain Python types for JSON-safe output."""
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return value


def _class_key(value: Any) -> str:
    """Stable string key for comparing class identifiers across JSON/numpy/python types."""
    value = _to_jsonable(value)
    return str(value)


def _resolve_class_labels(metadata: dict[str, Any], model_classes: list[Any]) -> list[str]:
    """Resolve display labels in model.classes_ order.

    Rules (C04):
    - model.classes_ ordering is authoritative.
    - If class_label_map is provided, it must explicitly map every model class.
    - If class_names is provided without class_label_map, it is accepted only when it
      is identical to model.classes_ (same values in same order). A same-length list
      with different values is ambiguous and rejected.
    """
    if not model_classes:
        raise ValueError("Model classes are empty; cannot resolve class labels.")

    model_keys = [_class_key(c) for c in model_classes]
    if len(set(model_keys)) != len(model_keys):
        raise ValueError("Model classes contain duplicate identifiers.")

    class_label_map = metadata.get("class_label_map")
    if class_label_map is not None:
        if not isinstance(class_label_map, dict) or not class_label_map:
            raise ValueError(
                "Metadata field 'class_label_map' must be a non-empty object mapping class IDs to labels."
            )
        # Normalize keys to strings for lookup.
        normalized_map: dict[str, str] = {}
        for raw_key, raw_label in class_label_map.items():
            key = _class_key(raw_key)
            if not isinstance(raw_label, str) or not raw_label.strip():
                raise ValueError(
                    f"class_label_map value for key {raw_key!r} must be a non-empty string label."
                )
            if key in normalized_map:
                raise ValueError(f"class_label_map contains duplicate key after normalization: {key!r}.")
            normalized_map[key] = raw_label

        unknown = [k for k in normalized_map if k not in set(model_keys)]
        if unknown:
            raise ValueError(
                "class_label_map contains keys that do not match model.classes_: "
                f"{unknown}. Model classes: {model_classes!r}"
            )
        missing = [c for c, k in zip(model_classes, model_keys) if k not in normalized_map]
        if missing:
            raise ValueError(
                "class_label_map is missing entries for model.classes_: "
                f"{missing!r}. Every model class must be mapped explicitly."
            )

        labels = [normalized_map[k] for k in model_keys]
        if len(set(labels)) != len(labels):
            raise ValueError("class_label_map produces duplicate display labels, which is ambiguous.")
        return labels

    class_names = metadata.get("class_names")
    if isinstance(class_names, list) and class_names:
        if len(class_names) != len(model_classes):
            raise ValueError(
                "Metadata 'class_names' length does not match model.classes_. "
                f"len(class_names)={len(class_names)}, len(model.classes_)={len(model_classes)}."
            )
        # Accept only when class_names is identical to model.classes_ (same IDs/order).
        names_as_keys = [_class_key(n) for n in class_names]
        if names_as_keys != model_keys:
            raise ValueError(
                "Metadata 'class_names' differs from model.classes_ ordering/values. "
                "Provide an explicit 'class_label_map' mapping each model class ID to its "
                "human-readable label. "
                f"model.classes_={model_classes!r}, class_names={class_names!r}"
            )
        # Identity mapping: use the class_names values as labels (stringified consistently).
        return [str(n) if not isinstance(n, str) else n for n in class_names]

    raise ValueError(
        "Metadata must provide 'class_label_map' or 'class_names' compatible with model.classes_."
    )


def _validate_probabilities(probabilities: Any, model_classes: list[Any]) -> list[list[float]]:
    """Validate predict_proba output and return plain Python rows."""
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "numpy is required for classification inference. Install project dependencies first."
        ) from exc

    arr = np.asarray(probabilities)
    if arr.ndim != 2:
        raise ValueError(
            f"predict_proba must return a 2D array; got shape {arr.shape!r}."
        )
    if arr.shape[1] != len(model_classes):
        raise ValueError(
            "predict_proba column count does not match model.classes_. "
            f"got {arr.shape[1]} columns but {len(model_classes)} classes."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("predict_proba returned non-finite values (NaN/Inf).")
    if np.any(arr < 0.0) or np.any(arr > 1.0):
        raise ValueError("predict_proba returned values outside [0, 1].")
    row_sums = arr.sum(axis=1)
    if not np.all(np.isclose(row_sums, 1.0, atol=1e-6)):
        raise ValueError(
            "predict_proba rows do not sum to 1 within tolerance. "
            f"Row sums: {row_sums.tolist()!r}"
        )
    return [[float(v) for v in row] for row in arr]


def _encode_user_facing_frame(frame: "Any", metadata: dict[str, Any]) -> "Any":
    """Convert a user-facing DataFrame into the 54 encoded model features.

    The conversion is explicit: ``features.encode_user_record`` expands the
    Wilderness_Area / Soil_Type choices into one-hot indicator columns and
    validates continuous values against the ranges recorded in
    ``metadata.input_schema.continuous_feature_ranges`` (when present).
    """
    import pandas as pd

    input_schema = metadata.get("input_schema", {})
    raw_ranges = input_schema.get("continuous_feature_ranges") if isinstance(input_schema, dict) else None
    ranges: dict[str, tuple[float, float]] | None = None
    if isinstance(raw_ranges, dict):
        try:
            ranges = {
                str(name): (float(bounds[0]), float(bounds[1]))
                for name, bounds in raw_ranges.items()
            }
        except (TypeError, KeyError, IndexError, ValueError) as exc:
            raise ValueError(
                "metadata.input_schema.continuous_feature_ranges is malformed; "
                "expected {feature_name: [min, max]}."
            ) from exc

    records = frame.to_dict(orient="records")
    encoded_rows = [
        feature_schema.encode_user_record(record, feature_ranges=ranges)
        for record in records
    ]
    return pd.DataFrame(
        encoded_rows, columns=list(feature_schema.FEATURE_COLUMNS), index=frame.index
    )


def predict(
    input_data: Any,
    *,
    model_path: str | Path | None = None,
    metadata_path: str | Path | None = None,
) -> dict[str, Any]:
    """Predict forest-cover class(es) for the given input record(s).

    Parameters
    ----------
    input_data:
        One record (dict), a batch (list[dict]), or a pandas.DataFrame.
        Records may be model-encoded (all 54 ``metadata.feature_names`` keys)
        or user-facing (10 continuous measurements + ``Wilderness_Area`` +
        ``Soil_Type`` choices — converted explicitly to the encoded schema,
        see module docstring).
    model_path:
        Optional override for the serialized model artifact path.
    metadata_path:
        Optional override for the metadata JSON path.

    Returns
    -------
    dict
        {
          "project": "classification",
          "model_name": <str>,
          "predictions": [<label>, ...],
          "n": <int>,
          "probabilities": [<dict label->prob>, ...]   # only when predict_proba is available
        }
    """
    resolved_model_path = _resolve_path(model_path, DEFAULT_MODEL_PATH)
    resolved_metadata_path = _resolve_path(metadata_path, DEFAULT_METADATA_PATH)

    if not resolved_model_path.exists():
        raise FileNotFoundError(
            "Classification model artifact not found. "
            f"Expected: {resolved_model_path}. "
            "Train the A2 notebook and export the best model to "
            "'models/classification/best_model.joblib' (see docs/INTERFACE_CONTRACT.md)."
        )

    metadata = _validate_metadata(_load_metadata(resolved_metadata_path))
    frame, n_records = _normalize_input(input_data)

    feature_names = _require_feature_names(metadata)
    missing = [name for name in feature_names if name not in frame.columns]
    if missing:
        # Attempt the documented user-facing -> encoded conversion
        # (10 continuous measurements + Wilderness_Area + Soil_Type choices).
        if feature_schema.is_user_facing(frame.columns):
            frame = _encode_user_facing_frame(frame, metadata)
            missing = [name for name in feature_names if name not in frame.columns]
        if missing:
            raise ValueError(
                "Missing required feature(s) for classification inference: "
                f"{missing}. Expected feature_names in order: {feature_names}. "
                "Alternatively provide a user-facing record with the continuous "
                "features plus 'Wilderness_Area' and 'Soil_Type' choices "
                "(see metadata.json.input_schema.user_facing)."
            )
    frame = frame[feature_names]

    try:
        import joblib
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "joblib is required for classification inference. Install project dependencies first."
        ) from exc

    model = joblib.load(resolved_model_path)
    preds = model.predict(frame)

    if not hasattr(model, "classes_"):
        raise ValueError(
            "Classification model must expose 'classes_' for safe class-label alignment."
        )
    model_classes = [_to_jsonable(c) for c in list(model.classes_)]
    labels = _resolve_class_labels(metadata, model_classes)
    class_id_to_label = {
        _class_key(class_id): label for class_id, label in zip(model_classes, labels)
    }

    predicted_labels: list[str] = []
    for raw_pred in list(preds):
        pred_value = _to_jsonable(raw_pred)
        key = _class_key(pred_value)
        if key not in class_id_to_label:
            raise ValueError(
                f"Model prediction {pred_value!r} is not present in model.classes_ {model_classes!r}."
            )
        predicted_labels.append(class_id_to_label[key])

    result: dict[str, Any] = {
        "project": PROJECT_NAME,
        "model_name": metadata["model_name"],
        "predictions": predicted_labels,
        "n": n_records,
    }

    if hasattr(model, "predict_proba"):
        proba_rows = _validate_probabilities(model.predict_proba(frame), model_classes)
        result["probabilities"] = [
            {label: score for label, score in zip(labels, row)}
            for row in proba_rows
        ]

    return result
