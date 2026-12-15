"""Inference entry point for the EcoVision air-pollution regression project (A1).

Contract (see docs/INTERFACE_CONTRACT.md):
- Exposes ``predict(input_data, *, model_path=None, metadata_path=None)``.
- Accepts a single record (dict), a batch (list[dict]), or a pandas.DataFrame.
- Returns a dict with project/model_name/predictions/n.
- Raises FileNotFoundError when the trained artifact or required metadata is missing.
- Raises ValueError/TypeError for invalid input or invalid metadata.

Two accepted input shapes
-------------------------
1. **Raw observation records** (the documented A1 user-facing schema,
   ``metadata.json -> input_schema``, produced by
   ``src/regression/features.RAW_INPUT_SCHEMA``): current observations at the
   forecast issuance time plus exactly 168 consecutive hourly history records.
   The module engineers the model features with the *same* code used in
   training (``src/regression/features``) and never invents a missing lag
   observation.

2. **Already engineered feature rows** containing every name in
   ``metadata.json -> feature_names``.  This is the shape produced by the
   notebook itself and is what the A0 foundation contract tests exercise.

Missing/malformed metadata, unknown stations, short or non-consecutive
history, and wrong input types all fail with the contracted exception types.
No training, no downloads and no side effects happen at import time.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import json

PROJECT_NAME = "regression"
EXPECTED_TASK_TYPE = "regression"
DEFAULT_MODEL_PATH = Path("models/regression/best_model.joblib")
DEFAULT_METADATA_PATH = Path("models/regression/metadata.json")


def _repo_root() -> Path:
    # src/regression/inference.py -> src/regression -> src -> repo root
    return Path(__file__).resolve().parents[2]


def _resolve_path(path: str | Path | None, default: Path) -> Path:
    if path is None:
        return _repo_root() / default
    p = Path(path)
    return p if p.is_absolute() else (_repo_root() / p)


def _load_metadata(metadata_path: Path) -> dict[str, Any]:
    if not metadata_path.exists():
        raise FileNotFoundError(
            "Regression metadata file not found. "
            f"Expected: {metadata_path}. "
            "A1 must export 'models/regression/metadata.json' alongside the trained model "
            "(see docs/INTERFACE_CONTRACT.md)."
        )
    try:
        with metadata_path.open("r", encoding="utf-8") as f:
            metadata = json.load(f)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Regression metadata file is not valid JSON: {metadata_path}. "
            "Re-export metadata.json from the A1 training workflow."
        ) from exc
    if not isinstance(metadata, dict):
        raise ValueError(
            f"Regression metadata must be a JSON object/dict: {metadata_path}."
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
    if task_type != EXPECTED_TASK_TYPE:
        raise ValueError(
            f"Metadata task_type mismatch: expected {EXPECTED_TASK_TYPE!r}, got {task_type!r}."
        )

    _require_non_empty_string(metadata, "model_name")
    _require_non_empty_string(metadata, "target")
    _require_feature_names(metadata)
    _require_dict(metadata, "input_schema")
    _require_dict(metadata, "output_schema")
    return metadata


def _normalize_input(input_data: Any) -> list[dict[str, Any]]:
    """Return the input as a list of record dicts (original order preserved)."""
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover - dependency is required
        raise ImportError(
            "pandas is required for regression inference. Install project dependencies first."
        ) from exc

    if isinstance(input_data, pd.DataFrame):
        if input_data.empty:
            raise ValueError("input_data DataFrame is empty.")
        return input_data.to_dict(orient="records")

    if isinstance(input_data, dict):
        if not input_data:
            raise ValueError("input_data dict is empty.")
        return [input_data]

    if isinstance(input_data, list):
        if not input_data:
            raise ValueError("input_data list is empty.")
        if not all(isinstance(row, dict) for row in input_data):
            raise TypeError("When input_data is a list, every item must be a dict record.")
        return list(input_data)

    raise TypeError(
        "input_data must be a dict, list[dict], or pandas.DataFrame for tabular regression inference."
    )


def _is_engineered_record(record: dict[str, Any], feature_names: list[str]) -> bool:
    """True when the record already carries every engineered model feature."""
    return all(name in record for name in feature_names)


def _records_to_feature_frame(records: list[dict[str, Any]], feature_names: list[str]):
    """Build the model input frame from raw or already-engineered records."""
    import pandas as pd

    if _is_engineered_record(records[0], feature_names):
        frame = pd.DataFrame(records)
        missing = [name for name in feature_names if name not in frame.columns]
        if missing:
            raise ValueError(
                "Missing required feature(s) for regression inference: "
                f"{missing}. Expected feature_names in order: {feature_names}"
            )
        return frame[feature_names]

    # Raw path: engineer features with the training feature definitions.
    from . import features as F

    engineered_rows = []
    for position, record in enumerate(records):
        try:
            engineered_rows.append(F.engineer_raw_record(record).to_dict())
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"Invalid raw inference record at index {position}: {exc}") from exc
    frame = pd.DataFrame(engineered_rows)

    missing = [name for name in feature_names if name not in frame.columns]
    if missing:
        raise ValueError(
            "Engineered features do not cover metadata.feature_names: "
            f"{missing}. The exported metadata and the feature module are out of sync."
        )
    unknown = [name for name in frame.columns if name not in feature_names]
    if unknown:
        # Not fatal: extra engineered features are simply dropped, but the model
        # must receive exactly the declared feature order.
        pass
    return frame[feature_names]


def predict(
    input_data: Any,
    *,
    model_path: str | Path | None = None,
    metadata_path: str | Path | None = None,
) -> dict[str, Any]:
    """Predict the one-hour-ahead PM2.5 concentration for the given record(s).

    Parameters
    ----------
    input_data:
        One raw record (dict), a batch (list[dict]), a pandas.DataFrame of raw
        records, or a batch of already engineered feature rows.
    model_path:
        Optional override for the serialized model artifact path.
    metadata_path:
        Optional override for the metadata JSON path.

    Returns
    -------
    dict
        {
          "project": "regression",
          "model_name": <str>,
          "predictions": [<float>, ...],   # ug/m3, one per input record
          "n": <int>
        }
    """
    resolved_model_path = _resolve_path(model_path, DEFAULT_MODEL_PATH)
    resolved_metadata_path = _resolve_path(metadata_path, DEFAULT_METADATA_PATH)

    if not resolved_model_path.exists():
        raise FileNotFoundError(
            "Regression model artifact not found. "
            f"Expected: {resolved_model_path}. "
            "Train the A1 notebook and export the best model to "
            "'models/regression/best_model.joblib' (see docs/INTERFACE_CONTRACT.md)."
        )

    metadata = _validate_metadata(_load_metadata(resolved_metadata_path))
    records = _normalize_input(input_data)
    feature_names = _require_feature_names(metadata)
    frame = _records_to_feature_frame(records, feature_names)

    try:
        import joblib
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "joblib is required for regression inference. Install project dependencies first."
        ) from exc

    model = joblib.load(resolved_model_path)
    preds = model.predict(frame)

    return {
        "project": PROJECT_NAME,
        "model_name": metadata["model_name"],
        "predictions": [float(value) for value in list(preds)],
        "n": len(records),
    }
