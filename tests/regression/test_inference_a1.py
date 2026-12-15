"""A1 inference tests: raw input contract, history rules and fresh-process parity."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from src.regression import features as F

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = REPO_ROOT / "models" / "regression" / "best_model.joblib"
METADATA = REPO_ROOT / "models" / "regression" / "metadata.json"
PARITY_FILE = REPO_ROOT / "results" / "regression" / "parity_predictions.json"
RAW_PAYLOAD_PRESENT = bool(list((REPO_ROOT / "data" / "air_quality" / "raw").rglob("PRSA_Data_*.csv")))

ARTIFACTS_READY = ARTIFACT.exists() and METADATA.exists()
needs_artifacts = pytest.mark.skipif(
    not ARTIFACTS_READY, reason="A1 model artifact/metadata not exported yet"
)
needs_parity = pytest.mark.skipif(
    not (ARTIFACTS_READY and PARITY_FILE.exists()),
    reason="parity fixture results/regression/parity_predictions.json not produced yet",
)
needs_payload = pytest.mark.skipif(
    not RAW_PAYLOAD_PRESENT, reason="raw payload not acquired in this checkout"
)


def _history_from_payload(station: str, issuance, n_hours: int = F.HISTORY_HOURS) -> list[dict]:
    """Build a real 168-hour history window from the acquired dataset."""
    import pandas as pd

    from src.regression import data as D

    raw = D.load_raw()
    group = raw[raw["station"] == station].sort_values("issuance_ts")
    window = group[group["issuance_ts"] < issuance].tail(n_hours)
    assert len(window) == n_hours, "history window must be complete"
    return [
        {
            "timestamp": row["issuance_ts"].strftime("%Y-%m-%d %H:%M:%S"),
            "pm25": None if pd.isna(row["PM2.5"]) else float(row["PM2.5"]),
            "pm10": None if pd.isna(row["PM10"]) else float(row["PM10"]),
        }
        for _, row in window.iterrows()
    ]


def _raw_record(station: str = "Aotizhongxin", issuance_str: str = "2015-06-01 12:00:00") -> dict:
    import pandas as pd

    from src.regression import data as D

    issuance = pd.Timestamp(issuance_str)
    raw = D.load_raw()
    row = raw[(raw["station"] == station) & (raw["issuance_ts"] == issuance)].iloc[0]
    return {
        "station": station,
        "timestamp": issuance_str,
        "pm25": None if pd.isna(row["PM2.5"]) else float(row["PM2.5"]),
        "pm10": None if pd.isna(row["PM10"]) else float(row["PM10"]),
        "so2": None if pd.isna(row["SO2"]) else float(row["SO2"]),
        "no2": None if pd.isna(row["NO2"]) else float(row["NO2"]),
        "co": None if pd.isna(row["CO"]) else float(row["CO"]),
        "o3": None if pd.isna(row["O3"]) else float(row["O3"]),
        "temp": None if pd.isna(row["TEMP"]) else float(row["TEMP"]),
        "pres": None if pd.isna(row["PRES"]) else float(row["PRES"]),
        "dewp": None if pd.isna(row["DEWP"]) else float(row["DEWP"]),
        "rain": None if pd.isna(row["RAIN"]) else float(row["RAIN"]),
        "wspm": None if pd.isna(row["WSPM"]) else float(row["WSPM"]),
        "wd": None if pd.isna(row["wd"]) else str(row["wd"]),
        "history": _history_from_payload(station, issuance),
    }


# --------------------------------------------------------------------------
# Raw input validation (no artifacts required)
# --------------------------------------------------------------------------

def test_raw_record_missing_field_raises_value_error():
    from src.regression import inference

    record = {"station": "Aotizhongxin", "timestamp": "2015-06-01 12:00:00"}
    with pytest.raises(ValueError, match="missing required field"):
        F.engineer_raw_record(record)


def test_unknown_station_raises_value_error():
    record = {
        "station": "Nowhere", "timestamp": "2015-06-01 12:00:00",
        "pm25": 10, "pm10": 10, "so2": 1, "no2": 1, "co": 1, "o3": 1,
        "temp": 1, "pres": 1, "dewp": 1, "rain": 0, "wspm": 1, "wd": "N",
        "history": [],
    }
    with pytest.raises(ValueError, match="Unknown station"):
        F.engineer_raw_record(record)


def test_short_history_is_rejected_not_fabricated():
    record = {
        "station": "Aotizhongxin", "timestamp": "2015-06-01 12:00:00",
        "pm25": 10, "pm10": 10, "so2": 1, "no2": 1, "co": 1, "o3": 1,
        "temp": 1, "pres": 1, "dewp": 1, "rain": 0, "wspm": 1, "wd": "N",
        "history": [{"timestamp": "2015-06-01 11:00:00", "pm25": 9, "pm10": 9}],
    }
    with pytest.raises(ValueError, match="exactly 168 consecutive hourly records"):
        F.engineer_raw_record(record)


def test_non_consecutive_history_is_rejected():
    import datetime as dt

    issuance = dt.datetime(2015, 6, 1, 12, 0, 0)
    history = [
        {
            "timestamp": (issuance - dt.timedelta(hours=k)).strftime("%Y-%m-%d %H:%M:%S"),
            "pm25": 10.0,
            "pm10": 10.0,
        }
        for k in range(F.HISTORY_HOURS, 0, -1)
    ]
    # Break the hourly cadence in the middle (duplicate of the next position).
    history[5]["timestamp"] = history[6]["timestamp"]
    record = {
        "station": "Aotizhongxin", "timestamp": "2015-06-01 12:00:00",
        "pm25": 10, "pm10": 10, "so2": 1, "no2": 1, "co": 1, "o3": 1,
        "temp": 1, "pres": 1, "dewp": 1, "rain": 0, "wspm": 1, "wd": "N",
        "history": history,
    }
    with pytest.raises(ValueError, match="does not match the required hourly position"):
        F.engineer_raw_record(record)


def test_bad_timestamp_format_raises_value_error():
    record = {
        "station": "Aotizhongxin", "timestamp": "not-a-date",
        "pm25": 10, "pm10": 10, "so2": 1, "no2": 1, "co": 1, "o3": 1,
        "temp": 1, "pres": 1, "dewp": 1, "rain": 0, "wspm": 1, "wd": "N",
        "history": [],
    }
    with pytest.raises(ValueError, match="Invalid timestamp"):
        F.engineer_raw_record(record)


def test_engineered_features_cover_declared_feature_names():
    """Engineered output must contain exactly the documented feature schema."""
    assert set(F.FEATURE_COLUMNS) == set(F.NUMERIC_FEATURES) | set(F.CATEGORICAL_FEATURES)
    assert len(F.FEATURE_COLUMNS) == len(set(F.FEATURE_COLUMNS))
    assert all(isinstance(name, str) and name for name in F.FEATURE_COLUMNS)


# --------------------------------------------------------------------------
# Artifact-backed behaviour (skipped until the notebook exports artifacts)
# --------------------------------------------------------------------------

@needs_payload
@needs_artifacts
def test_predict_accepts_raw_record_with_real_history():
    from src.regression import inference

    record = _raw_record()
    result = inference.predict(record)
    assert result["project"] == "regression"
    assert result["n"] == 1
    assert len(result["predictions"]) == 1
    assert isinstance(result["predictions"][0], float)
    assert result["predictions"][0] == result["predictions"][0]  # not NaN


@needs_payload
@needs_artifacts
def test_predict_raw_batch_matches_single_calls():
    from src.regression import inference

    records = [
        _raw_record("Aotizhongxin", "2015-06-01 12:00:00"),
        _raw_record("Dongsi", "2016-01-15 08:00:00"),
    ]
    batch = inference.predict(records)
    singles = [inference.predict(r)["predictions"][0] for r in records]
    assert batch["n"] == 2
    # RandomForest accumulates per-tree contributions with n_jobs=2, so the order of
    # floating-point additions is scheduling dependent. Batch and single predictions
    # must therefore agree to round-off rather than bit-for-bit.
    assert batch["predictions"] == pytest.approx(singles, rel=1e-12, abs=1e-9)


@needs_parity
def test_fresh_process_prediction_parity():
    """Predictions computed in a brand-new interpreter must match the notebook."""
    fixture = json.loads(PARITY_FILE.read_text(encoding="utf-8"))
    assert fixture["inputs"], "parity fixture must contain at least one input"

    code = (
        "import json,sys;"
        "sys.path.insert(0, {root!r});"
        "from src.regression import inference;"
        "fixture=json.load(open({path!r}));"
        "out=[inference.predict(item['input'])['predictions'][0] for item in fixture['inputs']];"
        "print(json.dumps(out))"
    ).format(root=str(REPO_ROOT), path=str(PARITY_FILE))
    completed = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=str(REPO_ROOT),
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    fresh_predictions = json.loads(completed.stdout.strip().splitlines()[-1])
    expected = [item["notebook_prediction"] for item in fixture["inputs"]]
    assert len(fresh_predictions) == len(expected)
    for fresh, notebook in zip(fresh_predictions, expected):
        assert fresh == pytest.approx(notebook, rel=1e-9, abs=1e-9)
