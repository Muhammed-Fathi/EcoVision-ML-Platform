"""Leakage-safe data loading and target construction for A1.

Problem definition
------------------
Predict the PM2.5 concentration of monitoring station *s* exactly one hour ahead:

    target(s, t) = PM2.5 observed at (station s, time t + 1 hour)

The forecast **issuance timestamp** is ``t``.  Every feature used for a row must be
computable from information available at ``t`` (current observations + history).

Units (from the official UCI attribute description for dataset id 501):
    PM2.5 / PM10 / SO2 / NO2 / CO / O3  -> ug/m^3
    TEMP / DEWP                          -> degree Celsius
    PRES                                 -> hPa
    RAIN                                 -> mm
    WSPM                                 -> m/s
    wd                                   -> wind direction (categorical)
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "air_quality" / "raw"
MANIFEST_PATH = REPO_ROOT / "data" / "air_quality" / "manifest.json"

POLLUTANT_COLUMNS = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]
MET_COLUMNS = ["TEMP", "PRES", "DEWP", "RAIN", "wd", "WSPM"]
RAW_COLUMNS = (
    ["No", "year", "month", "day", "hour"]
    + POLLUTANT_COLUMNS
    + MET_COLUMNS
    + ["station"]
)

TARGET_COLUMN = "target_pm25_next_hour"
ISSUANCE_COLUMN = "issuance_ts"
# Timestamp of the observation that *carries* the label.  It is maintained
# explicitly (never inferred from a row position) so that partition boundaries
# and CV folds can be enforced on target time, not just on issuance time.
TARGET_TIMESTAMP_COLUMN = "target_timestamp"
HORIZON_HOURS = 1

EXPECTED_TOTAL_RECORDS = 420_768
EXPECTED_STATIONS = [
    "Aotizhongxin",
    "Changping",
    "Dingling",
    "Dongsi",
    "Guanyuan",
    "Gucheng",
    "Huairou",
    "Nongzhanguan",
    "Shunyi",
    "Tiantan",
    "Wanliu",
    "Wanshouxigong",
]


class DatasetMissingError(FileNotFoundError):
    """Raised when the raw dataset payload has not been acquired yet."""


def raw_dir() -> Path:
    return RAW_DIR


def payload_available() -> bool:
    """True when the verified raw payload is present on disk."""
    if not RAW_DIR.exists():
        return False
    return len(list(RAW_DIR.rglob("PRSA_Data_*.csv"))) == 12


def require_payload() -> None:
    if payload_available():
        return
    raise DatasetMissingError(
        "Raw air-quality payload not found under data/air_quality/raw/. "
        "Acquire it first:\n"
        "    python scripts/download_air_quality.py\n"
        "or, with an owner-supplied archive:\n"
        "    python scripts/download_air_quality.py "
        "--from-local-archive /path/to/PRSA2017_Data_20130301-20170228.zip"
    )


def load_raw() -> pd.DataFrame:
    """Load and concatenate the 12 station CSV files into one frame.

    Returns a frame with the exact official column set plus a parsed
    ``issuance_ts`` datetime column.  No cleaning is performed here — data
    quality investigation happens in the notebook so that before/after counts
    are visible.
    """
    require_payload()
    files = sorted(RAW_DIR.rglob("PRSA_Data_*.csv"))
    if len(files) != 12:
        raise DatasetMissingError(
            f"Expected 12 station CSV files under {RAW_DIR}, found {len(files)}."
        )
    frames = []
    for path in files:
        frame = pd.read_csv(path)
        missing = [c for c in RAW_COLUMNS if c not in frame.columns]
        if missing:
            raise ValueError(f"{path.name} is missing expected columns: {missing}")
        frames.append(frame[RAW_COLUMNS].copy())
    df = pd.concat(frames, ignore_index=True)
    df["issuance_ts"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
    df = df.sort_values(["station", "issuance_ts"], kind="mergesort").reset_index(drop=True)
    return df


def verify_hourly_grid(df: pd.DataFrame) -> dict:
    """Verify every station occupies a gap-free hourly grid (no silent shifts).

    This is the precondition that makes ``shift(1)`` an exact one-hour shift:
    without it a row-wise shift could silently cross a temporal gap.
    """
    report: dict = {"stations": {}, "all_hourly_and_gap_free": True}
    for station, group in df.groupby("station", sort=True):
        ts = group["issuance_ts"]
        diffs = ts.diff().dropna()
        gap_free = bool((diffs == pd.Timedelta(hours=1)).all())
        duplicates = int(ts.duplicated().sum())
        report["stations"][station] = {
            "rows": int(len(group)),
            "first": str(ts.iloc[0]),
            "last": str(ts.iloc[-1]),
            "gap_free_hourly": gap_free,
            "duplicate_timestamps": duplicates,
            "max_gap_hours": float(diffs.max() / pd.Timedelta(hours=1)) if len(diffs) else 0.0,
        }
        if not gap_free or duplicates:
            report["all_hourly_and_gap_free"] = False
    return report


def build_target(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Attach the one-hour-ahead target using station-wise exact-time alignment.

    The target for station *s* at issuance time *t* is the observed PM2.5 of the
    same station at *t + 1 hour*.  The alignment is performed **within station**
    and the hour difference is asserted, so a row-wise shift can never cross a
    station boundary or a temporal gap.

    Returns (frame, stats).  Rows whose target timestamp does not exist (the
    final hour of each station) receive a NaN target and are dropped later by
    the eligibility rules — the target is never imputed.
    """
    grid = verify_hourly_grid(df)
    if not grid["all_hourly_and_gap_free"]:
        bad = [
            s for s, r in grid["stations"].items()
            if not r["gap_free_hourly"] or r["duplicate_timestamps"]
        ]
        raise ValueError(
            "Station series are not a gap-free hourly grid: "
            f"{bad}. A row-wise shift would not equal exactly one hour."
        )

    out = df.copy()
    out = out.sort_values(["station", "issuance_ts"], kind="mergesort")
    grouped = out.groupby("station", sort=False)
    out[TARGET_COLUMN] = grouped["PM2.5"].shift(-HORIZON_HOURS)
    # Explicit target timestamp: the time of the observation that carries the
    # label.  Kept (not dropped) so split/CV boundaries can be enforced on it.
    out[TARGET_TIMESTAMP_COLUMN] = grouped["issuance_ts"].shift(-HORIZON_HOURS)

    # Assert the shift really is exactly one hour for every surviving row.
    delta = out[TARGET_TIMESTAMP_COLUMN] - out[ISSUANCE_COLUMN]
    has_next_ts = out[TARGET_TIMESTAMP_COLUMN].notna()
    valid = out[TARGET_COLUMN].notna()
    if not bool((delta[valid] == pd.Timedelta(hours=HORIZON_HOURS)).all()):
        raise AssertionError("Target alignment is not exactly one hour on all labelled rows.")
    # A label implies its target_timestamp; the timestamp may exist while the
    # observation itself is missing (those rows are excluded by eligibility,
    # never imputed).
    if not bool((valid <= has_next_ts).all()):
        raise AssertionError(
            "every observed label must carry a target_timestamp (t + 1h)."
        )

    stats = {
        "horizon_hours": HORIZON_HOURS,
        "target_column": TARGET_COLUMN,
        "target_timestamp_column": TARGET_TIMESTAMP_COLUMN,
        "target_timestamp_rule": "target_timestamp = issuance_ts + 1h (asserted on every labelled row)",
        "rows_before_target": int(len(out)),
        "rows_without_target_timestamp": int((~has_next_ts).sum()),
        "rows_missing_target_label": int(out[TARGET_COLUMN].isna().sum()),
        "rows_missing_label_reasons": {
            "no_t_plus_1h_timestamp_in_series": int((~has_next_ts).sum()),
            "pm25_at_t_plus_1h_observed_is_nan": int((has_next_ts & out[TARGET_COLUMN].isna()).sum()),
        },
        "alignment_check": "all labelled rows are exactly +1h within station",
        "grid_report": grid,
    }
    return out.reset_index(drop=True), stats
