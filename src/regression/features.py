"""Leakage-safe feature engineering for A1 one-hour-ahead PM2.5 forecasting.

Design rules (enforced by tests in ``tests/regression/``)
---------------------------------------------------------
* Every feature of a row is computed from information available at the
  **forecast issuance timestamp** ``t``: current observations plus history
  strictly at or before ``t``.
* Lag features are built **within station** using exact hourly positions.
* Rolling windows are **trailing** (``center=False`` is the pandas default) and
  end at ``t`` — never centred, never forward-looking.
* No backward filling from future observations, no cross-station leakage, no
  full-dataset fitted transformation (imputation/scaling/encoding lives inside
  the sklearn pipeline and is fitted on training data only).

Both the notebook training path and ``src/regression/inference.py`` call the
same functions, which keeps training and serving feature definitions identical.
"""

from __future__ import annotations

import datetime as _dt
from typing import Any

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Feature definition
# --------------------------------------------------------------------------

HISTORY_HOURS = 168  # 7 days of hourly history required at issuance time

PM25_LAG_HOURS = (1, 2, 3, 6, 12, 24, 48, 72, 168)
PM25_ROLL_WINDOWS = (6, 24, 168)
PM25_ROLL_STD_WINDOWS = (24, 168)

RAW_NUMERIC_AT_ISSUANCE = [
    "pm25_t",
    "pm10_t",
    "so2_t",
    "no2_t",
    "co_t",
    "o3_t",
    "temp_t",
    "pres_t",
    "dewp_t",
    "rain_t",
    "wspm_t",
]

TIME_NUMERIC = ["hour_sin", "hour_cos", "month_sin", "month_cos", "is_weekend"]

PM25_LAG_FEATURES = [f"pm25_lag{h}" for h in PM25_LAG_HOURS]
PM25_ROLL_FEATURES = (
    [f"pm25_rollmean{w}" for w in PM25_ROLL_WINDOWS]
    + [f"pm25_rollstd{w}" for w in PM25_ROLL_STD_WINDOWS]
    + ["pm25_rollmin24", "pm25_rollmax24"]
)
PM10_FEATURES = ["pm10_lag1", "pm10_rollmean24"]

NUMERIC_FEATURES: list[str] = (
    RAW_NUMERIC_AT_ISSUANCE + TIME_NUMERIC + PM25_LAG_FEATURES + PM25_ROLL_FEATURES + PM10_FEATURES
)

CATEGORICAL_FEATURES: list[str] = ["station", "wd", "season"]

FEATURE_COLUMNS: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

SEASON_BY_MONTH = {
    12: "winter", 1: "winter", 2: "winter",
    3: "spring", 4: "spring", 5: "spring",
    6: "summer", 7: "summer", 8: "summer",
    9: "autumn", 10: "autumn", 11: "autumn",
}
SEASONS = ["winter", "spring", "summer", "autumn"]

WIND_DIRECTIONS = [
    "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
    "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW",
]

STATIONS = [
    "Aotizhongxin", "Changping", "Dingling", "Dongsi", "Guanyuan", "Gucheng",
    "Huairou", "Nongzhanguan", "Shunyi", "Tiantan", "Wanliu", "Wanshouxigong",
]


# --------------------------------------------------------------------------
# Feature builders (shared by training and inference)
# --------------------------------------------------------------------------

def add_time_features(frame: pd.DataFrame, ts_column: str = "issuance_ts") -> pd.DataFrame:
    """Add deterministic calendar features derived only from the issuance time."""
    out = frame.copy()
    ts = pd.to_datetime(out[ts_column])
    hour = ts.dt.hour.astype("int16")
    month = ts.dt.month.astype("int16")
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    out["month_sin"] = np.sin(2 * np.pi * month / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * month / 12.0)
    out["is_weekend"] = (ts.dt.dayofweek >= 5).astype("int8")
    out["season"] = month.map(SEASON_BY_MONTH).astype("object")
    return out


def add_lag_and_rolling_features(
    frame: pd.DataFrame,
    station_column: str = "station",
    ts_column: str = "issuance_ts",
) -> pd.DataFrame:
    """Add causal lag / trailing-rolling features computed per station.

    The frame must be sorted by ``(station, issuance_ts)``; the function
    re-sorts defensively so ordering can never introduce future information.
    """
    out = frame.sort_values([station_column, ts_column], kind="mergesort").reset_index(drop=True)
    grouped = out.groupby(station_column, sort=False)

    for hours in PM25_LAG_HOURS:
        out[f"pm25_lag{hours}"] = grouped["PM2.5"].shift(hours)

    for window in PM25_ROLL_WINDOWS:
        out[f"pm25_rollmean{window}"] = grouped["PM2.5"].transform(
            lambda s, w=window: s.rolling(w, min_periods=1, center=False).mean()
        )
    for window in PM25_ROLL_STD_WINDOWS:
        out[f"pm25_rollstd{window}"] = grouped["PM2.5"].transform(
            lambda s, w=window: s.rolling(w, min_periods=2, center=False).std()
        )
    out["pm25_rollmin24"] = grouped["PM2.5"].transform(
        lambda s: s.rolling(24, min_periods=1, center=False).min()
    )
    out["pm25_rollmax24"] = grouped["PM2.5"].transform(
        lambda s: s.rolling(24, min_periods=1, center=False).max()
    )

    out["pm10_lag1"] = grouped["PM10"].shift(1)
    out["pm10_rollmean24"] = grouped["PM10"].transform(
        lambda s: s.rolling(24, min_periods=1, center=False).mean()
    )

    # Position inside the station series — used to require full history.
    out["history_position"] = grouped.cumcount()
    return out


def rename_raw_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Map official column names onto the documented feature names."""
    out = frame.copy()
    mapping = {
        "PM2.5": "pm25_t",
        "PM10": "pm10_t",
        "SO2": "so2_t",
        "NO2": "no2_t",
        "CO": "co_t",
        "O3": "o3_t",
        "TEMP": "temp_t",
        "PRES": "pres_t",
        "DEWP": "dewp_t",
        "RAIN": "rain_t",
        "WSPM": "wspm_t",
    }
    return out.rename(columns=mapping)


def build_feature_frame(frame: pd.DataFrame, ts_column: str = "issuance_ts") -> pd.DataFrame:
    """Full training-side feature construction (causal, station-isolated).

    Order matters: lag/rolling features are computed against the official
    ``PM2.5`` / ``PM10`` column names first, then columns are renamed to the
    documented feature names, then calendar features are appended.
    """
    out = add_lag_and_rolling_features(frame, ts_column=ts_column)
    out = rename_raw_columns(out)
    out = add_time_features(out, ts_column=ts_column)
    return out


def eligible_history_mask(frame: pd.DataFrame, history_hours: int = HISTORY_HOURS) -> pd.Series:
    """True where the row has at least ``history_hours`` prior hourly observations.

    Rows without full history are excluded instead of being padded, so no lag
    observation is ever invented.
    """
    return frame["history_position"] >= history_hours


# --------------------------------------------------------------------------
# Raw inference input schema (documented separately from engineered features)
# --------------------------------------------------------------------------

# Keys every history entry must state explicitly (null allowed, absence not).
HISTORY_ITEM_FIELDS = ("timestamp", "pm25", "pm10")

RAW_INPUT_SCHEMA: dict[str, Any] = {
    "schema_name": "a1_raw_observation_record_v1",
    "description": (
        "One raw forecast record for station s issued at time t. It contains the "
        "observations available at issuance plus the trailing hourly history needed "
        "to reproduce the engineered training features. The model target is the "
        "PM2.5 observation for the same station at t + 1 hour."
    ),
    "fields": {
        "station": {
            "type": "string",
            "required": True,
            "allowed_values": STATIONS,
            "description": "Monitoring station identifier (leakage-free categorical feature).",
        },
        "timestamp": {
            "type": "string",
            "format": "YYYY-MM-DD HH:MM:SS (or ISO-8601)",
            "required": True,
            "description": "Forecast issuance timestamp t (Beijing local time, UTC+8).",
        },
        "pm25": {"type": "number|null", "unit": "ug/m3", "required": True,
                 "description": "PM2.5 at t (missing observations may be null)."},
        "pm10": {"type": "number|null", "unit": "ug/m3", "required": True},
        "so2": {"type": "number|null", "unit": "ug/m3", "required": True},
        "no2": {"type": "number|null", "unit": "ug/m3", "required": True},
        "co": {"type": "number|null", "unit": "ug/m3", "required": True},
        "o3": {"type": "number|null", "unit": "ug/m3", "required": True},
        "temp": {"type": "number|null", "unit": "degree Celsius", "required": True},
        "pres": {"type": "number|null", "unit": "hPa", "required": True},
        "dewp": {"type": "number|null", "unit": "degree Celsius", "required": True},
        "rain": {"type": "number|null", "unit": "mm", "required": True},
        "wspm": {"type": "number|null", "unit": "m/s", "required": True},
        "wd": {"type": "string|null", "required": True,
               "allowed_values": WIND_DIRECTIONS + [None],
               "description": "Wind direction category at t."},
        "history": {
            "type": "list[object]",
            "required": True,
            "min_items": HISTORY_HOURS,
            "max_items": HISTORY_HOURS,
            "description": (
                f"Exactly {HISTORY_HOURS} consecutive hourly records strictly before t, "
                "oldest first, ending at t - 1h. Each item: "
                "{timestamp, pm25, pm10} with null allowed for missing observations. "
                "Missing history must never be fabricated by the caller or the service."
            ),
            "item_fields": {
                "timestamp": {"type": "string", "format": "YYYY-MM-DD HH:MM:SS"},
                "pm25": {"type": "number|null", "unit": "ug/m3"},
                "pm10": {"type": "number|null", "unit": "ug/m3"},
            },
        },
    },
    "target_definition": "target = PM2.5(station, t + 1 hour), units ug/m3",
    "engineered_feature_schema": {
        "location": "metadata.json -> feature_names",
        "description": (
            "Exact ordered list of engineered features consumed by the saved model "
            "pipeline. Produced from this raw record by "
            "src/regression/features.build_feature_frame(); never invented."
        ),
    },
}


# The dataset timeline is Beijing local time (UTC+8, no DST since 1991).
BEIJING_UTC_OFFSET = _dt.timedelta(hours=8)
BEIJING_TZ_NAME = "Asia/Shanghai (UTC+8)"
HOURLY_ALIGNMENT_ERROR = (
    "{field} {value!r} is not aligned to the hourly grid: minute={minute}, "
    "second={second}, microsecond={microsecond}. Timestamps must land exactly on the "
    "hour (Beijing local time, UTC+8)."
)


def _to_beijing_naive(value: Any, field: str = "timestamp") -> _dt.datetime:
    """Normalise a timestamp to naive Beijing local time on the hourly grid.

    Timezone-aware inputs are **converted** to UTC+8 (never silently stripped):
    dropping the offset would silently shift the record by up to 26 hours and
    would misalign both the issuance hour and the whole 168-hour history.
    Naive inputs are assumed to already be Beijing local time, as documented in
    ``RAW_INPUT_SCHEMA``.  Nonzero minutes/seconds/microseconds are rejected —
    the pipeline is defined on an exact hourly grid.
    """
    if isinstance(value, pd.Timestamp):
        ts: Any = value
    elif isinstance(value, _dt.datetime):
        ts = pd.Timestamp(value)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError(
                f"Invalid timestamp {value!r}; expected 'YYYY-MM-DD HH:MM:SS' or ISO-8601."
            )
        try:
            ts = pd.Timestamp(_dt.datetime.fromisoformat(text))
        except ValueError as exc:
            raise ValueError(
                f"Invalid timestamp {value!r}; expected 'YYYY-MM-DD HH:MM:SS' or ISO-8601."
            ) from exc
    else:
        raise TypeError(
            f"{field} must be a string or datetime, got {type(value).__name__}."
        )

    if pd.isna(ts):
        raise ValueError(f"Invalid timestamp {value!r}; value is NaT/NaN.")

    if ts.tzinfo is not None:
        # Convert, do not discard: UTC+8 is the dataset's local timeline.
        ts = ts.tz_convert("Asia/Shanghai").tz_localize(None)

    ts = ts.to_pydatetime()
    if ts.minute or ts.second or ts.microsecond:
        raise ValueError(
            HOURLY_ALIGNMENT_ERROR.format(
                field=field,
                value=value,
                minute=ts.minute,
                second=ts.second,
                microsecond=ts.microsecond,
            )
        )
    return ts


def _parse_timestamp(value: Any, field: str = "timestamp") -> _dt.datetime:
    """Parse one timestamp; see :func:`_to_beijing_naive` for the rules."""
    return _to_beijing_naive(value, field=field)


def _require_numeric(value: Any, field: str) -> float | None:
    """Validate one optional numeric observation (None stays None)."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(
            f"{field} must be a number or null, got {type(value).__name__} "
            f"({value!r}). Missing observations must be explicit nulls, never "
            "strings or absent keys."
        )
    number = float(value)
    if not np.isfinite(number):
        raise ValueError(f"{field} must be finite, got {value!r}.")
    return number


def engineer_raw_record(record: dict[str, Any]) -> pd.Series:
    """Convert one raw inference record into the engineered feature vector.

    Uses exactly the same feature code as training.  Raises ``ValueError`` /
    ``TypeError`` when the record is malformed or when the required history is
    missing — missing lag observations are never fabricated.
    """
    if not isinstance(record, dict):
        raise TypeError("raw record must be a dict.")

    required_fields = [
        "station", "timestamp", "pm25", "pm10", "so2", "no2", "co", "o3",
        "temp", "pres", "dewp", "rain", "wspm", "wd", "history",
    ]
    missing = [f for f in required_fields if f not in record]
    if missing:
        raise ValueError(
            f"Raw inference record is missing required field(s): {missing}. "
            "See metadata.json -> input_schema for the raw input schema."
        )

    station = record["station"]
    if station not in STATIONS:
        raise ValueError(
            f"Unknown station {station!r}. Allowed values: {STATIONS}."
        )

    # Timestamp rules (C02): hourly alignment enforced, timezone offsets
    # converted to Beijing local time rather than silently discarded.
    issuance = _parse_timestamp(record["timestamp"], field="timestamp")

    history = record["history"]
    if not isinstance(history, list):
        raise TypeError("history must be a list of hourly records.")
    if len(history) != HISTORY_HOURS:
        raise ValueError(
            f"history must contain exactly {HISTORY_HOURS} consecutive hourly records "
            f"(t-{HISTORY_HOURS}h .. t-1h); received {len(history)}. "
            "Missing lag observations must not be fabricated."
        )

    expected = [
        issuance - _dt.timedelta(hours=k) for k in range(HISTORY_HOURS, 0, -1)
    ]
    rows = []
    for index, item in enumerate(history):
        if not isinstance(item, dict):
            raise TypeError(f"history[{index}] must be a dict with timestamp/pm25/pm10.")
        absent = [key for key in HISTORY_ITEM_FIELDS if key not in item]
        if absent:
            raise ValueError(
                f"history[{index}] is missing required key(s) {absent}. Every history "
                "entry must state timestamp, pm25 and pm10 explicitly — use null for a "
                "missing observation; an absent key is never treated as an observation."
            )
        item_ts = _parse_timestamp(
            item["timestamp"], field=f"history[{index}].timestamp"
        )
        if item_ts != expected[index]:
            raise ValueError(
                f"history[{index}] timestamp {item_ts} does not match the required "
                f"hourly position {expected[index]} (history must be consecutive and "
                "end exactly one hour before the issuance timestamp)."
            )
        rows.append(
            {
                "issuance_ts": item_ts,
                "PM2.5": _require_numeric(item["pm25"], f"history[{index}].pm25"),
                "PM10": _require_numeric(item["pm10"], f"history[{index}].pm10"),
                "station": station,
                "wd": record.get("wd"),
            }
        )

    current = {
        "pm25": "PM2.5", "pm10": "PM10", "so2": "SO2", "no2": "NO2",
        "co": "CO", "o3": "O3", "temp": "TEMP", "pres": "PRES",
        "dewp": "DEWP", "rain": "RAIN", "wspm": "WSPM",
    }
    current_values = {
        column: _require_numeric(record[key], key) for key, column in current.items()
    }
    rows.append(
        {
            "issuance_ts": issuance,
            **current_values,
            "station": station,
            "wd": record.get("wd"),
        }
    )

    frame = pd.DataFrame(rows)
    engineered = build_feature_frame(frame, ts_column="issuance_ts")
    last = engineered.iloc[-1]

    # The final row always has full history by construction; guard anyway.
    if int(last["history_position"]) < HISTORY_HOURS:
        raise ValueError("Insufficient history to engineer lag features.")

    values = {}
    for name in FEATURE_COLUMNS:
        value = last[name]
        if isinstance(value, (np.floating, np.integer)):
            value = value.item()
        values[name] = value
    return pd.Series(values, dtype=object)
