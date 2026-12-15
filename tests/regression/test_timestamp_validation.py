"""C02: inference timestamp validation.

Rules under test (central review A1-CP04-R1):

* timezone offsets are never silently discarded — aware inputs are converted to
  Beijing local time (UTC+8) and then used as the internal representation;
* every timestamp must land exactly on the hour (no minutes/seconds/microseconds);
* history timestamps must be exactly consecutive and end one hour before the
  issuance timestamp;
* required history keys and numeric values are validated — an absent key is
  never treated as an observation.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pytest

from src.regression import features as F
from src.regression import features as features

STATION = "Aotizhongxin"
ISSUANCE = dt.datetime(2015, 6, 1, 12, 0, 0)


def _record(**overrides) -> dict:
    """A complete, valid raw record with a genuine 168-hour history."""
    history = [
        {
            "timestamp": (ISSUANCE - dt.timedelta(hours=k)).strftime("%Y-%m-%d %H:%M:%S"),
            "pm25": 100.0 + k,
            "pm10": 150.0 + k,
        }
        for k in range(F.HISTORY_HOURS, 0, -1)
    ]
    record = {
        "station": STATION,
        "timestamp": ISSUANCE.strftime("%Y-%m-%d %H:%M:%S"),
        "pm25": 120.0, "pm10": 180.0, "so2": 5.0, "no2": 30.0,
        "co": 800.0, "o3": 40.0, "temp": 25.0, "pres": 1000.0,
        "dewp": 15.0, "rain": 0.0, "wspm": 2.5, "wd": "SE",
        "history": history,
    }
    record.update(overrides)
    return record


# ---------------------------------------------------------------------------
# Positive: parsing, timezone conversion, hourly alignment
# ---------------------------------------------------------------------------

def test_naive_hourly_timestamp_is_accepted():
    assert F._parse_timestamp("2015-06-01 12:00:00") == ISSUANCE


def test_utc_offset_is_converted_to_beijing_not_discarded():
    # 04:00 UTC == 12:00 Beijing (UTC+8).  Stripping the offset would give 04:00.
    assert F._parse_timestamp("2015-06-01T04:00:00+00:00") == ISSUANCE
    assert F._parse_timestamp("2015-06-01T12:00:00+08:00") == ISSUANCE
    assert F._parse_timestamp("2015-06-01T04:00:00Z") == ISSUANCE


def test_negative_offset_is_converted_to_beijing():
    # 20:00 at UTC-4 == 04:00+1d Beijing.
    # 20:00 at UTC-4 == 00:00 UTC (Jun 2) == 08:00 Beijing (Jun 2).
    assert F._parse_timestamp("2015-06-01T20:00:00-04:00") == dt.datetime(2015, 6, 2, 8, 0, 0)


def test_aware_datetime_and_timestamp_inputs_are_converted():
    aware = dt.datetime(2015, 6, 1, 4, 0, 0, tzinfo=dt.timezone.utc)
    assert F._parse_timestamp(aware) == ISSUANCE
    import pandas as pd

    aware_ts = pd.Timestamp("2015-06-01 04:00:00", tz="UTC")
    assert F._parse_timestamp(aware_ts) == ISSUANCE


def test_timezone_aware_record_produces_identical_features():
    """A record expressed in UTC must engineer to the same feature vector."""
    naive = _record()
    # Same record expressed in UTC: Beijing 11:00 == 03:00 UTC.
    utc_record = _record(timestamp="2015-06-01T04:00:00+00:00")
    utc_record["history"] = [
        {
            "timestamp": (
                (ISSUANCE - dt.timedelta(hours=k))
                .replace(tzinfo=dt.timezone(dt.timedelta(hours=8)))
                .astimezone(dt.timezone.utc)
                .strftime("%Y-%m-%dT%H:%M:%S+00:00")
            ),
            "pm25": item["pm25"],
            "pm10": item["pm10"],
        }
        for k, item in zip(range(F.HISTORY_HOURS, 0, -1), naive["history"])
    ]

    left = F.engineer_raw_record(naive)
    right = F.engineer_raw_record(utc_record)
    for name in F.FEATURE_COLUMNS:
        a, b = left[name], right[name]
        if isinstance(a, (int, float, np.floating, np.integer)) and not isinstance(a, bool):
            assert float(a) == pytest.approx(float(b), rel=1e-9, abs=1e-9), name
        else:
            assert a == b, name


# ---------------------------------------------------------------------------
# Negative: alignment and format
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad",
    [
        "2015-06-01 12:30:00",   # nonzero minute
        "2015-06-01 12:00:30",   # nonzero second
        "2015-06-01 12:00:00.500000",  # nonzero microsecond
        "2015-06-01T12:15:00+08:00",
    ],
)
def test_non_hourly_timestamps_are_rejected(bad):
    with pytest.raises(ValueError, match="hourly grid"):
        F._parse_timestamp(bad)


def test_malformed_timestamp_is_rejected_with_clear_message():
    with pytest.raises(ValueError, match="Invalid timestamp"):
        F._parse_timestamp("not-a-date")


def test_non_timestamp_type_is_rejected():
    with pytest.raises(TypeError, match="string or datetime"):
        F._parse_timestamp(1735689600)


def test_empty_string_is_rejected():
    with pytest.raises(ValueError, match="Invalid timestamp"):
        F._parse_timestamp("   ")


def test_record_timestamp_rejects_non_hourly():
    record = _record(timestamp="2015-06-01 12:45:00")
    with pytest.raises(ValueError, match="hourly grid"):
        F.engineer_raw_record(record)


def test_history_timestamp_rejects_non_hourly():
    record = _record()
    record["history"][0]["timestamp"] = "2015-05-25 11:20:00"
    with pytest.raises(ValueError, match=r"history\[0\].timestamp"):
        F.engineer_raw_record(record)


def test_history_must_be_consecutive_and_end_one_hour_before_issuance():
    record = _record()
    record["history"][3]["timestamp"] = "2015-05-26 12:00:00"  # skips an hour
    with pytest.raises(ValueError, match="does not match the required hourly position"):
        F.engineer_raw_record(record)


def test_history_timestamp_offset_mismatch_is_detected():
    """A stray UTC entry inside a Beijing history window must not be accepted."""
    record = _record()
    record["history"][0]["timestamp"] = "2015-05-25T03:00:00+00:00"  # == 11:00 Beijing
    with pytest.raises(ValueError, match="does not match the required hourly position"):
        F.engineer_raw_record(record)


# ---------------------------------------------------------------------------
# Negative: required keys and numeric values
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("key", ["timestamp", "pm25", "pm10"])
def test_absent_history_key_is_rejected_not_treated_as_observation(key):
    record = _record()
    del record["history"][0][key]
    with pytest.raises(ValueError, match="missing required key"):
        F.engineer_raw_record(record)


@pytest.mark.parametrize("bad_value", ["120", True, {"v": 1}, float("nan"), float("inf")])
def test_non_numeric_or_non_finite_history_value_is_rejected(bad_value):
    record = _record()
    record["history"][0]["pm25"] = bad_value
    with pytest.raises((TypeError, ValueError), match="pm25"):
        F.engineer_raw_record(record)


def test_explicit_null_history_value_is_allowed():
    record = _record()
    # history[-1] is t-1h, the source of the pm25_lag1 feature.
    record["history"][-1]["pm25"] = None
    record["history"][-1]["pm10"] = None
    engineered = F.engineer_raw_record(record)
    # Lag-1 of a null observation stays null (imputed later by the pipeline),
    # it is never replaced by an invented number.
    assert engineered["pm25_lag1"] is None or np.isnan(engineered["pm25_lag1"])


@pytest.mark.parametrize("key", ["pm25", "co", "wspm"])
def test_non_numeric_record_field_is_rejected(key):
    record = _record()
    record[key] = "120"
    with pytest.raises(TypeError, match=key):
        F.engineer_raw_record(record)


def test_non_finite_record_field_is_rejected():
    record = _record()
    record["co"] = float("inf")
    with pytest.raises(ValueError, match="co"):
        F.engineer_raw_record(record)


def test_missing_history_field_error_still_precedes_timestamp_checks():
    record = _record()
    del record["wd"]
    with pytest.raises(ValueError, match="missing required field"):
        F.engineer_raw_record(record)


def test_features_module_exports_the_documented_rules():
    assert F.HISTORY_ITEM_FIELDS == ("timestamp", "pm25", "pm10")
    assert "UTC+8" in F.BEIJING_TZ_NAME
    assert features._parse_timestamp is F._parse_timestamp
