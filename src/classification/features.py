"""Feature schema and user-facing input encoding for Covertype (A2).

The model input schema is the 54 encoded features of the UCI Covertype dataset
in fixed order (see ``FEATURE_COLUMNS``). The inference contract additionally
allows realistic *user-facing* geographical inputs: a record with the 10
continuous cartographic measurements plus a single ``Wilderness_Area`` choice
and a single ``Soil_Type`` choice. ``encode_user_record`` performs the explicit,
documented conversion to the 54 encoded model features (one-hot expansion of
the two indicator groups).

Reference: UCI Covertype documentation (covtype.info), embedded below.
"""

from __future__ import annotations

from typing import Any, Mapping

# --------------------------------------------------------------------------
# Continuous (quantitative) features — name, unit, documented description
# --------------------------------------------------------------------------
CONTINUOUS_FEATURES: list[str] = [
    "Elevation",
    "Aspect",
    "Slope",
    "Horizontal_Distance_To_Hydrology",
    "Vertical_Distance_To_Hydrology",
    "Horizontal_Distance_To_Roadways",
    "Hillshade_9am",
    "Hillshade_Noon",
    "Hillshade_3pm",
    "Horizontal_Distance_To_Fire_Points",
]

CONTINUOUS_FEATURE_META: dict[str, dict[str, str]] = {
    "Elevation": {"unit": "meters", "description": "Elevation in meters"},
    "Aspect": {"unit": "degrees azimuth", "description": "Aspect in degrees azimuth"},
    "Slope": {"unit": "degrees", "description": "Slope in degrees"},
    "Horizontal_Distance_To_Hydrology": {
        "unit": "meters",
        "description": "Horizontal distance to nearest surface water features",
    },
    "Vertical_Distance_To_Hydrology": {
        "unit": "meters",
        "description": "Vertical distance to nearest surface water features",
    },
    "Horizontal_Distance_To_Roadways": {
        "unit": "meters",
        "description": "Horizontal distance to nearest roadway",
    },
    "Hillshade_9am": {
        "unit": "index 0-255",
        "description": "Hillshade index at 9am, summer solstice",
    },
    "Hillshade_Noon": {
        "unit": "index 0-255",
        "description": "Hillshade index at noon, summer solstice",
    },
    "Hillshade_3pm": {
        "unit": "index 0-255",
        "description": "Hillshade index at 3pm, summer solstice",
    },
    "Horizontal_Distance_To_Fire_Points": {
        "unit": "meters",
        "description": "Horizontal distance to nearest wildfire ignition points",
    },
}

# --------------------------------------------------------------------------
# Indicator groups (one-hot)
# --------------------------------------------------------------------------
WILDERNESS_FEATURES: list[str] = [f"Wilderness_Area_{i}" for i in range(1, 5)]
SOIL_FEATURES: list[str] = [f"Soil_Type_{i}" for i in range(1, 41)]

WILDERNESS_AREA_NAMES: dict[int, str] = {
    1: "Rawah Wilderness Area",
    2: "Neota Wilderness Area",
    3: "Comanche Peak Wilderness Area",
    4: "Cache la Poudre Wilderness Area",
}

# Official USFS Ecological Landtype Unit descriptions (covtype.info, UCI).
SOIL_TYPE_NAMES: dict[int, str] = {
    1: "Cathedral family - Rock outcrop complex, extremely stony",
    2: "Vanet - Ratake families complex, very stony",
    3: "Haploborolis - Rock outcrop complex, rubbly",
    4: "Ratake family - Rock outcrop complex, rubbly",
    5: "Vanet family - Rock outcrop complex, rubbly",
    6: "Vanet - Wetmore families - Rock outcrop complex, stony",
    7: "Gothic family",
    8: "Supervisor - Limber families complex",
    9: "Troutville family, very stony",
    10: "Bullwark - Catamount families - Rock outcrop complex, rubbly",
    11: "Bullwark - Catamount families - Rock land complex, rubbly",
    12: "Legault family - Rock land complex, stony",
    13: "Catamount family - Rock land - Bullwark family complex, rubbly",
    14: "Pachic Argiborolis - Aquolis complex",
    15: "Unspecified in the USFS Soil and ELU Survey",
    16: "Cryaquolis - Cryoborolis complex",
    17: "Gateview family - Cryaquolis complex",
    18: "Rogert family, very stony",
    19: "Typic Cryaquolis - Borohemists complex",
    20: "Typic Cryaquepts - Typic Cryaquolls complex",
    21: "Typic Cryaquolls - Leighcan family, till substratum complex",
    22: "Leighcan family, till substratum, extremely bouldery",
    23: "Leighcan family, till substratum - Typic Cryaquolls complex",
    24: "Leighcan family, extremely stony",
    25: "Leighcan family, warm, extremely stony",
    26: "Granile - Catamount families complex, very stony",
    27: "Leighcan family, warm - Rock outcrop complex, extremely stony",
    28: "Leighcan family - Rock outcrop complex, extremely stony",
    29: "Como - Legault families complex, extremely stony",
    30: "Como family - Rock land - Legault family complex, extremely stony",
    31: "Leighcan - Catamount families complex, extremely stony",
    32: "Catamount family - Rock outcrop - Leighcan family complex, extremely stony",
    33: "Leighcan - Catamount families - Rock outcrop complex, extremely stony",
    34: "Cryorthents - Rock land complex, extremely stony",
    35: "Cryumbrepts - Rock outcrop - Cryaquepts complex",
    36: "Bross family - Rock land - Cryumbrepts complex, extremely stony",
    37: "Rock outcrop - Cryumbrepts - Cryorthents complex, extremely stony",
    38: "Leighcan - Moran families - Cryaquolls complex, extremely stony",
    39: "Moran family - Cryorthents - Leighcan family complex, extremely stony",
    40: "Moran family - Cryorthents - Rock land complex, extremely stony",
}

# --------------------------------------------------------------------------
# Target
# --------------------------------------------------------------------------
TARGET_COLUMN = "Cover_Type"
CLASS_LABELS: dict[int, str] = {
    1: "Spruce/Fir",
    2: "Lodgepole Pine",
    3: "Ponderosa Pine",
    4: "Cottonwood/Willow",
    5: "Aspen",
    6: "Douglas-fir",
    7: "Krummholz",
}

FEATURE_COLUMNS: list[str] = CONTINUOUS_FEATURES + WILDERNESS_FEATURES + SOIL_FEATURES
ALL_COLUMNS: list[str] = FEATURE_COLUMNS + [TARGET_COLUMN]

# User-facing alias keys accepted by the inference conversion layer.
USER_FACING_ALIASES: dict[str, str] = {
    "wilderness_area": "Wilderness_Area",
    "wilderness": "Wilderness_Area",
    "soil_type": "Soil_Type",
    "soil": "Soil_Type",
    "cover_type": TARGET_COLUMN,
}


def _resolve_choice(value: Any, mapping: dict[int, str], field: str) -> int:
    """Resolve a user choice (int or name string) to its integer id."""
    if isinstance(value, bool):
        raise ValueError(f"{field} must be an integer 1..{len(mapping)} or a known name.")
    if isinstance(value, int):
        if value not in mapping:
            raise ValueError(
                f"{field}={value} is out of range; valid ids: {sorted(mapping)}."
            )
        return value
    if isinstance(value, float) and float(value).is_integer():
        return _resolve_choice(int(value), mapping, field)
    if isinstance(value, str):
        text = value.strip()
        if text.isdigit():
            return _resolve_choice(int(text), mapping, field)
        lowered = {name.lower(): key for key, name in mapping.items()}
        if text.lower() in lowered:
            return lowered[text.lower()]
        # Allow tolerant matching on a name prefix (e.g. "Rawah").
        matches = [key for key, name in mapping.items()
                   if text.lower() in name.lower()]
        if len(matches) == 1:
            return matches[0]
        raise ValueError(
            f"{field} name {value!r} is not recognized. Valid choices: "
            f"{sorted(mapping.values())}."
        )
    raise TypeError(f"{field} must be an int or str, got {type(value).__name__}.")


def encode_user_record(
    record: Mapping[str, Any],
    *,
    feature_ranges: Mapping[str, tuple[float, float]] | None = None,
) -> dict[str, float | int]:
    """Convert one user-facing record into the 54 encoded model features.

    Accepted user-facing keys (case-insensitive on the continuous names):

    - The 10 continuous features by name (values are numbers).
    - ``Wilderness_Area`` (or ``wilderness_area``): integer 1..4 or an area
      name such as ``"Rawah Wilderness Area"`` / ``"Rawah"``.
    - ``Soil_Type`` (or ``soil_type``): integer 1..40 or a soil type name.

    Already-encoded records (any subset of the 54 ``FEATURE_COLUMNS`` with
    indicator groups present) pass through unchanged when they contain the
    full model schema — this function only performs the one-hot expansion.

    ``feature_ranges`` (optional, typically from ``metadata.json``) maps each
    continuous feature to ``(min, max)``; values outside the range raise
    ``ValueError``.
    """
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, got {type(record).__name__}.")

    # Normalize keys: case-insensitive for continuous + aliases.
    lookup: dict[str, Any] = {}
    for key, value in record.items():
        if not isinstance(key, str):
            raise TypeError(f"Record keys must be strings, got {type(key).__name__}.")
        lookup[key.strip()] = value

    normalized: dict[str, Any] = {}
    lower_map = {name.lower(): name for name in CONTINUOUS_FEATURES}
    for key, value in lookup.items():
        canonical = lower_map.get(key.lower(), USER_FACING_ALIASES.get(key.lower(), key))
        normalized[canonical] = value

    # --- continuous values ------------------------------------------------
    encoded: dict[str, float | int] = {}
    for name in CONTINUOUS_FEATURES:
        if name not in normalized:
            raise ValueError(
                f"Missing required user-facing feature {name!r} "
                f"({CONTINUOUS_FEATURE_META[name]['unit']}). "
                f"Required: {CONTINUOUS_FEATURES}."
            )
        value = normalized[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(
                f"Feature {name!r} must be numeric, got {type(value).__name__}."
            )
        number = float(value)
        if number != number or number in (float("inf"), float("-inf")):
            raise ValueError(f"Feature {name!r} must be finite, got {value!r}.")
        if feature_ranges and name in feature_ranges:
            lo, hi = feature_ranges[name]
            if not (lo <= number <= hi):
                raise ValueError(
                    f"Feature {name!r}={number} is outside the valid range "
                    f"[{lo}, {hi}] observed in the training dataset."
                )
        encoded[name] = number

    # --- wilderness one-hot ----------------------------------------------
    if "Wilderness_Area" not in normalized:
        raise ValueError(
            "Missing required user-facing feature 'Wilderness_Area' "
            f"(integer 1-4 or one of: {sorted(WILDERNESS_AREA_NAMES.values())})."
        )
    wa_id = _resolve_choice(normalized["Wilderness_Area"], WILDERNESS_AREA_NAMES,
                            "Wilderness_Area")
    for i in range(1, 5):
        encoded[f"Wilderness_Area_{i}"] = 1 if i == wa_id else 0

    # --- soil one-hot ------------------------------------------------------
    if "Soil_Type" not in normalized:
        raise ValueError(
            "Missing required user-facing feature 'Soil_Type' "
            "(integer 1-40 or a soil type name from the UCI documentation)."
        )
    soil_id = _resolve_choice(normalized["Soil_Type"], SOIL_TYPE_NAMES, "Soil_Type")
    for i in range(1, 41):
        encoded[f"Soil_Type_{i}"] = 1 if i == soil_id else 0

    # Reject unknown extra keys only when they are not informational.
    known = set(CONTINUOUS_FEATURES) | {"Wilderness_Area", "Soil_Type", TARGET_COLUMN}
    unknown = [k for k in normalized if k not in known and k not in FEATURE_COLUMNS]
    if unknown:
        raise ValueError(
            f"Unrecognized key(s) in record: {sorted(unknown)}. "
            f"Allowed: continuous features, 'Wilderness_Area', 'Soil_Type'."
        )

    # Preserve exact model column order.
    return {name: encoded[name] for name in FEATURE_COLUMNS}


def is_user_facing(record_keys: Any) -> bool:
    """Heuristic: does this key set look like a user-facing (unencoded) record?"""
    keys = {str(k).lower() for k in record_keys}
    has_choice = any(
        k in keys for k in ("wilderness_area", "wilderness", "soil_type", "soil")
    )
    has_continuous = any(name.lower() in keys for name in CONTINUOUS_FEATURES)
    return has_choice or (has_continuous and not any(
        k.startswith("wilderness_area_") or k.startswith("soil_type_") for k in keys
    ))
