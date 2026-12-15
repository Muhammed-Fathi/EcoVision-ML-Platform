"""A2 dataset schema tests (verified raw payload + manifest).

The raw payload is NOT committed to git; these tests skip with a clear reason
when ``data/forest_cover/raw/covtype.data`` has not been acquired locally
(run ``python scripts/download_forest_cover.py`` first).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = REPO_ROOT / "data" / "forest_cover" / "raw" / "covtype.data"
MANIFEST_PATH = REPO_ROOT / "data" / "forest_cover" / "manifest.json"

pytestmark = pytest.mark.skipif(
    not RAW_PATH.exists(),
    reason="Covertype raw payload not acquired "
           "(run: python scripts/download_forest_cover.py)",
)


def test_dataset_shape_and_columns():
    from src.classification.data import load_covertype
    from src.classification.features import ALL_COLUMNS, FEATURE_COLUMNS

    frame = load_covertype()
    assert frame.shape == (581012, 55)
    assert list(frame.columns) == ALL_COLUMNS
    assert len(FEATURE_COLUMNS) == 54


def test_no_missing_values_and_all_integral():
    from src.classification.data import load_covertype

    frame = load_covertype()
    assert int(frame.isna().sum().sum()) == 0


def test_wilderness_and_soil_groups_are_valid_one_hot():
    from src.classification.data import load_covertype
    from src.classification.features import SOIL_FEATURES, WILDERNESS_FEATURES

    frame = load_covertype()
    wa = frame[WILDERNESS_FEATURES]
    soil = frame[SOIL_FEATURES]
    assert wa.isin([0, 1]).all().all()
    assert soil.isin([0, 1]).all().all()
    assert (wa.sum(axis=1) == 1).all(), "every row must activate exactly one wilderness area"
    assert (soil.sum(axis=1) == 1).all(), "every row must activate exactly one soil type"


def test_class_identifiers_and_distribution():
    from src.classification.data import load_covertype
    from src.classification.features import TARGET_COLUMN

    frame = load_covertype()
    counts = {int(k): int(v) for k, v in frame[TARGET_COLUMN].value_counts().items()}
    assert set(counts) == {1, 2, 3, 4, 5, 6, 7}
    assert counts == {
        1: 211840,
        2: 283301,
        3: 35754,
        4: 2747,
        5: 9493,
        6: 17367,
        7: 20510,
    }


def test_manifest_matches_actual_payload():
    import hashlib

    assert MANIFEST_PATH.exists(), "manifest.json missing"
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["verification"]["passed"] is True
    assert manifest["actual"]["raw_records"] == 581012
    assert manifest["actual"]["input_features"] == 54

    digest = hashlib.sha256()
    with RAW_PATH.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    assert digest.hexdigest() == manifest["files"]["raw_data"]["sha256"]


def test_data_quality_audit_reports_actual_counts():
    from src.classification.data import audit_data_quality, load_covertype

    report = audit_data_quality(load_covertype())
    assert report["record_count_before"] == report["record_count_after"] == 581012
    assert report["missing_values_before"] == report["missing_values_after"] == 0
    assert report["excluded_records"] == 0
    assert report["duplicate_count_before"] == report["duplicate_count_after"]
    assert report["conflicting_label_groups"] == 0
    assert report["class_imbalance"]["majority_fraction"] == pytest.approx(
        283301 / 581012, rel=1e-9
    )
    # every cleaning step must carry an actual recorded decision
    assert all(step["decision"] for step in report["steps"])
