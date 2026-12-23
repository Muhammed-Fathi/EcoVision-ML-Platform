"""Contract data checks: canonical classes, pinned split, sealing, paths (no torch)."""

from __future__ import annotations

import hashlib
from dataclasses import replace

import pytest

from src.neural_knowledge.model import data as data_module
from src.neural_knowledge.model.data import (
    DataVerificationError,
    DatasetUnavailableError,
    SealedTestPartitionError,
    image_path,
    load_split_manifest,
    resolve_color_root,
    rows_for_split,
    subsample_per_class,
    validate_relative_path,
    verify_contract_data,
    verify_split,
)
from src.neural_knowledge.model.spec import (
    SPLIT_MANIFEST_GIT_BLOB_SHA1,
    SPLIT_MANIFEST_PATH,
    case_id,
    class_map_sha256,
    git_blob_sha1,
)

MINI_COUNTS = {"train": 76, "validation": 38, "test": 38}


def test_canonical_class_order_and_legacy_spelling(class_names):
    assert len(class_names) == 38 and len(set(class_names)) == 38
    assert class_names[0] == "Apple___Apple_scab" and class_names[37] == "Tomato___healthy"
    assert "Orange___Haunglongbing_(Citrus_greening)" in class_names


def test_committed_split_matches_contract(class_names):
    """Reads only the committed manifests (no images, no test-set evaluation)."""
    assert git_blob_sha1(SPLIT_MANIFEST_PATH.read_bytes()) == SPLIT_MANIFEST_GIT_BLOB_SHA1
    rows, inventory, report = verify_contract_data(class_names)
    assert report["counts"] == {"train": 38_513, "validation": 4_239, "test": 11_532}
    assert report["eligible_images"] == 54_284 and report["images_in_inventory"] == 54_305
    assert report["groups_crossing_splits"] == 0
    assert report["sequence_keys_crossing_splits"] == 0
    assert report["byte_duplicates_crossing_splits"] == 0
    assert report["tuning_subset_rows"] == 10_859
    assert report["split_assignment_digest_sha256"].startswith("63878c9fc1f62e5a")
    assert all(row.split == "train" for row in rows if row.in_tuning_subset)


def test_test_partition_is_sealed(mini_dataset):
    with pytest.raises(SealedTestPartitionError):
        rows_for_split(mini_dataset.rows, "test")
    with pytest.raises(ValueError):
        rows_for_split(mini_dataset.rows, "holdout")
    train = rows_for_split(mini_dataset.rows, "train")
    assert len(train) == 76 and train == sorted(train, key=lambda r: r.relative_path)


@pytest.mark.parametrize(
    "bad",
    ["../x.jpg", "/etc/passwd", "a/b/c.jpg", "a\\b.jpg", "only_file.jpg", "a/..", "C:/x.jpg", "a//b.jpg", "./b.jpg", ""],
)
def test_unsafe_paths_are_rejected(bad):
    with pytest.raises(DataVerificationError):
        validate_relative_path(bad)


def test_image_path_is_confined(mini_dataset):
    row = mini_dataset.rows[0]
    assert image_path(mini_dataset.color_root, row.relative_path).is_file()
    with pytest.raises(DataVerificationError):
        image_path(mini_dataset.color_root, "../secret.jpg")


def test_split_verification_detects_leakage(mini_dataset):
    report = verify_split(mini_dataset.rows, mini_dataset.class_names, mini_dataset.inventory, expected_counts=MINI_COUNTS)
    assert report["groups_crossing_splits"] == 0
    rows = list(mini_dataset.rows)
    train_row = next(r for r in rows if r.split == "train")
    leaked = next(i for i, r in enumerate(rows) if r.split == "validation" and r.class_id == train_row.class_id)
    rows[leaked] = replace(rows[leaked], leaf_group=train_row.leaf_group)
    with pytest.raises(DataVerificationError, match="leaf groups cross"):
        verify_split(rows, mini_dataset.class_names, mini_dataset.inventory, expected_counts=MINI_COUNTS)
    inventory = dict(mini_dataset.inventory)
    inventory[rows[leaked].relative_path] = inventory[train_row.relative_path]
    with pytest.raises(DataVerificationError, match="byte-identical"):
        verify_split(mini_dataset.rows, mini_dataset.class_names, inventory, expected_counts=MINI_COUNTS)


def test_split_manifest_rejects_foreign_classes(tmp_path, mini_dataset):
    text = mini_dataset.split_manifest.read_text(encoding="utf-8").replace("Apple___Apple_scab", "Apple___Unknown")
    bad = tmp_path / "bad.csv"
    bad.write_text(text, encoding="utf-8")
    with pytest.raises(DataVerificationError):
        load_split_manifest(mini_dataset.class_names, bad)


def test_subsample_is_deterministic_and_balanced(mini_dataset):
    train = rows_for_split(mini_dataset.rows, "train")
    first = subsample_per_class(train, 1, 42)
    assert first == subsample_per_class(train, 1, 42)
    assert len(first) == 38 and len({row.class_id for row in first}) == 38
    assert subsample_per_class(train, None, 42) == train


def test_data_root_resolution(tmp_path, monkeypatch, mini_dataset):
    dataset_dir = mini_dataset.color_root.parents[1]
    assert resolve_color_root(dataset_dir) == mini_dataset.color_root.resolve()
    assert resolve_color_root(mini_dataset.color_root) == mini_dataset.color_root.resolve()
    monkeypatch.setenv(data_module.DATA_ROOT_ENV, str(dataset_dir))
    assert resolve_color_root() == mini_dataset.color_root.resolve()
    with pytest.raises(DatasetUnavailableError):
        resolve_color_root(tmp_path / "missing")


def test_case_id_and_class_map_hash(class_names):
    path = "Apple___Apple_scab/leaf 1.JPG"
    assert case_id(path) == hashlib.sha256(path.encode("utf-8")).hexdigest()
    assert class_map_sha256(class_names) != class_map_sha256(tuple(reversed(class_names)))
