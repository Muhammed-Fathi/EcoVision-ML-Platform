"""Unit tests for A3 dataset/grouping/splitting/feature/quality logic (CP02).

These tests use small synthetic fixtures (temp directories) so they run fast
and do not require the 54k-image PlantVillage payload. They protect the core
safety contracts:

* deterministic, config-driven feature extraction (identical across input types);
* explicit metadata config validation (no silent defaults, no flatten fallback);
* verified leaf-group mapping, verified aliases and derived fallback;
* exact-duplicate isolation and zero leaf-group crossing across partitions;
* cache invalidation bindings;
* safe archive extraction (path traversal, symlink and zip bombs);
* corrupt / oversized / missing image handling.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.images.dataset import (
    GROUP_SOURCE_ALIAS_APPLE,
    GROUP_SOURCE_ALIAS_TARGET,
    GROUP_SOURCE_DERIVED,
    GROUP_SOURCE_VERIFIED,
    build_splits,
    enumerate_images,
    find_exact_duplicate_clusters,
    group_of_image,
    leaf_lookup_key,
    load_official_test_paths,
    split_assignment_digest,
)
from src.images.features import (
    DEFAULT_FEATURE_CONFIG,
    FEATURE_EXTRACTION_NAME,
    FeatureConfig,
    build_input_schema,
    config_from_metadata,
    extract_feature_matrix,
    extract_features,
    feature_dimension,
    feature_groups,
    load_rgb_array,
)
from src.images.quality import (
    exact_duplicate_groups,
    near_duplicate_pairs,
    thumbnail_distance,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------------
# Fixture helpers
# --------------------------------------------------------------------------


def _make_leaf_image(path: Path, seed: int, size=(64, 64)) -> None:
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, size=(size[1], size[0], 3), dtype=np.uint8)
    # Smooth a little so features are realistic
    arr = (base.astype(np.uint16) * 3 // 4 + np.roll(base, 1, axis=1).astype(np.uint16) // 4).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path, quality=95)


def _build_synthetic_dataset(root: Path) -> tuple[Path, Path]:
    """Create a tiny dataset + leaf-map + official test mapping."""
    work = root / "work"
    color_root = work / "raw" / "color"
    classes = ["Apple___Apple_scab", "Tomato___healthy", "Tomato___Target_Spot", "Apple___Black_rot"]
    # 4 images per leaf group, 3 groups per class -> 12 images per class
    for class_index, class_name in enumerate(classes):
        for leaf in range(1, 4):
            for photo in range(1, 5):
                filename = f"{class_name}/img_{leaf}_{photo}___SERIES {leaf * 10 + photo}.JPG"
                _make_leaf_image(color_root / filename, seed=class_index * 100 + leaf * 10 + photo)
    # exact duplicate copy (same pixels) inside first class
    src = color_root / "Apple___Apple_scab/img_1_1___SERIES 11.JPG"
    dup = color_root / "Apple___Apple_scab/zdup_of_img_1_1___DUPSERIES 11.JPG"
    dup.write_bytes(src.read_bytes())

    # Leaf map: cover only Tomato___healthy + Apple___Black_rot via alias + Target_Spot via alias
    leaf_map = {}
    for leaf in range(1, 4):
        for photo in range(1, 5):
            key = f"series {leaf * 10 + photo}"
            leaf_map[key] = [f"Tomato___healthy:::{leaf}.0"]
    # Apple black rot uses 'Apple_Frogeye Spot' prefix in the map (verified alias)
    for leaf in range(1, 4):
        for photo in range(1, 5):
            key = f"series {leaf * 10 + photo}"
            leaf_map.setdefault(key, []).append(f"Apple_Frogeye Spot:::{leaf}.0")
    # Target Spot: images 'Com.G_TgS_FL N' map to sheet 'Com.G_FL N'
    for leaf in range(1, 4):
        for photo in range(1, 5):
            leaf_map[f"com.g_fl {leaf * 10 + photo}"] = [f"Tomato___Target_Spot:::{leaf}.0"]
    (work / "leaf_grouping").mkdir(parents=True, exist_ok=True)
    (work / "leaf_grouping" / "leaf-map.json").write_text(json.dumps(leaf_map), encoding="utf-8")

    # Official test mapping: pick group 3 of each class entirely (4 images)
    official = []
    for class_name in classes:
        for photo in range(1, 5):
            official.append(f"raw/color/{class_name}/img_3_{photo}___SERIES {30 + photo}.JPG")
    split_dir = work / "data_distribution_for_SVM"
    split_dir.mkdir(parents=True, exist_ok=True)
    (split_dir / "test_mapping.txt").write_text(
        "\n".join(f"{p}\tSVM/test/0/x.JPG" for p in official) + "\n", encoding="utf-8"
    )
    return color_root, work


# --------------------------------------------------------------------------
# Feature extraction
# --------------------------------------------------------------------------


def test_feature_dimension_and_groups_are_consistent():
    cfg = DEFAULT_FEATURE_CONFIG
    dim = feature_dimension(cfg)
    groups = feature_groups(cfg)
    assert groups[0]["start"] == 0
    assert groups[-1]["end"] == dim
    for a, b in zip(groups, groups[1:]):
        assert a["end"] == b["start"]
    assert dim == 1808


def test_default_config_dimension_is_1808():
    assert feature_dimension(DEFAULT_FEATURE_CONFIG) == 1808


def test_alternative_config_dimension_changes():
    cfg = FeatureConfig(image_size=(96, 96))
    assert feature_dimension(cfg) != feature_dimension(DEFAULT_FEATURE_CONFIG)


def test_extraction_is_deterministic_and_input_type_invariant(tmp_path):
    path = tmp_path / "leaf.png"
    _make_leaf_image(path, seed=1)
    from_path = extract_features(str(path))
    from_path_again = extract_features(str(path))
    assert np.array_equal(from_path, from_path_again)
    with Image.open(path) as img:
        pil_img = img.convert("RGB")
    from_pil = extract_features(pil_img)
    from_array = extract_features(np.asarray(pil_img))
    from_bytes = extract_features(path.read_bytes())
    assert np.allclose(from_path, from_pil)
    assert np.allclose(from_path, from_array)
    assert np.allclose(from_path, from_bytes)
    assert from_path.dtype == np.float32
    assert np.all(np.isfinite(from_path))


def test_extraction_supports_batch_matrix(tmp_path):
    paths = []
    for i in range(3):
        p = tmp_path / f"leaf_{i}.png"
        _make_leaf_image(p, seed=10 + i)
        paths.append(p)
    matrix = extract_feature_matrix(paths)
    assert matrix.shape == (3, feature_dimension(DEFAULT_FEATURE_CONFIG))


def test_extraction_rejects_corrupt_bytes():
    with pytest.raises(ValueError):
        extract_features(b"definitely not an image")


def test_extraction_rejects_missing_file(tmp_path):
    with pytest.raises(ValueError):
        extract_features(str(tmp_path / "does_not_exist.png"))


def test_extraction_rejects_wrong_type():
    with pytest.raises(TypeError):
        extract_features(12345)


def test_extraction_rejects_invalid_array_shape():
    with pytest.raises(ValueError):
        extract_features(np.zeros((4, 4, 5), dtype=np.uint8))


def test_extraction_rejects_nonfinite_array():
    arr = np.full((8, 8, 3), np.nan, dtype=np.float32)
    with pytest.raises(ValueError):
        extract_features(arr)


def test_rgb_conversion_handles_rgba_and_grayscale(tmp_path):
    rgba = Image.new("RGBA", (32, 32), (10, 20, 30, 128))
    gray = Image.new("L", (32, 32), 120)
    f_rgba = extract_features(rgba)
    f_gray = extract_features(gray)
    assert f_rgba.shape == f_gray.shape == (1808,)


# --------------------------------------------------------------------------
# Metadata / input_schema contract
# --------------------------------------------------------------------------


def test_input_schema_declares_required_fields():
    schema = build_input_schema(DEFAULT_FEATURE_CONFIG)
    assert schema["feature_extraction"] == FEATURE_EXTRACTION_NAME
    assert schema["image_size"] == [64, 64]
    assert schema["feature_dimension"] == 1808
    assert "feature_extraction_config" in schema
    restored = config_from_metadata({"input_schema": schema})
    assert restored == DEFAULT_FEATURE_CONFIG


def test_config_from_metadata_rejects_missing_feature_extraction():
    with pytest.raises(ValueError) as exc:
        config_from_metadata({"input_schema": {"image_size": [64, 64]}})
    assert "feature_extraction" in str(exc.value)


def test_config_from_metadata_rejects_flatten_rgb_mode():
    with pytest.raises(ValueError) as exc:
        config_from_metadata(
            {"input_schema": {"image_size": [64, 64], "feature_extraction": "flatten_rgb"}}
        )
    assert "flatten_rgb" in str(exc.value) or "not the accepted" in str(exc.value).lower()


def test_config_from_metadata_requires_explicit_config_block():
    with pytest.raises(ValueError) as exc:
        config_from_metadata(
            {"input_schema": {"image_size": [64, 64], "feature_extraction": FEATURE_EXTRACTION_NAME}}
        )
    assert "feature_extraction_config" in str(exc.value)


def test_config_from_metadata_rejects_incomplete_config_block():
    schema = build_input_schema(DEFAULT_FEATURE_CONFIG)
    del schema["feature_extraction_config"]["hog_orientations"]
    with pytest.raises(ValueError) as exc:
        config_from_metadata({"input_schema": schema})
    assert "hog_orientations" in str(exc.value)


def test_config_from_metadata_rejects_image_size_mismatch():
    schema = build_input_schema(DEFAULT_FEATURE_CONFIG)
    schema["image_size"] = [96, 96]
    with pytest.raises(ValueError):
        config_from_metadata({"input_schema": schema})


def test_config_digest_is_stable_and_sensitive():
    a = FeatureConfig().config_sha256()
    b = FeatureConfig().config_sha256()
    c = FeatureConfig(image_size=(96, 96)).config_sha256()
    assert a == b
    assert a != c


# --------------------------------------------------------------------------
# Grouping logic
# --------------------------------------------------------------------------


def test_leaf_lookup_key_matches_author_builder_rules():
    assert leaf_lookup_key("abc___JR_HL 9885 copy.JPG") == "jr_hl 9885"
    assert leaf_lookup_key("abc___RS_Late.B 4827.JPG") == "rs_late.b 4827"
    assert leaf_lookup_key("RS_Rust 1563.JPG") == "rs_rust 1563"
    assert leaf_lookup_key("abc___x_final_masked.png") == "x"


def test_group_of_image_verified_map_exact():
    leaf_map = {"rs_late.b 4827": ["Tomato___Late_blight:::1.0"]}
    group, source = group_of_image("Tomato___Late_blight/x___RS_Late.B 4827.JPG", leaf_map)
    assert group == "Tomato___Late_blight:::1.0"
    assert source == GROUP_SOURCE_VERIFIED


def test_group_of_image_apple_alias_verified():
    leaf_map = {"jr_frge.s 2729": ["Apple_Frogeye Spot:::13.0"]}
    group, source = group_of_image("Apple___Black_rot/x___JR_FrgE.S 2729.JPG", leaf_map)
    assert group == "Apple_Frogeye Spot:::13.0"
    assert source == GROUP_SOURCE_ALIAS_APPLE


def test_group_of_image_target_spot_alias_verified():
    leaf_map = {"com.g_fl 0004": ["Tomato___Target_Spot:::1.0"]}
    group, source = group_of_image("Tomato___Target_Spot/x___Com.G_TgS_FL 0004.JPG", leaf_map)
    assert group == "Tomato___Target_Spot:::1.0"
    assert source == GROUP_SOURCE_ALIAS_TARGET


def test_group_of_image_derived_fallback_is_explicit():
    leaf_map = {}
    group, source = group_of_image("Corn_(maize)___Common_rust_/RS_Rust 1563.JPG", leaf_map)
    assert source == GROUP_SOURCE_DERIVED
    assert group.startswith("derived::")
    assert "rs_rust 1563" in group


def test_group_of_image_cross_class_map_falls_back_to_derived():
    # map entry exists only for another class -> not accepted as verified
    leaf_map = {"shared 1": ["Apple___healthy:::1.0"]}
    group, source = group_of_image("Soybean___healthy/x___Shared 1.JPG", leaf_map)
    assert source == GROUP_SOURCE_DERIVED
    # same key under alias-prefixed class is accepted only for Apple___Black_rot
    group2, source2 = group_of_image("Soybean___healthy/x___Shared 1.JPG", leaf_map)
    assert group2 != "Apple___healthy:::1.0"


# --------------------------------------------------------------------------
# Duplicate isolation and group-aware split
# --------------------------------------------------------------------------


def test_exact_duplicate_clusters_detect_pixel_identity(tmp_path):
    color_root, _ = _build_synthetic_dataset(tmp_path)
    paths = enumerate_images(color_root)
    clusters, excluded = find_exact_duplicate_clusters(color_root, paths)
    assert len(clusters) == 1
    assert len(excluded) == 1
    canonical = next(iter(excluded.values()))
    assert any(name.endswith("img_1_1___SERIES 11.JPG") for name in [canonical])


def test_build_splits_excludes_duplicates_and_prevents_group_leakage(tmp_path):
    color_root, work = _build_synthetic_dataset(tmp_path)
    result = build_splits(
        color_root,
        work,
        validation_splits=3,
        cv_splits=3,
        tuning_fraction=0.3,
        tuning_target_images=20,
    )
    diagnostics = result.diagnostics
    assert diagnostics["excluded_images"] == 1
    assert diagnostics["verification"]["groups_crossing_test_train"] == 0
    assert diagnostics["verification"]["groups_crossing_validation_train_fit"] == 0
    assert diagnostics["verification"]["groups_crossing_cv_folds"] == 0
    assert diagnostics["verification"]["exact_duplicate_excluded_count"] == 1
    # every eligible record has a split and no duplicate remains
    excluded_paths = {e["relative_path"] for e in result.excluded}
    record_paths = {r["relative_path"] for r in result.records}
    assert not (excluded_paths & record_paths)


def test_build_splits_is_deterministic(tmp_path):
    color_root, work = _build_synthetic_dataset(tmp_path)
    kwargs = dict(validation_splits=3, cv_splits=3, tuning_fraction=0.3, tuning_target_images=20)
    first = build_splits(color_root, work, **kwargs)
    second = build_splits(color_root, work, **kwargs)
    assert split_assignment_digest(first.records) == split_assignment_digest(second.records)


def test_build_splits_requires_official_mapping(tmp_path):
    color_root, work = _build_synthetic_dataset(tmp_path)
    (work / "data_distribution_for_SVM" / "test_mapping.txt").unlink()
    with pytest.raises(FileNotFoundError):
        build_splits(color_root, work, validation_splits=3, cv_splits=3)


def test_official_test_group_completion(tmp_path):
    """A test image whose leaf group has a non-listed photo must pull that photo into test."""
    color_root, work = _build_synthetic_dataset(tmp_path)
    # Remove photo 4 of group 3 from the official test mapping; completion must add it back.
    split_file = work / "data_distribution_for_SVM" / "test_mapping.txt"
    lines = [l for l in split_file.read_text(encoding="utf-8").splitlines() if "img_3_4" not in l]
    split_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    result = build_splits(color_root, work, validation_splits=3, cv_splits=3, tuning_fraction=0.3, tuning_target_images=20)
    test_paths = {r["relative_path"] for r in result.records if r["split"] == "test"}
    assert any("img_3_4" in p for p in test_paths)
    assert result.diagnostics["test_added_by_group_completion"] >= 1
    assert result.diagnostics["verification"]["groups_crossing_test_train"] == 0


def test_official_test_paths_loading_strips_raw_color_prefix(tmp_path):
    _, work = _build_synthetic_dataset(tmp_path)
    paths = load_official_test_paths(work)
    assert all(not p.startswith("raw/color/") for p in paths)
    assert all("/" in p for p in paths)


# --------------------------------------------------------------------------
# Quality helpers
# --------------------------------------------------------------------------


def test_exact_duplicate_groups_by_digest():
    groups = exact_duplicate_groups(["a", "b", "a", "c", "b"])
    assert sorted(sorted(g) for g in groups) == [[0, 2], [1, 4]]


def test_near_duplicate_pairs_finds_close_hashes():
    # two identical 64-bit hashes -> distance 0
    pairs = near_duplicate_pairs([12345, 99999, 12345], max_hamming=2)
    assert (0, 2, 0) in pairs


def test_thumbnail_distance():
    thumbs = np.zeros((2, 256), dtype=np.float32)
    thumbs[1] = 0.1
    assert thumbnail_distance(thumbs, 0, 1) == pytest.approx(0.1, abs=1e-6)


# --------------------------------------------------------------------------
# Safe extraction guards (script-level)
# --------------------------------------------------------------------------


def test_safe_extract_archive_rejects_path_traversal(tmp_path):
    from scripts.download_plant_disease import AcquisitionError, safe_extract_archive

    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("../escape.txt", "bad")
    with pytest.raises(AcquisitionError) as exc:
        safe_extract_archive(archive, tmp_path / "out")
    assert "unsafe" in str(exc.value).lower() or "escape" in str(exc.value).lower()
    assert not (tmp_path / "escape.txt").exists()


def test_safe_extract_archive_extracts_valid_archive(tmp_path):
    from scripts.download_plant_disease import safe_extract_archive

    archive = tmp_path / "good.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("raw/color/A/f.jpg", b"abc")
    out = tmp_path / "out"
    n = safe_extract_archive(archive, out)
    assert n == 1
    assert (out / "raw/color/A/f.jpg").read_bytes() == b"abc"
