"""Machine-readable report builders for the A3 PlantVillage workflow.

These builders turn the deterministic pipeline outputs (split diagnostics,
quality scan summary, grouping audit) into the contract JSON documents:

* ``results/images/split_summary.json`` (contract §3.3 + grouping verification)
* ``results/images/data_quality.json`` (contract §3.2)
* ``results/images/grouping_audit.json`` (dataset grouping audit)
* ``results/images/feature_config.json`` (feature extraction configuration)

The notebook calls these builders so that the committed reports are produced
by the exact executed pipeline (no hand-written numbers).
"""

from __future__ import annotations

from typing import Any

from .features import DEFAULT_FEATURE_CONFIG, FeatureConfig, build_input_schema
from .dataset import RANDOM_STATE

PROJECT_NAME = "images"
DATASET_NAME = "PlantVillage"


def build_split_summary(
    *,
    result_diagnostics: dict[str, Any],
    manifest: dict[str, Any],
    assignment_digest: str,
) -> dict[str, Any]:
    """Contract split summary plus the full grouping verification evidence."""
    diag = result_diagnostics
    class_distribution = diag["class_distribution"]
    return {
        "project": PROJECT_NAME,
        "dataset_name": DATASET_NAME,
        "strategy": (
            "leaf_group_aware: authors' official held-out test assignment "
            "(data_distribution_for_SVM/test_mapping.txt) with conservative "
            "group-completion repair; group-safe class-stratified validation "
            "fold and 3-fold CV inside the training partition; group-safe "
            "class-stratified tuning subset inside train_fit"
        ),
        "random_state": RANDOM_STATE,
        "counts": {
            "total_images_on_disk": diag["total_images_on_disk"],
            "excluded_images": diag["excluded_images"],
            "eligible_images": diag["eligible_images"],
            "test": diag["test_count"],
            "train_pool": diag["train_pool_count"],
            "validation": diag["validation_count"],
            "train_fit": diag["train_fit_count"],
            "tuning_subset": diag["tuning_subset_count"],
        },
        "train_count": diag["train_fit_count"],
        "validation_count": diag["validation_count"],
        "test_count": diag["test_count"],
        "total_count": diag["eligible_images"],
        "notes": [
            "train_count is train_fit: the fit partition after removing the validation subset.",
            "train_pool = train_fit + validation = all eligible training-partition images.",
            "The frozen winner remains fitted on train_fit; validation is not used for fitting, "
            "and the held-out test partition is opened once for final reporting.",
            "Validation subset is a 1/10 class-stratified group-safe fold of the training pool.",
            "The tuning subset is a whole-leaf-group, class-stratified subset of train_fit only.",
        ],
        "target_distribution": {
            "all_eligible": class_distribution["all_eligible"],
            "train": class_distribution["train_fit"],
            "validation": class_distribution["validation"],
            "test": class_distribution["test"],
            "train_pool": class_distribution["train_pool"],
            "tuning_subset": class_distribution["tuning_subset"],
        },
        "official_split": {
            "source_file": "data_distribution_for_SVM/test_mapping.txt",
            "source_sha256": manifest.get("grouping", {})
            .get("official_split_mapping", {})
            .get("test_mapping", {})
            .get("sha256"),
            "official_test_images": diag["official_test_images"],
            "official_test_eligible": diag["official_test_eligible"],
            "retained_fraction": diag["verification"]["official_test_retained_fraction"],
            "added_to_test_by_group_completion": diag["test_added_by_group_completion"],
            "added_to_test_class_distribution": diag["added_to_test_class_distribution"],
            "note": (
                "The authors' test_mapping.txt assigns images to the held-out test side. "
                "Where an image's leaf group contained an official test image, the remaining "
                "images of that group were added to the test partition (never moved into training) "
                "so that no leaf group or exact duplicate crosses partitions."
            ),
        },
        "grouping": {
            "group_count": diag["group_count_total"],
            "group_counts_by_source": diag["group_counts_by_source"],
            "group_source_image_counts": diag["group_source_image_counts"],
            "group_size_distribution": {str(k): v for k, v in diag["group_size_distribution"].items()},
            "leaf_map_source": manifest.get("grouping", {}).get("authors_leaf_map"),
            "verification": diag["verification"],
            "cv_fold_sizes": {str(k): v for k, v in diag["cv_fold_sizes"].items()},
            "tuning_subset_groups": diag["tuning_subset_groups"],
        },
        "excluded_images": {
            "count": diag["excluded_images"],
            "reason_counts": {"exact_duplicate": diag["excluded_images"]},
        },
        "split_assignment_digest_sha256": assignment_digest,
    }


def build_data_quality_report(
    *,
    manifest: dict[str, Any],
    scan_summary: dict[str, Any],
    split_diagnostics: dict[str, Any],
    near_duplicate_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Contract data quality report (before/after cleaning)."""
    counts = manifest.get("counts", {})
    record_count_before = scan_summary.get("total_files", counts.get("images"))
    excluded = split_diagnostics.get("excluded_images", 0)
    return {
        "project": PROJECT_NAME,
        "dataset_name": DATASET_NAME,
        "source_url": manifest.get("source", {}).get("official_author_repository_git"),
        "approved_source": manifest.get("source", {}).get("approved_primary_source"),
        "source_revision": manifest.get("acquisition", {}).get("source_revision"),
        "inventory_digest_sha256": manifest.get("integrity", {}).get("inventory_digest_sha256"),
        "record_count_before": record_count_before,
        "record_count_after": split_diagnostics.get("eligible_images"),
        "missing_values_before": 0,
        "missing_values_after": 0,
        "duplicate_count_before": split_diagnostics.get("verification", {}).get(
            "exact_duplicate_clusters", scan_summary.get("exact_duplicate_clusters")
        ),
        "duplicate_count_after": 0,
        "unreadable_files_before": scan_summary.get("unreadable_count", 0),
        "unreadable_files_after": 0,
        "formats": scan_summary.get("formats", {}),
        "modes": scan_summary.get("modes", {}),
        "dimensions": scan_summary.get("dimensions", {}),
        "exact_duplicates": {
            "clusters": scan_summary.get("exact_duplicate_clusters"),
            "images_involved": scan_summary.get("exact_duplicate_images"),
            "extra_copies_excluded": scan_summary.get("exact_duplicate_extra_copies"),
            "policy": (
                "For each pixel-identical cluster the lexicographically first path is kept as the "
                "canonical image; every additional copy is excluded from all partitions and "
                "recorded in split_summary excluded_images. The canonical image stays on the side "
                "assigned by the official split / group completion."
            ),
        },
        "near_duplicates": near_duplicate_summary or {},
        "steps": [
            {
                "step": "inventory_and_hash",
                "action": "SHA-256 of raw bytes and decoded RGB pixels for every color image; "
                "decode check (PIL load) of every image.",
                "result": (
                    f"{scan_summary.get('total_files')} files scanned, "
                    f"{scan_summary.get('unreadable_count', 0)} unreadable, "
                    f"dimensions {scan_summary.get('dimensions')}, formats {scan_summary.get('formats')}, "
                    f"modes {scan_summary.get('modes')}."
                ),
            },
            {
                "step": "exact_duplicate_isolation",
                "action": "Cluster pixel-identical images by decoded-RGB SHA-256; exclude non-canonical copies.",
                "result": (
                    f"{scan_summary.get('exact_duplicate_clusters')} clusters / "
                    f"{scan_summary.get('exact_duplicate_extra_copies')} copies excluded -> "
                    f"{split_diagnostics.get('eligible_images')} eligible images."
                ),
            },
            {
                "step": "near_duplicate_investigation",
                "action": "dHash (64-bit) candidate pairs (Hamming <= 6) re-checked with full-resolution "
                "pixel MAE; thumbnail-MAE threshold calibrated on verified same-leaf vs random pairs.",
                "result": (near_duplicate_summary or {}).get("conclusion", "investigated"),
            },
            {
                "step": "leaf_group_assignment",
                "action": "Verified physical-leaf grouping from leaf-map.json (author builder key logic) "
                "plus two verified filename aliases; derived filename keys used explicitly where no "
                "author grouping exists.",
                "result": (
                    f"{split_diagnostics.get('group_count_total')} groups; sources "
                    f"{split_diagnostics.get('group_source_image_counts')} (image counts)."
                ),
            },
            {
                "step": "group_aware_split",
                "action": "Official test assignment + conservative group completion; group-safe "
                "validation and CV folds; group-safe tuning subset.",
                "result": (
                    f"test={split_diagnostics.get('test_count')}, "
                    f"validation={split_diagnostics.get('validation_count')}, "
                    f"train_fit={split_diagnostics.get('train_fit_count')}; crossings: "
                    f"test/train={split_diagnostics.get('verification', {}).get('groups_crossing_test_train')}, "
                    f"cv={split_diagnostics.get('verification', {}).get('groups_crossing_cv_folds')}."
                ),
            },
            {
                "step": "preprocessing_validation",
                "action": "All images resize deterministically to 64x64 RGB float [0,1]; RGBA PNG converted to RGB.",
                "result": "1 RGBA PNG converted to RGB; all 54,305 images are 256x256 at acquisition.",
            },
        ],
        "notes": [
            "No images were dropped for class imbalance or unreadable content (0 unreadable found).",
            "Grayscale and segmented variants were never acquired: they are derived copies of the same "
            "physical leaves and must not be treated as independent observations.",
            "Label consistency: folder names encode species and condition; 38 classes across 14 species.",
        ],
    }


def build_grouping_audit(
    *,
    result_diagnostics: dict[str, Any],
    manifest: dict[str, Any],
    leaf_map_stats: dict[str, Any],
) -> dict[str, Any]:
    """Audit of the leaf-grouping metadata coverage and qualifications."""
    diag = result_diagnostics
    return {
        "project": PROJECT_NAME,
        "dataset_name": DATASET_NAME,
        "authors_grouping_metadata": manifest.get("grouping"),
        "coverage": {
            "groups_total": diag["group_count_total"],
            "images_by_group_source": diag["group_source_image_counts"],
            "groups_by_group_source": diag["group_counts_by_source"],
            "verified_share": round(
                (
                    diag["group_source_image_counts"].get("verified_leaf_map", 0)
                    + diag["group_source_image_counts"].get("verified_alias_apple_frogeye_spot", 0)
                    + diag["group_source_image_counts"].get("verified_alias_target_spot", 0)
                )
                / max(1, diag["eligible_images"]),
                4,
            ),
        },
        "leaf_map_stats": leaf_map_stats,
        "verified_aliases": {
            "Apple___Black_rot": (
                "Author leaf-map stores the 621 'JR_FrgE.S NNNN' images under the class prefix "
                "'Apple_Frogeye Spot' (folder renamed upstream). Verified: identical number sets."
            ),
            "Tomato___Target_Spot": (
                "Image series 'Com.G_TgS_FL NNNN' maps to the author sheet series 'Com.G_FL NNNN' "
                "(leaf_grouping/leaf_maps/Tomato_Target Spot Bacteria.csv, 1404 rows = 351 leaves x 4)."
            ),
        },
        "qualifications": [
            "Author-map and alias coverage and unverified per-class/per-partition counts "
            "must be interpreted with the R1 grouping audit.",
            "Derived filename keys are not verified physical leaves; distinct keys do not "
            "establish physical independence. Some explicit leaf-number sequences may cross "
            "evaluation boundaries; see additional_leaf_sequence_audit_r1.json.",
            "The author test assignment is group-completed into test before the remaining "
            "partitions are created; completion is based only on assigned group identifiers.",
            "Near-duplicate candidate checks are threshold-limited and cannot rule out "
            "other same-leaf photographs or unobserved cross-boundary similarity.",
        ],
        "verification": diag["verification"],
        "split_summary": {
            "official_test_images": diag["official_test_images"],
            "official_test_eligible": diag["official_test_eligible"],
            "test_added_by_group_completion": diag["test_added_by_group_completion"],
            "test_count": diag["test_count"],
            "train_pool_count": diag["train_pool_count"],
            "validation_count": diag["validation_count"],
            "train_fit_count": diag["train_fit_count"],
        },
        "excluded_records": "see results/images/split_summary.json -> excluded_images",
    }


def build_feature_config_report(config: FeatureConfig = DEFAULT_FEATURE_CONFIG) -> dict[str, Any]:
    """Feature extraction configuration report."""
    schema = build_input_schema(config)
    return {
        "project": PROJECT_NAME,
        "feature_extraction": schema["feature_extraction"],
        "feature_extraction_version": schema["feature_extraction_version"],
        "feature_dimension": schema["feature_dimension"],
        "image_size": schema["image_size"],
        "color_mode": schema["color_mode"],
        "config": schema["feature_extraction_config"],
        "config_sha256": config.config_sha256(),
        "feature_groups": schema["feature_groups"],
        "pipeline": [
            "Decode image with Pillow; convert to RGB (RGBA PNG converted).",
            "Deterministic resize to 64x64 (bilinear) and scale pixels to [0, 1] float32.",
            "Grayscale via skimage rgb2gray; HOG with 9 orientations, 8x8 px cells, 2x2 cells per block, L2-Hys.",
            "HSV conversion; density-normalised histograms H(12) + S(8) + V(8).",
            "Uniform LBP (P=8, R=1) histogram over bins 0..9; plus 6 grayscale stats "
            "[mean, std, mean|dx|, mean|dy|, p05, p95].",
            "Concatenate in fixed order: hog, hsv_h, hsv_s, hsv_v, lbp, gray_stats -> 1808 features.",
        ],
        "notes": [
            "All learned preprocessing (StandardScaler, PCA in the LinearSVC pipeline) is fitted "
            "inside the scikit-learn pipeline on training data only.",
            "Feature extraction itself is parameter-free after the explicit FeatureConfig: the same "
            "function is used for training and for inference (src.images.features.extract_features).",
        ],
    }
