"""PlantVillage dataset loading, leaf-group assignment and group-aware splitting (A3).

This module implements the reusable, deterministic dataset logic used by the A3
notebook and tests:

1. Inventory loading from the committed acquisition manifest.
2. Reconstruction of physical-leaf groups from the authors' ``leaf-map.json``
   using the same filename-key normalisation as the authors' public dataset
   builder (``plant_village.py``, inspected in the pinned upstream revision —
   the upstream code itself is never executed).
3. Two *verified* filename-to-leaf-group aliases (documented below) where the
   author sheets use a different series prefix than the image filenames.
4. Explicit fallback grouping for images with no author grouping metadata.
5. Group-aware split construction:
   - held-out test partition anchored on the authors' official test assignment
     (``data_distribution_for_SVM/test_mapping.txt``) and repaired so that no
     assigned group and no exact duplicate crosses partitions; unverified
     groups may still contain the same physical leaf;
   - group-safe, class-stratified validation subset and 3-fold CV inside the
     training partition.
6. A group-safe, class-stratified tuning subset for bounded hyper-parameter
   search.

All ranks/orders are deterministic: paths are sorted and the single random
source is a fixed seed (``random_state=42``).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

PROJECT_NAME = "images"
RANDOM_STATE = 42

GROUP_SOURCE_VERIFIED = "verified_leaf_map"
GROUP_SOURCE_ALIAS_APPLE = "verified_alias_apple_frogeye_spot"
GROUP_SOURCE_ALIAS_TARGET = "verified_alias_target_spot"
GROUP_SOURCE_DERIVED = "derived_filename_key"
GROUP_SOURCE_INFERRED = "conservative_inferred_sequence"
GROUPING_POLICY_VERSION = "a3-r2-leaf-sequence-closure-v1"

# Verified filename→leaf-group aliases.
#
# (a) Apple___Black_rot: the author leaf-map stores these images under the
#     class prefix "Apple_Frogeye Spot" (the folder was renamed upstream, the
#     sheet was not). Verified: the 621 ``jr_frge.s NNNN`` keys match exactly
#     the 621 leaf-map keys under that prefix (identical number sets).
APPLE_LEAFMAP_PREFIX = "Apple_Frogeye Spot"
# (b) Tomato___Target_Spot: image series ``Com.G_TgS_FL NNNN`` versus the author
#     sheet series ``Com.G_FL NNNN`` (leaf_grouping/leaf_maps/
#     "Tomato_Target Spot Bacteria.csv", 1404 rows = 351 leaves x 4 photos).
#     Verified: number sets are identical and the sheet assigns exactly 4
#     consecutive photos per leaf.
TARGET_SPOT_KEY_RE = re.compile(r"^com\.g_tgs_fl\s+(\d+(?:\.\d+)?)$")
TARGET_SPOT_SHEET_PREFIX = "com.g_fl"
# Explicit series/leaf/day names imply repeat observations of the same leaf.
# Conservatively coalesce decimal photo suffixes across days within a series;
# these groups remain *derived*, not author-verified. No grouping across series.
GHLB_LEAF_DAY_RE = re.compile(
    r"^(ghlb(?:_ps)?)\s+leaf\s+(\d+)(?:\.\d+)?\s+day\s+\d+\s*(?:\.jpeg)?$"
)


class DatasetNotAcquiredError(FileNotFoundError):
    """Raised when the local dataset payload has not been acquired yet."""


# --------------------------------------------------------------------------
# Manifest / metadata loading
# --------------------------------------------------------------------------


def load_manifest(manifest_path: str | Path) -> dict[str, Any]:
    path = Path(manifest_path)
    if not path.exists():
        raise DatasetNotAcquiredError(
            f"Dataset manifest not found: {path}. "
            "Run `python scripts/download_plant_disease.py` first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def load_leaf_map(work_dir: str | Path) -> dict[str, list[str]]:
    path = Path(work_dir) / "leaf_grouping" / "leaf-map.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def load_official_test_paths(work_dir: str | Path) -> set[str]:
    """Relative paths (``<class>/<file>``) the authors assigned to the held-out test."""
    path = Path(work_dir) / "data_distribution_for_SVM" / "test_mapping.txt"
    if not path.exists():
        raise DatasetNotAcquiredError(
            f"Official test mapping not found: {path}. Re-run the acquisition script."
        )
    paths: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if "\t" not in line:
            continue
        source = line.split("\t", 1)[0].strip()
        prefix = "raw/color/"
        if source.startswith(prefix):
            source = source[len(prefix):]
        if source:
            paths.add(source)
    return paths


def resolve_color_root(work_dir: str | Path) -> Path:
    work = Path(work_dir)
    for candidate in (work / "raw" / "color",):
        if candidate.is_dir():
            return candidate
    raise DatasetNotAcquiredError(
        f"PlantVillage color images not found under {work}. "
        "Run `python scripts/download_plant_disease.py` first."
    )


# --------------------------------------------------------------------------
# Leaf-group assignment
# --------------------------------------------------------------------------


def leaf_lookup_key(filename: str) -> str:
    """Author-builder filename-key normalisation (from ``plant_village.py``).

    Documented upstream logic, re-implemented here in Python 3:
    drop ``_final_masked``, keep the segment after the last ``___``, cut at
    ``copy``, strip jpg/JPG/png/PNG extensions, lowercase and strip.
    """
    identifier = filename.replace("_final_masked", "")
    if "___" in identifier:
        identifier = identifier.split("___")[-1]
    identifier = identifier.split("copy")[0]
    for extension in (".jpg", ".JPG", ".png", ".PNG"):
        identifier = identifier.replace(extension, "")
    return identifier.strip().lower().strip()


def legacy_group_of_image(relative_path: str, leaf_map: dict[str, list[str]]) -> tuple[str, str]:
    """Return ``(group_id, group_source)`` for one image (``"<class>/<file>"``).

    Priority:
    1. author leaf-map exact class match (verified physical leaf);
    2. author leaf-map under a verified alias prefix (Apple Black_rot, Target Spot);
    3. derived filename key (explicitly *not* a verified physical-leaf id; used
       to keep same-series photos together; see the grouping qualification).
    """
    class_name, filename = relative_path.split("/", 1)
    key = leaf_lookup_key(filename)

    entries = leaf_map.get(key)
    if entries:
        class_matches = [e for e in entries if e.rsplit(":::", 1)[0] == class_name]
        if len(class_matches) == 1:
            return class_matches[0], GROUP_SOURCE_VERIFIED
        if class_name == "Apple___Black_rot":
            alias = [e for e in entries if e.rsplit(":::", 1)[0] == APPLE_LEAFMAP_PREFIX]
            if len(alias) == 1:
                return alias[0], GROUP_SOURCE_ALIAS_APPLE

    if class_name == "Tomato___Target_Spot":
        match = TARGET_SPOT_KEY_RE.match(key)
        if match:
            sheet_entries = leaf_map.get(f"{TARGET_SPOT_SHEET_PREFIX} {match.group(1)}")
            if sheet_entries:
                alias = [e for e in sheet_entries if e.rsplit(":::", 1)[0] == class_name]
                if len(alias) == 1:
                    return alias[0], GROUP_SOURCE_ALIAS_TARGET

    # Explicit leaf/day sequence is stronger evidence than unique filenames.
    # Treat the integer leaf number and series as a conservative derived group;
    # decimal suffixes are assumed to be photo variants, not separate leaves.
    if class_name == "Tomato___Late_blight":
        sequence = GHLB_LEAF_DAY_RE.fullmatch(key)
        if sequence:
            series, leaf = sequence.groups()
            return f"derived::{class_name}::{series}::leaf::{int(leaf)}", GROUP_SOURCE_DERIVED

    # Explicit fallback: derived filename key (not a verified physical leaf id).
    return f"derived::{class_name}::{key}", GROUP_SOURCE_DERIVED


_NUMBER_SERIES = {
    "Tomato___healthy": {"gh_hl"},
    "Tomato___Late_blight": {"ghlb2", "ghlb2es"},
}
_NUMBER_RE = re.compile(r"^(gh_hl|ghlb2|ghlb2es)\s+leaf\s+(\d+)(?:\.\d+)?\s*(?:jpg|\.jpeg)?$")


def explicit_sequence_key(relative_path: str) -> str | None:
    """Conservative same-class, same-series integer leaf key; not an author identity."""
    cls, filename = relative_path.split("/", 1)
    key = leaf_lookup_key(filename)
    day = GHLB_LEAF_DAY_RE.fullmatch(key) if cls == "Tomato___Late_blight" else None
    numbered = _NUMBER_RE.fullmatch(key)
    if day:
        series, number = day.groups()
    elif numbered and numbered.group(1) in _NUMBER_SERIES.get(cls, set()):
        series, number = numbered.groups()
    else:
        return None
    return f"sequence::{cls}::{series}::leaf::{int(number)}"


def group_of_image(relative_path: str, leaf_map: dict[str, list[str]]) -> tuple[str, str]:
    """Single-image grouping. Full datasets must also apply sequence closure."""
    group, source = legacy_group_of_image(relative_path, leaf_map)
    key = explicit_sequence_key(relative_path)
    if key and source == GROUP_SOURCE_DERIVED:
        return key, source  # keep the established per-image API; closure classifies it
    return group, source


def group_closure(paths: Sequence[str], leaf_map: dict[str, list[str]]):
    """Union author groups and explicit inferred sequence edges without splitting either.

    Return per-path component IDs, per-path source and relationship diagnostics.
    Source records original evidence, not an inferred claim of physical identity.
    """
    parent: dict[str, str] = {}
    def find(node):
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node
    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            lo, hi = sorted((a, b)); parent[hi] = lo
    base = {}; sources = {}; sequences = {}; links = Counter()
    for rel in paths:
        group, source = legacy_group_of_image(rel, leaf_map)
        node = "base::" + group
        base[rel] = node
        seq = explicit_sequence_key(rel)
        sequences[rel] = seq
        sources[rel] = (GROUP_SOURCE_INFERRED if seq and source == GROUP_SOURCE_DERIVED else source)
        find(node)
        if seq:
            union(node, seq)
            links[source] += 1
    groups = {rel: find(node) for rel, node in base.items()}
    return groups, sources, sequences, dict(sorted(links.items()))


def enumerate_images(color_root: str | Path) -> list[str]:
    """Sorted list of ``<class>/<filename>`` relative paths."""
    root = Path(color_root)
    rel_paths: list[str] = []
    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for file_path in sorted(class_dir.iterdir()):
            if file_path.is_file():
                rel_paths.append(f"{class_dir.name}/{file_path.name}")
    return rel_paths


# --------------------------------------------------------------------------
# Exact duplicate detection
# --------------------------------------------------------------------------


def _pixel_sha256(path: Path) -> str:
    import numpy as np
    from PIL import Image

    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"))
    return hashlib.sha256(array.tobytes()).hexdigest()


def find_exact_duplicate_clusters(
    color_root: str | Path, rel_paths: Sequence[str]
) -> tuple[list[list[str]], dict[str, str]]:
    """Pixel-identical duplicate clusters (decoded RGB content hash).

    Returns ``(clusters, excluded_map)`` where each cluster is sorted and
    ``excluded_map`` maps every non-canonical copy to its canonical image.
    """
    root = Path(color_root)
    by_hash: dict[str, list[str]] = defaultdict(list)
    for rel in rel_paths:
        by_hash[_pixel_sha256(root / rel)].append(rel)
    clusters = [sorted(members) for members in by_hash.values() if len(members) > 1]
    clusters.sort(key=lambda members: members[0])
    excluded: dict[str, str] = {}
    for members in clusters:
        canonical = members[0]
        for copy in members[1:]:
            excluded[copy] = canonical
    return clusters, excluded


# --------------------------------------------------------------------------
# Split structures
# --------------------------------------------------------------------------


@dataclass
class SplitResult:
    """Per-image split assignment plus auditable diagnostics."""

    records: list[dict[str, Any]] = field(default_factory=list)
    excluded: list[dict[str, str]] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _class_of(rel_path: str) -> str:
    return rel_path.split("/", 1)[0]


def _group_key(group_id: str) -> str:
    return group_id


def _assign_stratified_group_folds(
    rel_paths: Sequence[str],
    groups: dict[str, str],
    n_splits: int,
    seed: int = RANDOM_STATE,
    *,
    label: str = "fold",
) -> list[int]:
    """Assign each image to one of ``n_splits`` group-safe, class-stratified folds.

    Uses :class:`sklearn.model_selection.StratifiedGroupKFold` on the sorted
    image list. Deterministic for a fixed seed.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    labels = np.array([_class_of(p) for p in rel_paths])
    group_ids = np.array([groups[p] for p in rel_paths])
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_assign = np.full(len(rel_paths), -1, dtype=int)
    placeholder = np.zeros(len(rel_paths), dtype=int)
    for fold_index, (_, test_index) in enumerate(splitter.split(placeholder, labels, group_ids)):
        fold_assign[test_index] = fold_index
    if (fold_assign < 0).any():  # pragma: no cover - defensive
        raise RuntimeError(f"StratifiedGroupKFold did not assign every row ({label}).")
    return fold_assign.tolist()


def _select_group_safe_tuning_subset(
    rel_paths: Sequence[str],
    groups: dict[str, str],
    fraction: float = 0.28,
    target_images: int = 12000,
    seed: int = RANDOM_STATE,
) -> list[str]:
    """Deterministically choose whole leaf groups per class for bounded tuning.

    The subset keeps every class represented. Groups (never images) are sampled
    so that the tuning subset stays group-safe. Sized to approximately
    ``target_images`` images.
    """
    if fraction <= 0 or fraction > 1:
        raise ValueError("fraction must be in (0, 1].")
    by_class_groups: dict[str, set[str]] = defaultdict(set)
    for rel in rel_paths:
        by_class_groups[_class_of(rel)].add(groups[rel])

    rng = np.random.default_rng(seed)
    selected_groups: set[str] = set()
    class_order = sorted(by_class_groups)
    # Pass 1: proportional allocation by number of groups per class.
    for class_name in class_order:
        class_groups = sorted(by_class_groups[class_name])
        take = max(1, int(round(fraction * len(class_groups))))
        take = min(take, len(class_groups))
        perm = rng.permutation(len(class_groups))[:take]
        selected_groups.update(class_groups[i] for i in perm)

    subset = [rel for rel in rel_paths if groups[rel] in selected_groups]
    # If under target, grow proportionally in a second deterministic pass.
    if len(subset) < int(0.75 * target_images):
        for class_name in class_order:
            class_groups = sorted(g for g in by_class_groups[class_name] if g not in selected_groups)
            if not class_groups:
                continue
            extra = max(1, int(round(0.15 * len(by_class_groups[class_name]))))
            perm = rng.permutation(len(class_groups))[: min(extra, len(class_groups))]
            selected_groups.update(class_groups[i] for i in perm)
        subset = [rel for rel in rel_paths if groups[rel] in selected_groups]
    if not subset:
        raise RuntimeError("Tuning subset selection produced an empty subset.")
    return subset


def build_splits(
    color_root: str | Path,
    work_dir: str | Path,
    *,
    random_state: int = RANDOM_STATE,
    validation_splits: int = 10,
    cv_splits: int = 3,
    tuning_fraction: float = 0.28,
    tuning_target_images: int = 12000,
) -> SplitResult:
    """Build the group-aware partitions for A3.

    Steps (all deterministic):
    1. Enumerate all color images and reconstruct leaf groups.
    2. Detect exact pixel duplicates; exclude the non-canonical copies
       (documented, never silently kept).
    3. Held-out test partition: start from the authors' official test
       assignment. Any leaf group with at least one official-test image is
       *completed* into test (conservative repair: test images are never moved
       into training). This guarantees zero group/duplicate crossings while
       preserving every official test image.
    4. Training pool = remaining eligible images.
    5. Validation subset = one class-stratified, group-safe fold of the
       training pool (approximately 1/10), removed from model fitting and
       tuning.
    6. Order `train_fit` (training pool minus validation) and assign 3-fold
       group-safe, class-stratified CV folds.
    7. Group-safe tuning subset (whole leaf groups, all classes) restricted to
       `train_fit`, so tuning never touches the validation subset or the test
       partition.
    """
    root = Path(color_root)
    work = Path(work_dir)
    all_paths = enumerate_images(root)
    leaf_map = load_leaf_map(work)
    official_test = load_official_test_paths(work)

    unknown_official = sorted(p for p in official_test if not (root / p).exists())
    if unknown_official:
        raise ValueError(
            f"Official test mapping references {len(unknown_official)} files that do not exist "
            f"in the color dataset, e.g. {unknown_official[:5]}."
        )

    # Leaf groups for every image.
    group_of, group_source, sequence_of, sequence_links = group_closure(all_paths, leaf_map)
    # R1 test membership was group-completion of the same official test set.
    # Preserve it before completing the stronger R2 components into test.
    legacy_group = {rel: legacy_group_of_image(rel, leaf_map)[0] for rel in all_paths}

    # Exact duplicate audit.
    clusters, excluded_map = find_exact_duplicate_clusters(root, all_paths)
    excluded_records = [
        {
            "relative_path": copy_rel,
            "reason": "exact_duplicate",
            "duplicate_of": canonical,
            "class_name": _class_of(copy_rel),
        }
        for copy_rel, canonical in sorted(excluded_map.items())
    ]
    eligible = [rel for rel in all_paths if rel not in excluded_map]
    eligible_set = set(eligible)

    # Official test assignment on eligible images; complete crossing groups.
    official_test_eligible = {p for p in eligible if p in official_test}
    legacy_test_groups = {legacy_group[p] for p in official_test_eligible}
    previous_test = {p for p in eligible if legacy_group[p] in legacy_test_groups}
    groups_with_test: set[str] = {group_of[p] for p in previous_test}
    test_set = {p for p in eligible if group_of[p] in groups_with_test}
    train_pool = sorted(p for p in eligible if p not in test_set)
    added_to_test = sorted(test_set - official_test_eligible)

    # Validation subset: class-stratified, group-safe fold of the training pool.
    val_fold = _assign_stratified_group_folds(
        train_pool, group_of, validation_splits, random_state, label="validation"
    )
    validation_set = {p for p, f in zip(train_pool, val_fold) if f == 0}
    train_fit = [p for p in train_pool if p not in validation_set]

    # Ensure every class present in the training pool is represented in validation.
    classes_train_pool = sorted({_class_of(p) for p in train_pool})
    for class_name in classes_train_pool:
        if any(_class_of(p) == class_name for p in validation_set):
            continue
        candidates = [p for p in train_fit if _class_of(p) == class_name]
        if not candidates:
            continue
        move_group = group_of[candidates[0]]
        moved = {p for p in train_fit if group_of[p] == move_group}
        validation_set |= moved
        train_fit = [p for p in train_fit if p not in moved]

    # CV folds within train_fit (group-safe, class-stratified).
    cv_fold = _assign_stratified_group_folds(
        train_fit, group_of, cv_splits, random_state, label="cv"
    )
    cv_fold_of = dict(zip(train_fit, cv_fold))

    # Tuning subset (whole leaf groups, inside train_fit only).
    tuning_subset = sorted(
        _select_group_safe_tuning_subset(
            train_fit,
            group_of,
            fraction=tuning_fraction,
            target_images=tuning_target_images,
            seed=random_state,
        )
    )
    tuning_set = set(tuning_subset)

    records: list[dict[str, Any]] = []
    for rel in all_paths:
        if rel not in eligible_set:
            continue
        if rel in test_set:
            split = "test"
        elif rel in validation_set:
            split = "validation"
        else:
            split = "train"
        records.append(
            {
                "relative_path": rel,
                "class_name": _class_of(rel),
                "leaf_group": group_of[rel],
                "group_source": group_source[rel],
                "sequence_key": sequence_of[rel],
                "split": split,
                "cv_fold": -1 if split != "train" else int(cv_fold_of[rel]),
                "in_tuning_subset": rel in tuning_set,
                "official_test_member": rel in official_test_eligible,
            }
        )

    # -------- verification diagnostics --------
    test_groups = {group_of[p] for p in test_set}
    train_groups = {group_of[p] for p in train_pool}
    val_groups = {group_of[p] for p in validation_set}
    fit_groups = {group_of[p] for p in train_fit}
    tuning_groups = {group_of[p] for p in tuning_subset}
    test_fold_groups = defaultdict(set)
    for rel, fold in zip(train_fit, cv_fold):
        test_fold_groups[fold].add(group_of[rel])
    fold_overlap = 0
    fold_ids = sorted(test_fold_groups)
    for i, fi in enumerate(fold_ids):
        for fj in fold_ids[i + 1:]:
            fold_overlap += len(test_fold_groups[fi] & test_fold_groups[fj])

    def class_dist(paths: Iterable[str]) -> dict[str, int]:
        return dict(sorted(Counter(_class_of(p) for p in paths).items()))

    diagnostics = {
        "total_images_on_disk": len(all_paths),
        "excluded_images": len(excluded_records),
        "eligible_images": len(eligible),
        "official_test_images": len(official_test),
        "official_test_eligible": len(official_test_eligible),
        "test_added_by_group_completion": len(added_to_test),
        "test_count": len(test_set),
        "train_pool_count": len(train_pool),
        "validation_count": len(validation_set),
        "train_fit_count": len(train_fit),
        "cv_folds": cv_splits,
        "cv_fold_sizes": dict(sorted(Counter(cv_fold).items())),
        "tuning_subset_count": len(tuning_subset),
        "tuning_subset_groups": len(tuning_groups),
        "group_count_total": len(set(group_of.values())),
        "group_counts_by_source": dict(sorted(Counter(
            source for _, source in sorted({group_of[p]: group_source[p] for p in eligible}.items())
        ).items())),
        "group_source_image_counts": dict(sorted(Counter(group_source[p] for p in eligible).items())),
        "sequence_links_by_original_source": sequence_links,
        "previous_test_count": len(previous_test),
        "previous_test_moved_out": len(previous_test - test_set),
        "new_test_since_previous": len(test_set - previous_test),
        "verification": {
            "groups_crossing_test_train": len(test_groups & train_groups),
            "groups_crossing_validation_train_fit": len(val_groups & fit_groups),
            "groups_crossing_cv_folds": fold_overlap,
            "groups_crossing_tuning_validation": len(tuning_groups & val_groups),
            "tuning_groups_outside_train_fit": len(tuning_groups - fit_groups),
            "exact_duplicate_excluded_count": len(excluded_records),
            "exact_duplicate_clusters": len(clusters),
            "classes_in_test": len({_class_of(p) for p in test_set}),
            "classes_in_train_pool": len({_class_of(p) for p in train_pool}),
            "classes_in_validation": len({_class_of(p) for p in validation_set}),
            "classes_in_train_fit": len({_class_of(p) for p in train_fit}),
            "classes_in_tuning_subset": len({_class_of(p) for p in tuning_subset}),
            "previous_test_moved_out": len(previous_test - test_set),
            "official_test_retained_fraction": (
                len(official_test_eligible) / len(official_test) if official_test else None
            ),
        },
        "class_distribution": {
            "all_eligible": class_dist(eligible),
            "test": class_dist(test_set),
            "train_pool": class_dist(train_pool),
            "validation": class_dist(validation_set),
            "train_fit": class_dist(train_fit),
            "tuning_subset": class_dist(tuning_subset),
        },
        "group_size_distribution": dict(
            sorted(Counter(Counter(group_of[p] for p in eligible).values()).items())
        ),
        "official_test_class_distribution": class_dist(official_test_eligible),
        "added_to_test_class_distribution": class_dist(added_to_test),
        "random_state": random_state,
    }

    verification = diagnostics["verification"]
    if verification["groups_crossing_test_train"] != 0:
        raise RuntimeError("Leaf-group leakage between test and training partitions.")
    if verification["groups_crossing_validation_train_fit"] != 0:
        raise RuntimeError("Leaf-group leakage between validation and train_fit partitions.")
    if verification["groups_crossing_cv_folds"] != 0:
        raise RuntimeError("Leaf-group leakage between CV folds.")
    if verification["groups_crossing_tuning_validation"] != 0:
        raise RuntimeError("Leaf-group leakage between tuning subset and validation subset.")
    if verification["tuning_groups_outside_train_fit"] != 0:
        raise RuntimeError("Tuning subset is not contained in train_fit.")

    return SplitResult(records=records, excluded=excluded_records, diagnostics=diagnostics)


def split_assignment_digest(records: Sequence[dict[str, Any]]) -> str:
    """Deterministic digest of the (path, split, cv_fold, tuning) assignment."""
    digest = hashlib.sha256()
    for record in sorted(records, key=lambda r: r["relative_path"]):
        digest.update(
            f"{record['relative_path']}|{record['split']}|{record['cv_fold']}|"
            f"{int(record['in_tuning_subset'])}|{record['leaf_group']}\n".encode("utf-8")
        )
    return digest.hexdigest()
