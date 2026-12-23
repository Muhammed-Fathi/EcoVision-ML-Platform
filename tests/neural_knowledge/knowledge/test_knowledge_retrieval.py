"""CaseIndex: verified loading, exact ranking and leakage prevention (synthetic vectors)."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from src.neural_knowledge.knowledge.retrieval import CaseIndexError, class_map_sha256

RESULT_FIELDS = ["case_id", "class_id", "class_name", "cosine_similarity"]


# --- ranking ---------------------------------------------------------------------------------


def expected_ranking(export, query, k, skipped_groups=()):
    """Slow reference: score each row alone, sort, keep the first photo of each group."""
    query = query.astype(np.float64)
    scored = []
    for row, vector in zip(export.rows, export.embeddings.astype(np.float64)):
        cosine = float(np.sum(query * vector) / np.linalg.norm(query) / np.linalg.norm(vector))
        scored.append((-cosine, row["case_id"], row["leaf_group"]))
    used, result = set(skipped_groups), []
    for cosine, case_id, group in sorted(scored):
        if group not in used:
            used.add(group)
            result.append((case_id, -cosine))
    return result[:k]


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("k", [1, 5, 40])
def test_retrieval_matches_a_slow_reference(export, index, synthetic, seed, k):
    query = synthetic.unit(np.random.default_rng(seed).normal(size=128))
    found = index.retrieve(query, k)
    expected = expected_ranking(export, query, k)
    assert [case["case_id"] for case in found] == [case_id for case_id, _ in expected]
    assert [case["cosine_similarity"] for case in found] == pytest.approx(
        [cosine for _, cosine in expected], abs=1e-12
    )


def test_results_have_only_the_contract_fields_and_name_no_file(index, synthetic):
    found = index.retrieve(synthetic.class_vector(7, seed=999))
    assert len(found) == 5
    for case in found:
        assert list(case) == RESULT_FIELDS
        assert case["class_name"] == synthetic.class_names[7] and case["class_id"] == 7
        assert type(case["cosine_similarity"]) is float
    assert "SYNTHETIC" not in json.dumps(found)


def test_search_covers_every_class_whatever_the_nearest_one_is(index):
    found = index.retrieve(np.full(128, 1 / np.sqrt(128), dtype=np.float32), k=38 * 6)
    assert {case["class_id"] for case in found} == set(range(38))


@pytest.mark.parametrize("dropped_rows", [0, 1, 2, 3])
def test_equal_similarities_are_ordered_by_case_id(export, synthetic, dropped_rows):
    # BLAS computes the last few rows differently when the row count is not a multiple of its
    # block size, so identical vectors get unequal products there. The tie must survive that.
    kept = len(export.rows) - dropped_rows
    export.rows, export.embeddings = export.rows[:kept], export.embeddings[:kept]
    export.embeddings[::3] = synthetic.class_vector(3, seed=1)
    export.write()
    index = export.load()
    tied_ids = {row["case_id"] for row in export.rows[::3]}
    for seed in range(20):
        query = synthetic.unit(np.random.default_rng(seed).normal(size=128))
        tied = [case for case in index.retrieve(query, k=300) if case["case_id"] in tied_ids]
        assert len({case["cosine_similarity"] for case in tied}) == 1
        assert [case["case_id"] for case in tied] == sorted(case["case_id"] for case in tied)


def test_row_order_of_the_export_does_not_change_the_result(export, synthetic):
    query = synthetic.unit(np.random.default_rng(8).normal(size=128))
    before = list(export.load().retrieve(query, k=50))
    order = np.random.default_rng(1).permutation(len(export.rows))
    export.rows = [export.rows[row] for row in order]
    export.embeddings = export.embeddings[order]
    export.write()
    assert list(export.load().retrieve(query, k=50)) == before


def test_each_leaf_group_appears_once_and_short_results_are_not_padded(export, index, synthetic):
    found = index.retrieve(synthetic.class_vector(0, seed=50), k=10_000)
    group_of = {row["case_id"]: row["leaf_group"] for row in export.rows}
    assert len(found) == len({group_of[case["case_id"]] for case in found}) == 38 * 6


def test_runtime_batch_of_one_is_accepted(index, synthetic):
    query = synthetic.class_vector(4, seed=70)
    assert index.retrieve(query[np.newaxis]) == index.retrieve(query)


@pytest.mark.parametrize(
    "query",
    [
        np.zeros(128, dtype=np.float32),
        np.ones(128, dtype=np.float32),
        np.full(128, np.nan, dtype=np.float32),
        np.eye(1, 127, dtype=np.float32)[0],
        np.eye(2, 128, dtype=np.float32),
        np.eye(1, 128, dtype=np.int64)[0],
    ],
    ids=["zero", "not unit", "nan", "127 values", "two rows", "integers"],
)
def test_bad_query_is_rejected(index, query):
    with pytest.raises(ValueError):
        index.retrieve(query)


@pytest.mark.parametrize("k", [0, -1, 2.0, True, None])
def test_bad_k_is_rejected(index, synthetic, k):
    with pytest.raises(ValueError):
        index.retrieve(synthetic.class_vector(0), k)


# --- leakage prevention ----------------------------------------------------------------------


def test_excluding_a_case_also_excludes_other_photos_of_that_leaf(export, index):
    row = export.rows[0]
    sibling = export.rows[1]
    assert row["leaf_group"] == sibling["leaf_group"]
    query = export.embeddings[0]
    assert index.retrieve(query, 1)[0]["case_id"] == row["case_id"]

    found = index.retrieve(query, 10_000, exclude_case_id=row["case_id"])
    assert len(found) == 38 * 6 - 1
    assert not {row["case_id"], sibling["case_id"]} & {case["case_id"] for case in found}
    assert found == index.retrieve(query, 10_000, exclude_leaf_group=row["leaf_group"])


def test_excluding_two_different_groups_drops_both(export, index):
    first, second = export.rows[0], export.rows[2]
    found = index.retrieve(
        export.embeddings[0],
        10_000,
        exclude_case_id=first["case_id"],
        exclude_leaf_group=second["leaf_group"],
    )
    assert len(found) == 38 * 6 - 2


def test_ids_outside_the_index_exclude_nothing(export, index, synthetic):
    query = synthetic.class_vector(1, seed=5)
    validation = export.other_rows[0]
    assert index.retrieve(query) == index.retrieve(
        query,
        exclude_case_id=validation["case_id"],
        exclude_leaf_group=validation["leaf_group"],
    )


@pytest.mark.parametrize(
    "exclusion",
    [
        {"exclude_case_id": "Apple___Apple_scab/photo.JPG"},
        {"exclude_case_id": ""},
        {"exclude_leaf_group": ""},
        {"exclude_leaf_group": 3},
    ],
)
def test_malformed_exclusion_is_an_error_not_a_silent_leak(index, synthetic, exclusion):
    with pytest.raises(ValueError):
        index.retrieve(synthetic.class_vector(0), **exclusion)


@pytest.mark.parametrize("position", [0, -1], ids=["validation image", "test image"])
@pytest.mark.parametrize("claimed", ["its own split", "train"])
def test_held_out_images_cannot_enter_the_index(export, synthetic, position, claimed):
    held_out = dict(export.other_rows[position])
    if claimed == "train":
        held_out["split"] = "train"
    export.rows.append(held_out)
    export.embeddings = np.vstack([export.embeddings, synthetic.class_vector(0, seed=77)])
    export.write()
    with pytest.raises(CaseIndexError, match="not in the train partition"):
        export.load()


def test_split_whose_leaf_group_crosses_partitions_is_rejected(export):
    export.other_rows[0]["leaf_group"] = export.rows[0]["leaf_group"]
    export.write_split(export.rows + export.other_rows)
    export.write()
    with pytest.raises(CaseIndexError, match="leaf group crosses partitions"):
        export.load()


# --- invalid model, index and case records ---------------------------------------------------


@pytest.mark.parametrize("model_sha256", ["0" * 64, "", None, "A" * 64])
def test_wrong_or_malformed_model_hash_is_rejected(export, model_sha256):
    with pytest.raises(CaseIndexError, match="model_sha256"):
        export.load(model_sha256)


@pytest.mark.parametrize(
    "field",
    [
        "model_sha256",
        "split_manifest_sha256",
        "class_map_sha256",
        "case_embeddings_sha256",
        "cases_sha256",
    ],
)
@pytest.mark.parametrize(
    "value", ["0" * 64, "not a digest", None], ids=["wrong", "malformed", "absent"]
)
def test_every_manifest_hash_is_enforced(export, field, value):
    export.write(**{field: value})
    with pytest.raises(CaseIndexError, match=field):
        export.load()


@pytest.mark.parametrize(
    "name", ["case_embeddings.npz", "cases.jsonl", "case_index_manifest.json"]
)
def test_missing_file_is_rejected_without_revealing_its_folder(export, name):
    (export.directory / name).unlink()
    with pytest.raises(CaseIndexError, match=name) as error:
        export.load()
    assert str(export.directory) not in str(error.value)


@pytest.mark.parametrize("name", ["case_embeddings.npz", "cases.jsonl"])
def test_file_changed_after_export_is_rejected(export, name):
    path = export.directory / name
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(CaseIndexError, match="does not match"):
        export.load()


def test_split_changed_after_export_is_rejected(export):
    export.write_split((export.rows + export.other_rows)[:-1])
    with pytest.raises(CaseIndexError, match="split_manifest_sha256"):
        export.load()


@pytest.mark.parametrize(
    "text",
    [
        "",
        "[]",
        "{",
        '{"schema_version": "1.0", "schema_version": "1.0"}',
        pytest.param("[" * 200_000, id="deeply nested"),
    ],
)
def test_unreadable_manifest_is_rejected(export, text):
    (export.directory / "case_index_manifest.json").write_text(text, encoding="utf-8")
    with pytest.raises(CaseIndexError):
        export.load()


def test_unknown_schema_version_is_rejected(export):
    export.write(schema_version="2.0")
    with pytest.raises(CaseIndexError, match="schema_version"):
        export.load()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"class_id": 1}, "canonical ID"),
        ({"class_id": 38}, "canonical ID"),
        ({"class_id": False}, "canonical ID"),
        ({"class_name": "Apple___Unknown_blight"}, "class_name differs"),
        ({"leaf_group": "SYNTHETIC::elsewhere"}, "leaf_group differs"),
        ({"relative_path": "Apple___Apple_scab/not_listed.JPG"}, "not in the split"),
        ({"relative_path": "../../etc/passwd"}, "not in the split"),
        ({"relative_path": None}, "not in the split"),
        ({"case_id": "0" * 64}, "case_id is not"),
        ({"image_sha256": "xyz"}, "image_sha256 is not"),
        ({"note": "extra field"}, "fields differ"),
    ],
)
def test_invalid_case_record_is_rejected(export, change, message):
    # Row 0 is class 0; its manifest hash is recomputed, so only the row check can object.
    export.rows[0] = {**export.rows[0], **change}
    export.write()
    with pytest.raises(CaseIndexError, match=f"row 1: .*{message}"):
        export.load()


def test_repeated_case_is_rejected(export):
    export.rows.append(export.rows[0])
    export.embeddings = np.vstack([export.embeddings, export.embeddings[:1]])
    export.write()
    with pytest.raises(CaseIndexError, match="duplicate case_id"):
        export.load()


def test_same_image_under_two_names_is_rejected(export):
    export.rows[5]["image_sha256"] = export.rows[0]["image_sha256"]
    export.write()
    with pytest.raises(CaseIndexError, match="duplicate image_sha256"):
        export.load()


def test_path_that_leaves_its_class_folder_is_rejected_even_if_the_split_lists_it(
    export, synthetic
):
    path = "Apple___Apple_scab/../../secret.JPG"
    export.rows[0].update(relative_path=path, case_id=synthetic.sha256(path.encode()))
    export.write_split(export.rows + export.other_rows)
    export.write()
    with pytest.raises(CaseIndexError, match="leaves its class folder"):
        export.load()


def broken_vectors(kind: str, good: np.ndarray, to_npz) -> bytes:
    bad = good.copy()
    if kind == "nan":
        bad[0, 0] = np.nan
    elif kind == "not unit":
        bad[0] *= 1.01
    elif kind == "zero":
        bad[0] = 0
    return {
        "float64": lambda: to_npz(embeddings=good.astype(np.float64)),
        "wrong width": lambda: to_npz(embeddings=good[:, :64]),
        "wrong row count": lambda: to_npz(embeddings=good[:-1]),
        "wrong name": lambda: to_npz(vectors=good),
        "extra array": lambda: to_npz(embeddings=good, labels=good),
        "pickled objects": lambda: to_npz(embeddings=good.astype(object)),
        "not an archive": lambda: b"not an archive",
    }.get(kind, lambda: to_npz(embeddings=bad))()


@pytest.mark.parametrize(
    "kind",
    [
        "nan",
        "not unit",
        "zero",
        "float64",
        "wrong width",
        "wrong row count",
        "wrong name",
        "extra array",
        "pickled objects",
        "not an archive",
    ],
)
def test_invalid_vectors_are_rejected(export, synthetic, kind):
    export.write(embeddings_file=broken_vectors(kind, export.embeddings, synthetic.to_npz))
    with pytest.raises(CaseIndexError, match="case_embeddings.npz"):
        export.load()


def test_loading_never_unpickles(export, synthetic, tmp_path):
    marker = tmp_path / "unpickled"

    class Payload:
        def __reduce__(self):
            return Path.touch, (marker,)

    vectors = export.embeddings.astype(object)
    vectors[0, 0] = Payload()
    export.write(embeddings_file=synthetic.to_npz(embeddings=vectors))
    with pytest.raises(CaseIndexError, match="not a plain NPZ archive"):
        export.load()
    assert not marker.exists()


# --- case images -----------------------------------------------------------------------------


@pytest.fixture
def stored_image(export, tmp_path):
    """Row 0 with an image on disk. The bytes are a synthetic marker, not a photo."""
    content = b"SYNTHETIC image bytes"
    export.rows[0]["image_sha256"] = hashlib.sha256(content).hexdigest()
    export.write()
    image_root = tmp_path / "color"
    path = image_root / export.rows[0]["relative_path"]
    path.parent.mkdir(parents=True)
    path.write_bytes(content)
    return export.load(), export.rows[0]["case_id"], image_root, path


def test_indexed_image_is_read_and_checked(stored_image):
    index, case_id, image_root, path = stored_image
    assert index.read_case_image(case_id, image_root) == b"SYNTHETIC image bytes"
    path.write_bytes(b"changed")
    with pytest.raises(CaseIndexError, match="differs"):
        index.read_case_image(case_id, image_root)


def test_only_indexed_images_can_be_read(export, stored_image):
    index, _, image_root, _ = stored_image
    for unknown in (export.other_rows[0]["case_id"], "../../etc/passwd", ""):
        with pytest.raises(KeyError):
            index.read_case_image(unknown, image_root)
    with pytest.raises(CaseIndexError, match="cannot be read") as error:
        index.read_case_image(export.rows[1]["case_id"], image_root)
    assert str(image_root) not in str(error.value)


def test_image_read_is_bounded_and_confined(stored_image, tmp_path):
    index, case_id, image_root, path = stored_image
    with pytest.raises(CaseIndexError, match="larger"):
        index.read_case_image(case_id, image_root, max_bytes=5)
    outside = tmp_path / "outside.JPG"
    outside.write_bytes(path.read_bytes())
    path.unlink()
    try:
        path.symlink_to(outside)
    except OSError:
        pytest.skip("This system does not allow symbolic links.")
    with pytest.raises(CaseIndexError, match="outside"):
        index.read_case_image(case_id, image_root)


def test_symlink_loop_is_reported_without_its_path(stored_image):
    index, case_id, image_root, path = stored_image
    path.unlink()
    try:
        path.symlink_to(path)
    except OSError:
        pytest.skip("This system does not allow symbolic links.")
    with pytest.raises(CaseIndexError, match="cannot be read") as error:
        index.read_case_image(case_id, image_root)
    assert str(image_root) not in str(error.value)


# --- the real taxonomy and split -------------------------------------------------------------


def test_sorted_split_classes_are_the_canonical_class_order(synthetic):
    split_path = synthetic.root / "results/images/split_manifest.csv"
    data = split_path.read_bytes()
    blob = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    assert blob == "8c44903d68d2e01eee0ad79b76c5f3ec20612359"  # fixed by the contract
    with split_path.open(encoding="utf-8", newline="") as file:
        names = {row["class_name"] for row in csv.DictReader(file)}
    assert tuple(sorted(names)) == synthetic.class_names
    assert len(synthetic.class_names) == 38
    assert class_map_sha256(synthetic.class_names) == (
        "71dedf3af61f1c348b6f72a6ee6e4169523f4325c0c4c823ae56e2131cfca66e"
    )


def test_index_over_the_real_training_partition(export, synthetic):
    """All 38,513 real training rows and image hashes, but SYNTHETIC random vectors."""
    export.split_path = synthetic.root / "results/images/split_manifest.csv"
    inventory = json.loads(
        (synthetic.root / "data/plant_disease/manifest.json").read_text(encoding="utf-8")
    )["inventory"]["rows"]
    image_sha256 = {path: digest for path, _, digest in inventory}
    with export.split_path.open(encoding="utf-8", newline="") as file:
        members = list(csv.DictReader(file))
    export.rows = [
        {
            "case_id": synthetic.sha256(row["relative_path"].encode("utf-8")),
            "relative_path": row["relative_path"],
            "class_id": synthetic.class_names.index(row["class_name"]),
            "class_name": row["class_name"],
            "leaf_group": row["leaf_group"],
            "image_sha256": image_sha256[row["relative_path"]],
            "split": "train",
        }
        for row in members
        if row["split"] == "train"
    ]
    vectors = np.random.default_rng(42).normal(size=(len(export.rows), 128))
    export.embeddings = (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(
        np.float32
    )
    export.write()
    index = export.load()
    assert len(index) == 38_513

    row, query = export.rows[100], export.embeddings[100]
    assert index.retrieve(query)[0]["case_id"] == row["case_id"]
    group_of = {case["case_id"]: case["leaf_group"] for case in export.rows}
    found = index.retrieve(query, 50, exclude_case_id=row["case_id"])
    assert len({group_of[case["case_id"]] for case in found} - {row["leaf_group"]}) == 50
