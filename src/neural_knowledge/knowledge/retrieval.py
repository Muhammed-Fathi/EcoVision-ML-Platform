"""Train-only neural case index: verified loading and exact cosine retrieval.

Implements ``CaseIndex`` from the "Knowledge B" part of docs/A6_NEURAL_KNOWLEDGE_CONTRACT.md.

The training workstream exports an index as three files in one directory:

    case_embeddings.npz        one float32 array "embeddings", shape [N, 128], unit rows
    cases.jsonl                N rows with the CASE_FIELDS below, in the same order
    case_index_manifest.json   the MANIFEST_FIELDS below

Loading is all or nothing: any mismatch raises ``CaseIndexError``. Messages name files and rows
but never full paths, so they are safe to log.
"""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ._common import is_int, is_sha256, parse_json, sha256_hex

SCHEMA_VERSION = "1.0"
EMBEDDING_DIM = 128
UNIT_NORM_TOLERANCE = 1e-3

MANIFEST_NAME = "case_index_manifest.json"
EMBEDDINGS_NAME = "case_embeddings.npz"
CASES_NAME = "cases.jsonl"

MANIFEST_FIELDS = (
    "schema_version",
    "model_sha256",
    "split_manifest_sha256",
    "class_map_sha256",
    "case_embeddings_sha256",
    "cases_sha256",
)
CASE_FIELDS = frozenset(
    {
        "case_id",
        "relative_path",
        "class_id",
        "class_name",
        "leaf_group",
        "image_sha256",
        "split",
    }
)
SPLIT_FIELDS = ("relative_path", "class_name", "leaf_group", "split")
SPLITS = frozenset({"train", "validation", "test"})


class CaseIndexError(ValueError):
    """The case index, or a file it depends on, failed verification."""


@dataclass(frozen=True)
class IndexBinding:
    """Identity of one verified index. A policy is approved for exactly one of these."""

    index_sha256: str
    model_sha256: str
    split_manifest_sha256: str
    class_names: tuple[str, ...]


class RetrievedCases(list):
    """The contract's ``list[dict]`` plus the identity of the verified index behind it.

    ``reason`` compares that identity with the policy. A plain list, including a slice or a
    filtered copy of this one, has no identity and so can never lead to "supported".
    """

    def __init__(self, cases: Iterable[dict], binding: IndexBinding) -> None:
        super().__init__(cases)
        self.binding = binding


def class_map_sha256(class_names: Sequence[str]) -> str:
    """SHA-256 of the ordered class names written as compact JSON: ``["A","B"]``."""
    return sha256_hex(json.dumps(list(class_names), separators=(",", ":")).encode("utf-8"))


def read_bytes(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as exc:
        raise CaseIndexError(f"Cannot read {path.name}.") from exc


def parse_manifest(data: bytes, name: str, fields: Sequence[str]) -> dict:
    """Parse a binding manifest whose ``*_sha256`` fields must all be SHA-256 digests."""
    try:
        manifest = parse_json(data.decode("utf-8"))
    except ValueError as exc:
        raise CaseIndexError(f"{name} is not valid JSON.") from exc
    if not isinstance(manifest, dict):
        raise CaseIndexError(f"{name} is not a JSON object.")
    missing = [field for field in fields if field not in manifest]
    if missing:
        raise CaseIndexError(f"{name} lacks {', '.join(missing)}.")
    if manifest["schema_version"] != SCHEMA_VERSION:
        raise CaseIndexError(f"{name} has an unsupported schema_version.")
    for field in fields:
        if field.endswith("_sha256") and not is_sha256(manifest[field]):
            raise CaseIndexError(f"{name}: {field} is not a lowercase SHA-256 digest.")
    return manifest


def check_hashes(manifest: Mapping, name: str, actual: Mapping[str, str]) -> None:
    for field, digest in actual.items():
        if manifest[field] != digest:
            raise CaseIndexError(f"{name}: {field} does not match.")


def parse_split(data: bytes) -> dict[str, dict[str, str]]:
    """Read the split manifest by path, and confirm no leaf group crosses partitions."""
    try:
        reader = csv.DictReader(io.StringIO(data.decode("utf-8"), newline=""))
        rows = list(reader)
    except (csv.Error, UnicodeDecodeError) as exc:
        raise CaseIndexError("The split manifest is not a readable CSV file.") from exc
    if not set(SPLIT_FIELDS) <= set(reader.fieldnames or ()):
        raise CaseIndexError("The split manifest lacks a required column.")

    by_path: dict[str, dict[str, str]] = {}
    split_of_group: dict[str, str] = {}
    for number, row in enumerate(rows, start=1):
        if not all(row[field] for field in SPLIT_FIELDS) or row["split"] not in SPLITS:
            raise CaseIndexError(f"Split manifest row {number} is incomplete.")
        if row["relative_path"] in by_path:
            raise CaseIndexError(f"Split manifest row {number} repeats an image.")
        if split_of_group.setdefault(row["leaf_group"], row["split"]) != row["split"]:
            raise CaseIndexError(f"Split manifest row {number}: leaf group crosses partitions.")
        by_path[row["relative_path"]] = row
    if not by_path:
        raise CaseIndexError("The split manifest has no rows.")
    return by_path


def canonical_class_names(split: Mapping[str, Mapping[str, str]]) -> tuple[str, ...]:
    """Class names in ID order.

    The contract fixes IDs by the order in models/images/metadata.json, which is plain string
    order. Sorting the split's names therefore gives the same list without a further input; a
    test holds the two files to that, and ``class_map_sha256`` holds the checkpoint to it.
    """
    return tuple(sorted({row["class_name"] for row in split.values()}))


def _is_dataset_path(relative_path: str, class_name: str) -> bool:
    """True only for ``<class_name>/<file name>``, the one layout used under raw/color."""
    folder, _, name = relative_path.partition("/")
    return (
        folder == class_name
        and name not in ("", ".", "..")
        and not any(character in name for character in '/\\:\0')
    )


def _case_problem(
    row: object,
    partition: str,
    split: Mapping[str, Mapping[str, str]],
    class_ids: Mapping[str, int],
) -> str | None:
    if not isinstance(row, dict) or row.keys() != CASE_FIELDS:
        return "fields differ from the contract"
    path = row["relative_path"]
    if not isinstance(path, str) or path not in split:
        return "image is not in the split manifest"
    member = split[path]
    if row["split"] != partition or member["split"] != partition:
        return f"image is not in the {partition} partition"
    if row["class_name"] != member["class_name"]:
        return "class_name differs from the split manifest"
    if row["leaf_group"] != member["leaf_group"]:
        return "leaf_group differs from the split manifest"
    if not is_int(row["class_id"]) or row["class_id"] != class_ids[member["class_name"]]:
        return "class_id is not the canonical ID"
    if not _is_dataset_path(path, member["class_name"]):
        return "relative_path leaves its class folder"
    if row["case_id"] != sha256_hex(path.encode("utf-8")):
        return "case_id is not the SHA-256 of relative_path"
    if not is_sha256(row["image_sha256"]):
        return "image_sha256 is not a lowercase SHA-256 digest"
    return None


def parse_cases(
    data: bytes,
    name: str,
    partition: str,
    split: Mapping[str, Mapping[str, str]],
    class_names: Sequence[str],
) -> list[dict]:
    """Read case rows and check each against the split manifest."""
    try:
        lines = data.decode("utf-8").split("\n")
    except UnicodeDecodeError as exc:
        raise CaseIndexError(f"{name} is not UTF-8.") from exc
    if lines[-1] == "":
        lines.pop()

    class_ids = {class_name: class_id for class_id, class_name in enumerate(class_names)}
    cases: list[dict] = []
    seen: dict[str, set[str]] = {"case_id": set(), "image_sha256": set()}
    for number, line in enumerate(lines, start=1):
        try:
            row = parse_json(line)
        except ValueError as exc:
            raise CaseIndexError(f"{name} row {number}: not valid JSON.") from exc
        problem = _case_problem(row, partition, split, class_ids)
        if problem:
            raise CaseIndexError(f"{name} row {number}: {problem}.")
        for field, values in seen.items():
            if row[field] in values:
                raise CaseIndexError(f"{name} row {number}: duplicate {field}.")
            values.add(row[field])
        cases.append(row)
    if not cases:
        raise CaseIndexError(f"{name} has no rows.")
    return cases


def parse_arrays(
    data: bytes,
    name: str,
    columns: Mapping[str, int],
    rows: int,
    *,
    integer_columns: Mapping[str, int] | None = None,
) -> dict:
    """Read the named finite float32 arrays, each shaped [rows, its column count].

    ``columns`` are required. ``integer_columns`` (CP05A canonical v1.0) names
    optional int64 label arrays shaped [rows] whose values must lie in
    ``[0, vocab)``; callers must still validate them against row metadata.
    Without ``integer_columns`` the archive must hold exactly ``columns``.
    """
    integer_columns = dict(integer_columns or {})
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
    except Exception as exc:  # numpy, zipfile and zlib each raise their own types
        raise CaseIndexError(f"{name} is not a plain NPZ archive.") from exc
    if integer_columns:
        if not set(columns) <= arrays.keys() <= set(columns) | set(integer_columns):
            raise CaseIndexError(
                f"{name} must hold {', '.join(columns)}"
                f" plus optionally: {', '.join(integer_columns)}."
            )
    elif arrays.keys() != columns.keys():
        raise CaseIndexError(f"{name} must hold exactly: {', '.join(columns)}.")
    for key, array in arrays.items():
        if key in integer_columns:
            if array.dtype != np.int64:
                raise CaseIndexError(f"{name}: {key} is not int64.")
            if array.shape != (rows,):
                raise CaseIndexError(f"{name}: {key} is not shaped [{rows}].")
            if (array < 0).any() or (array >= integer_columns[key]).any():
                raise CaseIndexError(f"{name}: {key} holds an out-of-range class id.")
            continue
        if array.dtype != np.float32:
            raise CaseIndexError(f"{name}: {key} is not float32.")
        if array.shape != (rows, columns[key]):
            raise CaseIndexError(f"{name}: {key} is not shaped [{rows}, {columns[key]}].")
        if not np.isfinite(array).all():
            raise CaseIndexError(f"{name}: {key} contains a non-finite value.")
    return arrays


def _to_unit(vectors: np.ndarray) -> np.ndarray:
    """Check that rows have unit length, then remove the remaining float32 rounding error."""
    vectors = vectors.astype(np.float64)
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if (np.abs(norms - 1.0) > UNIT_NORM_TOLERANCE).any():
        raise ValueError("an embedding is not L2-normalized")
    return vectors / norms


class CaseIndex:
    """Exact nearest-case search over verified training embeddings. Build it with ``load``."""

    def __init__(self, embeddings: np.ndarray, cases: list[dict], binding: IndexBinding) -> None:
        # Sorted by case_id, so that a stable sort on similarity breaks ties by case_id.
        order = sorted(range(len(cases)), key=lambda row: cases[row]["case_id"])
        self._cases = [cases[row] for row in order]
        self._embeddings = embeddings[order]
        self._embeddings.setflags(write=False)
        self._row_of_case = {case["case_id"]: row for row, case in enumerate(self._cases)}
        self.binding = binding

    def __len__(self) -> int:
        return len(self._cases)

    def rows(self) -> list[dict]:
        """Copies of the verified case rows, for offline audits. They name images: do not show."""
        return [dict(case) for case in self._cases]

    @classmethod
    def load(
        cls, index_dir: Path, expected_model_sha256: str, split_manifest: Path
    ) -> CaseIndex:
        """Load an index, or raise ``CaseIndexError`` if any binding or row is wrong."""
        if not is_sha256(expected_model_sha256):
            raise CaseIndexError("expected_model_sha256 is not a lowercase SHA-256 digest.")
        index_dir = Path(index_dir)
        # Each file is read once, so the bytes that are hashed are the bytes that are parsed.
        manifest_bytes = read_bytes(index_dir / MANIFEST_NAME)
        embeddings_bytes = read_bytes(index_dir / EMBEDDINGS_NAME)
        cases_bytes = read_bytes(index_dir / CASES_NAME)
        split_bytes = read_bytes(Path(split_manifest))

        manifest = parse_manifest(manifest_bytes, MANIFEST_NAME, MANIFEST_FIELDS)
        split = parse_split(split_bytes)
        class_names = canonical_class_names(split)
        check_hashes(
            manifest,
            MANIFEST_NAME,
            {
                "model_sha256": expected_model_sha256,
                "split_manifest_sha256": sha256_hex(split_bytes),
                "class_map_sha256": class_map_sha256(class_names),
                "case_embeddings_sha256": sha256_hex(embeddings_bytes),
                "cases_sha256": sha256_hex(cases_bytes),
            },
        )

        cases = parse_cases(cases_bytes, CASES_NAME, "train", split, class_names)
        arrays = parse_arrays(
            embeddings_bytes, EMBEDDINGS_NAME, {"embeddings": EMBEDDING_DIM}, len(cases)
        )
        try:
            embeddings = _to_unit(arrays["embeddings"])
        except ValueError as exc:
            raise CaseIndexError(f"{EMBEDDINGS_NAME}: {exc}.") from exc
        binding = IndexBinding(
            index_sha256=sha256_hex(manifest_bytes),
            model_sha256=manifest["model_sha256"],
            split_manifest_sha256=manifest["split_manifest_sha256"],
            class_names=class_names,
        )
        return cls(embeddings, cases, binding)

    def retrieve(
        self,
        embedding: np.ndarray,
        k: int = 5,
        *,
        exclude_case_id: str | None = None,
        exclude_leaf_group: str | None = None,
    ) -> list[dict]:
        """Return the nearest training cases, at most one per leaf group.

        Every class is searched; nothing here depends on the classifier's prediction. Cases are
        ordered by falling cosine similarity, then by ``case_id``. If fewer than ``k`` groups
        remain, fewer cases are returned: a second photo of the same leaf is not more evidence.

        Excluding an indexed case also excludes the rest of its leaf group. An ID or group that
        is not in the index, such as that of a validation image, excludes nothing.
        """
        query = np.asarray(embedding)
        if query.shape == (1, EMBEDDING_DIM):  # one row of the runtime's [N, 128] output
            query = query[0]
        if query.shape != (EMBEDDING_DIM,) or not np.issubdtype(query.dtype, np.floating):
            raise ValueError(f"embedding must hold {EMBEDDING_DIM} floating-point values.")
        if not np.isfinite(query).all():
            raise ValueError("embedding contains a non-finite value.")
        query = _to_unit(query)
        if not is_int(k) or k < 1:
            raise ValueError("k must be a positive integer.")

        used_groups: set[str] = set()
        if exclude_case_id is not None:
            if not is_sha256(exclude_case_id):
                raise ValueError("exclude_case_id is not a case ID.")
            row = self._row_of_case.get(exclude_case_id)
            if row is not None:
                used_groups.add(self._cases[row]["leaf_group"])
        if exclude_leaf_group is not None:
            if not isinstance(exclude_leaf_group, str) or not exclude_leaf_group:
                raise ValueError("exclude_leaf_group is not a leaf group name.")
            used_groups.add(exclude_leaf_group)

        # einsum, not "@": BLAS can give bit-identical rows different products depending on
        # their position, and equal similarities must stay equal for the case_id tie-break.
        similarity = np.einsum("ij,j->i", self._embeddings, query).clip(-1.0, 1.0)
        nearest: list[dict] = []
        for row in np.argsort(-similarity, kind="stable"):
            case = self._cases[row]
            if case["leaf_group"] in used_groups:
                continue
            used_groups.add(case["leaf_group"])
            nearest.append(
                {
                    "case_id": case["case_id"],
                    "class_id": case["class_id"],
                    "class_name": case["class_name"],
                    "cosine_similarity": float(similarity[row]),
                }
            )
            if len(nearest) == k:
                break
        return RetrievedCases(nearest, self.binding)

    def read_case_image(
        self, case_id: str, image_root: Path, *, max_bytes: int = 5 * 1024 * 1024
    ) -> bytes:
        """Return the exact image that was indexed, read from below ``image_root``.

        Only indexed IDs can be read. An unknown ID raises ``KeyError``; a missing, oversized,
        changed or escaping file raises ``CaseIndexError``.
        """
        case = self._cases[self._row_of_case[case_id]]
        try:
            root = Path(image_root).resolve(strict=True)
            path = (root / case["relative_path"]).resolve(strict=True)
            if not path.is_relative_to(root):
                raise CaseIndexError("The case image is outside the image folder.")
            with path.open("rb") as file:
                data = file.read(max_bytes + 1)
        except (OSError, RuntimeError) as exc:  # RuntimeError: symlink loop, before Python 3.13
            raise CaseIndexError("The case image cannot be read.") from exc
        if len(data) > max_bytes:
            raise CaseIndexError("The case image is larger than the limit.")
        if sha256_hex(data) != case["image_sha256"]:
            raise CaseIndexError("The case image differs from the one that was indexed.")
        return data
