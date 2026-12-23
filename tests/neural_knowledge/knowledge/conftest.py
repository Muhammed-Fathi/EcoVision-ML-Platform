"""Synthetic fixtures for the CP02 tests.

SYNTHETIC: no vector here comes from a trained model and no file is a plant photo. Class ``i``
points along axis ``i`` of the 128-d space with a little fixed noise, so the nearest cases are
known in advance. Only the 38 class names are real.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest

from src.neural_knowledge.knowledge.retrieval import CaseIndex, class_map_sha256

ROOT = Path(__file__).resolve().parents[3]
CLASS_NAMES = tuple(
    json.loads((ROOT / "models/images/metadata.json").read_text(encoding="utf-8"))["class_names"]
)
MODEL_SHA256 = hashlib.sha256(b"SYNTHETIC checkpoint").hexdigest()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def unit(vector) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64)
    return (vector / np.linalg.norm(vector)).astype(np.float32)


def class_vector(class_id: int, seed: int = 0, noise: float = 0.02) -> np.ndarray:
    """A unit vector near axis ``class_id``."""
    vector = np.random.default_rng([class_id, seed]).normal(size=128) * noise
    vector[class_id] += 1.0
    return unit(vector)


def case_row(class_id: int, group: str, photo: str, split: str) -> dict:
    class_name = CLASS_NAMES[class_id]
    path = f"{class_name}/SYNTHETIC_{split}_{group}_{photo}.JPG"
    return {
        "case_id": sha256(path.encode("utf-8")),
        "relative_path": path,
        "class_id": class_id,
        "class_name": class_name,
        "leaf_group": f"SYNTHETIC::{class_name}::{split}::{group}",
        "image_sha256": sha256(b"SYNTHETIC image " + path.encode("utf-8")),
        "split": split,
    }


def rows_for(split: str, groups: int, photos: int) -> list[dict]:
    return [
        case_row(class_id, f"g{group}", f"p{photo}", split)
        for class_id in range(len(CLASS_NAMES))
        for group in range(groups)
        for photo in range(photos)
    ]


def vectors_for(rows: list[dict], seed: int = 0) -> np.ndarray:
    return np.stack(
        [class_vector(row["class_id"], seed + number) for number, row in enumerate(rows)]
    )


def to_jsonl(rows: list[dict]) -> bytes:
    return "".join(json.dumps(row) + "\n" for row in rows).encode("utf-8")


def to_npz(**arrays) -> bytes:
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    return buffer.getvalue()


class SyntheticExport:
    """An index export on disk whose parts can be altered before or after the hashes are bound."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory / "index"
        self.directory.mkdir()
        self.split_path = directory / "split_manifest.csv"
        self.rows = rows_for("train", groups=6, photos=2)
        self.embeddings = vectors_for(self.rows)
        self.other_rows = rows_for("validation", 1, 2) + rows_for("test", 1, 1)
        self.write_split(self.rows + self.other_rows)
        self.write()

    def write_split(self, rows: list[dict]) -> None:
        text = io.StringIO(newline="")
        writer = csv.DictWriter(
            text,
            ["relative_path", "class_name", "leaf_group", "split"],
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
        self.split_path.write_bytes(text.getvalue().encode("utf-8"))

    def write(self, *, embeddings_file: bytes | None = None, **manifest_changes) -> None:
        """Write all three files with matching hashes, apart from any ``manifest_changes``."""
        embeddings_file = embeddings_file or to_npz(embeddings=self.embeddings)
        cases_file = to_jsonl(self.rows)
        manifest = {
            "schema_version": "1.0",
            "model_sha256": MODEL_SHA256,
            "split_manifest_sha256": sha256(self.split_path.read_bytes()),
            "class_map_sha256": class_map_sha256(CLASS_NAMES),
            "case_embeddings_sha256": sha256(embeddings_file),
            "cases_sha256": sha256(cases_file),
            **manifest_changes,
        }
        (self.directory / "case_embeddings.npz").write_bytes(embeddings_file)
        (self.directory / "cases.jsonl").write_bytes(cases_file)
        (self.directory / "case_index_manifest.json").write_text(
            json.dumps({key: value for key, value in manifest.items() if value is not None}),
            encoding="utf-8",
        )

    def load(self, model_sha256: str = MODEL_SHA256) -> CaseIndex:
        return CaseIndex.load(self.directory, model_sha256, self.split_path)


@pytest.fixture
def export(tmp_path: Path) -> SyntheticExport:
    return SyntheticExport(tmp_path)


@pytest.fixture
def index(export: SyntheticExport) -> CaseIndex:
    return export.load()


@pytest.fixture
def synthetic():
    """The builders above, for tests that need more than a finished index."""

    class Builders:
        class_names = CLASS_NAMES
        model_sha256 = MODEL_SHA256
        root = ROOT
        case_row = staticmethod(case_row)
        class_vector = staticmethod(class_vector)
        rows_for = staticmethod(rows_for)
        sha256 = staticmethod(sha256)
        to_jsonl = staticmethod(to_jsonl)
        to_npz = staticmethod(to_npz)
        unit = staticmethod(unit)
        vectors_for = staticmethod(vectors_for)

    return Builders
