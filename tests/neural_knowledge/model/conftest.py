"""Synthetic fixtures for the CP01 tests (never production evidence).

The mini dataset mirrors the real layout (38 canonical class folders, split CSV
with the real columns, SHA-256 inventory) with tiny generated images.
"""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.neural_knowledge.model.data import SPLIT_COLUMNS, SplitRow, load_split_manifest
from src.neural_knowledge.model.spec import load_canonical_class_names, sha256_bytes, sha256_file

TRAIN_PER_CLASS = 2
VALIDATION_PER_CLASS = 1
TEST_PER_CLASS = 1


@dataclass(frozen=True)
class MiniDataset:
    color_root: Path
    split_manifest: Path
    split_sha256: str
    rows: list[SplitRow]
    inventory: dict[str, tuple[int, str]]
    class_names: tuple[str, ...]


def _image(class_id: int, variant: int) -> Image.Image:
    rng = np.random.default_rng(1000 * class_id + variant)
    base = np.array([(class_id * 37) % 256, (class_id * 91) % 256, (class_id * 53) % 256], dtype=np.float64)
    pixels = np.clip(base + rng.normal(0, 20, size=(48, 48, 3)), 0, 255).astype(np.uint8)
    return Image.fromarray(pixels, mode="RGB")


@pytest.fixture(scope="session")
def class_names() -> tuple[str, ...]:
    return load_canonical_class_names()


@pytest.fixture(scope="session")
def mini_dataset(tmp_path_factory: pytest.TempPathFactory, class_names: tuple[str, ...]) -> MiniDataset:
    root = tmp_path_factory.mktemp("a6_mini")
    color = root / "raw" / "color"
    splits = [("train", TRAIN_PER_CLASS), ("validation", VALIDATION_PER_CLASS), ("test", TEST_PER_CLASS)]
    records, inventory = [], {}
    for class_id, name in enumerate(class_names):
        (color / name).mkdir(parents=True)
        variant = 0
        for split, count in splits:
            for index in range(count):
                relative = f"{name}/{split} image {index}.jpg"
                path = color / relative
                _image(class_id, variant).save(path, format="JPEG", quality=95)
                variant += 1
                data = path.read_bytes()
                inventory[relative] = (len(data), sha256_bytes(data))
                records.append(
                    {
                        "relative_path": relative,
                        "class_name": name,
                        "leaf_group": f"g{class_id:02d}-{split}-{index}",
                        "group_source": "synthetic",
                        "sequence_key": "",
                        "split": split,
                        "cv_fold": index % 3 if split == "train" else -1,
                        "in_tuning_subset": "True" if split == "train" and index == 0 else "False",
                        "official_test_member": "True" if split == "test" else "False",
                    }
                )
    manifest = root / "split_manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SPLIT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    rows = load_split_manifest(class_names, manifest)
    return MiniDataset(color, manifest, sha256_file(manifest), rows, inventory, class_names)


def export_random_artifact(
    directory: Path,
    mini: MiniDataset,
    *,
    architecture: str = "custom_cnn",
    run_kind: str = "smoke",
    seed: int = 0,
) -> dict:
    """Artifact from a randomly initialised model (tests the plumbing only)."""
    import torch

    from src.neural_knowledge.model.architectures import build_model
    from src.neural_knowledge.model.artifacts import export_artifacts
    from src.neural_knowledge.model.preprocessing import PreprocessSpec

    torch.manual_seed(seed)
    model = build_model(architecture)
    return export_artifacts(
        directory,
        state_dict=model.state_dict(),
        architecture=architecture,
        run_kind=run_kind,
        dropout=0.2,
        class_names=mini.class_names,
        preprocessing=PreprocessSpec(),
        score_type="softmax_uncalibrated",
        temperature=1.0,
        weights_provenance={"pretrained": False, "architecture": architecture, "reason": "test fixture"},
        data={"split_manifest_sha256": mini.split_sha256, "inventory_digest_sha256": hashlib.sha256(b"mini").hexdigest()},
        validation={},
        training={"note": "synthetic test fixture, not trained"},
        selection={},
        environment={},
        source_revision={"git_head": "test"},
        split_manifest_path=mini.split_manifest,
    )


@pytest.fixture(scope="session")
def smoke_artifact(tmp_path_factory: pytest.TempPathFactory, mini_dataset: MiniDataset) -> Path:
    pytest.importorskip("torch")
    directory = tmp_path_factory.mktemp("a6_artifact")
    export_random_artifact(directory, mini_dataset)
    return directory
