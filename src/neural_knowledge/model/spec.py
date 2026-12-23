"""Shared constants and helpers for the CP00 neural-knowledge contract (v1.0).

Standard library only: data verification, artifact checks and legacy server
start-up must never pull in PyTorch.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

SCHEMA_VERSION = "1.0"
CONTRACT_VERSION = "cp00-v1.0"
PROJECT_ID = "plant_disease_neural_knowledge"

REPO_ROOT = Path(__file__).resolve().parents[3]
CANONICAL_METADATA_PATH = REPO_ROOT / "models" / "images" / "metadata.json"
SPLIT_MANIFEST_PATH = REPO_ROOT / "results" / "images" / "split_manifest.csv"
DATASET_MANIFEST_PATH = REPO_ROOT / "data" / "plant_disease" / "manifest.json"

# Pinned provenance (verified, never assumed; see data.py).
SPLIT_MANIFEST_GIT_BLOB_SHA1 = "8c44903d68d2e01eee0ad79b76c5f3ec20612359"
DATASET_SOURCE_REVISION = "7f7ecc7e1eaca78107e3affe7cb5abd9427e139a"
DATASET_INVENTORY_DIGEST_SHA256 = "2ffd30e9502df7518ccf0481c6f6aa82ac8f478a538c8a27e48967abef7300ae"

NUM_CLASSES = 38
EMBEDDING_DIM = 128
INPUT_SIZE = 224
SEED = 42

EXPECTED_IMAGES_ON_DISK = 54_305
EXPECTED_ELIGIBLE_IMAGES = 54_284
EXPECTED_SPLIT_COUNTS = {"train": 38_513, "validation": 4_239, "test": 11_532}

ARCHITECTURES = ("custom_cnn", "mobilenet_v3_small", "efficientnet_b0")
TRANSFER_ARCHITECTURES = ("mobilenet_v3_small", "efficientnet_b0")
# Last spatial feature layer per architecture (Grad-CAM target).
CAM_TARGET_LAYERS = {
    "custom_cnn": "features.4",
    "mobilenet_v3_small": "features.12",
    "efficientnet_b0": "features.8",
}

# Only "full" runs are model candidates; smoke/pilot artifacts are refused by
# NeuralRuntime.load unless a caller explicitly opts in (tests / integration).
RUN_KINDS = ("smoke", "pilot", "full")
SCORE_TYPES = ("softmax_uncalibrated", "temperature_scaled_softmax")

# Model artifact directory (models/images_neural/).
METADATA_FILE = "metadata.json"
CHECKPOINT_FILE = "best_model.pt"
ARTIFACT_MANIFEST_FILE = "artifact_manifest.json"

# Train-only case index directory (consumed by workstream B).
CASE_EMBEDDINGS_FILE = "case_embeddings.npz"
CASE_EMBEDDINGS_KEY = "embeddings"
CASES_FILE = "cases.jsonl"
CASE_MANIFEST_FILE = "case_index_manifest.json"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_blob_sha1(data: bytes) -> str:
    """Git blob object id of ``data`` (lets us check blob pins without git)."""
    return hashlib.sha1(b"blob %d\x00" % len(data) + data).hexdigest()


def canonical_json_bytes(value: Any) -> bytes:
    """Deterministic JSON encoding used for class-map / preprocessing hashes."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")


def load_canonical_class_names(path: Path = CANONICAL_METADATA_PATH) -> tuple[str, ...]:
    """Canonical class order: ``class_names`` of models/images/metadata.json."""
    metadata = json.loads(Path(path).read_text(encoding="utf-8"))
    names = metadata.get("class_names")
    if (
        not isinstance(names, list)
        or len(names) != NUM_CLASSES
        or not all(isinstance(name, str) and name for name in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError(f"{path}: class_names must be {NUM_CLASSES} unique non-empty strings.")
    return tuple(names)


def class_map_sha256(class_names: Sequence[str]) -> str:
    """SHA-256 of the canonical JSON list of class names (index == class_id)."""
    return sha256_bytes(canonical_json_bytes(list(class_names)))


def case_id(relative_path: str) -> str:
    """Stable case identifier: SHA-256 of the UTF-8 relative path (contract)."""
    return hashlib.sha256(relative_path.encode("utf-8")).hexdigest()
