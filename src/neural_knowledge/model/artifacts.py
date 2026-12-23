"""Model artifact writing and fail-closed verification (no PyTorch at import).

``artifact_manifest.json`` binds the checkpoint, metadata, class order,
preprocessing, split manifest, source revision and weight provenance.
"""

from __future__ import annotations

import io
import json
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from .preprocessing import PreprocessSpec
from .spec import (
    ARCHITECTURES,
    ARTIFACT_MANIFEST_FILE,
    CAM_TARGET_LAYERS,
    CHECKPOINT_FILE,
    EMBEDDING_DIM,
    METADATA_FILE,
    NUM_CLASSES,
    PROJECT_ID,
    RUN_KINDS,
    SCHEMA_VERSION,
    SCORE_TYPES,
    SPLIT_MANIFEST_PATH,
    TRANSFER_ARCHITECTURES,
    canonical_json_bytes,
    class_map_sha256,
    load_canonical_class_names,
    sha256_bytes,
    sha256_file,
)

MAX_JSON_BYTES = 5 * 1024 * 1024
MAX_CHECKPOINT_BYTES = 512 * 1024 * 1024


class ArtifactVerificationError(RuntimeError):
    """Artifacts are missing, inconsistent, tampered with or unqualified."""


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_bytes(path, json_bytes(value))


def read_json_object(path: Path) -> tuple[dict[str, Any], bytes]:
    path = Path(path)
    if not path.is_file():
        raise ArtifactVerificationError(f"Missing artifact file: {path.name}")
    if path.stat().st_size > MAX_JSON_BYTES:
        raise ArtifactVerificationError(f"{path.name} is implausibly large.")
    data = path.read_bytes()
    try:
        value = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ArtifactVerificationError(f"{path.name} is not valid UTF-8 JSON.") from exc
    if not isinstance(value, dict):
        raise ArtifactVerificationError(f"{path.name} must be a JSON object.")
    return value, data


def export_artifacts(
    artifact_dir: Path,
    *,
    state_dict: dict[str, Any],
    architecture: str,
    run_kind: str,
    dropout: float,
    class_names: Sequence[str],
    preprocessing: PreprocessSpec,
    score_type: str,
    temperature: float,
    weights_provenance: dict[str, Any],
    data: dict[str, Any],
    validation: dict[str, Any],
    training: dict[str, Any],
    selection: dict[str, Any],
    environment: dict[str, Any],
    source_revision: dict[str, Any],
    split_manifest_path: Path = SPLIT_MANIFEST_PATH,
) -> dict[str, Any]:
    """Write ``best_model.pt``, ``metadata.json`` and ``artifact_manifest.json``."""
    import torch

    artifact_dir = Path(artifact_dir)
    buffer = io.BytesIO()
    torch.save({k: v.detach().cpu().contiguous() for k, v in state_dict.items()}, buffer)
    checkpoint = buffer.getvalue()
    checkpoint_sha = sha256_bytes(checkpoint)
    split_sha = sha256_file(split_manifest_path)
    if data.get("split_manifest_sha256") != split_sha:
        raise ArtifactVerificationError("Training data used a different split manifest than the one being bound.")
    created = datetime.now(timezone.utc).isoformat(timespec="seconds")
    preprocessing_meta = preprocessing.to_metadata()
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "project": PROJECT_ID,
        "task_type": "image_classification",
        "run_kind": run_kind,
        "architecture": architecture,
        "architecture_config": {"dropout": dropout, "classifier": "cosine", "embedding_norm": "l2"},
        "num_classes": NUM_CLASSES,
        "embedding_dim": EMBEDDING_DIM,
        "cam_target_layer": CAM_TARGET_LAYERS[architecture],
        "class_names": list(class_names),
        "class_map_sha256": class_map_sha256(class_names),
        "preprocessing": preprocessing_meta,
        "score_type": score_type,
        "temperature": float(temperature),
        "checkpoint_file": CHECKPOINT_FILE,
        "checkpoint_sha256": checkpoint_sha,
        "checkpoint_format": "torch state_dict (tensors only; load with weights_only=True)",
        "weights_provenance": weights_provenance,
        "data": data,
        "validation": validation,
        "training": training,
        "selection": selection,
        "environment": environment,
        "source_revision": source_revision,
        "created_at_utc": created,
    }
    metadata_bytes = json_bytes(metadata)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "kind": "neural_model_artifact",
        "run_kind": run_kind,
        "architecture": architecture,
        "model_sha256": checkpoint_sha,
        "files": {
            CHECKPOINT_FILE: {"sha256": checkpoint_sha, "size_bytes": len(checkpoint)},
            METADATA_FILE: {"sha256": sha256_bytes(metadata_bytes), "size_bytes": len(metadata_bytes)},
        },
        "class_map_sha256": metadata["class_map_sha256"],
        "preprocessing_sha256": sha256_bytes(canonical_json_bytes(preprocessing_meta)),
        "split_manifest_sha256": split_sha,
        "dataset_inventory_digest_sha256": data.get("inventory_digest_sha256"),
        "dataset_source_revision": data.get("source_revision"),
        "source_revision": source_revision,
        "weights_provenance": weights_provenance,
        "created_at_utc": created,
    }
    artifact_dir.mkdir(parents=True, exist_ok=True)
    (artifact_dir / ARTIFACT_MANIFEST_FILE).unlink(missing_ok=True)  # manifest is written last
    atomic_write_bytes(artifact_dir / CHECKPOINT_FILE, checkpoint)
    atomic_write_bytes(artifact_dir / METADATA_FILE, metadata_bytes)
    atomic_write_json(artifact_dir / ARTIFACT_MANIFEST_FILE, manifest)
    return manifest


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ArtifactVerificationError(message)


def load_verified_artifacts(
    artifact_dir: Path,
    *,
    allow_unqualified: bool = False,
    split_manifest_path: Path = SPLIT_MANIFEST_PATH,
) -> tuple[dict[str, Any], dict[str, Any], bytes]:
    """Return ``(metadata, manifest, checkpoint_bytes)`` or raise (fail closed)."""
    artifact_dir = Path(artifact_dir)
    _require(artifact_dir.is_dir(), "Artifact directory does not exist.")
    manifest, _ = read_json_object(artifact_dir / ARTIFACT_MANIFEST_FILE)
    metadata, metadata_bytes = read_json_object(artifact_dir / METADATA_FILE)
    files = manifest.get("files")
    _require(
        manifest.get("schema_version") == SCHEMA_VERSION
        and manifest.get("kind") == "neural_model_artifact"
        and isinstance(files, dict)
        and set(files) == {CHECKPOINT_FILE, METADATA_FILE},
        "Unsupported or incomplete artifact manifest.",
    )
    _require(files[METADATA_FILE].get("sha256") == sha256_bytes(metadata_bytes), "metadata.json checksum mismatch.")

    _require(metadata.get("schema_version") == SCHEMA_VERSION, "Unsupported metadata schema version.")
    _require(metadata.get("project") == PROJECT_ID, "Metadata belongs to a different project.")
    architecture = metadata.get("architecture")
    _require(architecture in ARCHITECTURES, f"Unknown architecture {architecture!r}.")
    run_kind = metadata.get("run_kind")
    _require(run_kind in RUN_KINDS and manifest.get("run_kind") == run_kind, "Inconsistent run_kind.")
    _require(manifest.get("architecture") == architecture, "Manifest architecture mismatch.")
    _require(
        metadata.get("num_classes") == NUM_CLASSES and metadata.get("embedding_dim") == EMBEDDING_DIM,
        "Unexpected class count or embedding dimension.",
    )
    _require(metadata.get("cam_target_layer") == CAM_TARGET_LAYERS[architecture], "Unexpected CAM target layer.")

    canonical = load_canonical_class_names()
    _require(tuple(metadata.get("class_names") or ()) == canonical, "Class names/order differ from the canonical map.")
    expected_map = class_map_sha256(canonical)
    _require(
        metadata.get("class_map_sha256") == expected_map and manifest.get("class_map_sha256") == expected_map,
        "Class map checksum mismatch.",
    )
    preprocessing = metadata.get("preprocessing")
    PreprocessSpec.from_metadata(preprocessing)  # raises on anything unsupported
    _require(
        manifest.get("preprocessing_sha256") == sha256_bytes(canonical_json_bytes(preprocessing)),
        "Preprocessing checksum mismatch.",
    )
    score_type, temperature = metadata.get("score_type"), metadata.get("temperature")
    _require(score_type in SCORE_TYPES, f"Unsupported score_type {score_type!r}.")
    _require(
        isinstance(temperature, (int, float)) and math.isfinite(temperature) and temperature > 0,
        "Temperature must be a positive finite number.",
    )
    _require(score_type == "temperature_scaled_softmax" or temperature == 1.0, "Uncalibrated scores require T=1.")
    _require(Path(split_manifest_path).is_file(), "Split manifest not available to verify provenance.")
    split_sha = sha256_file(split_manifest_path)
    trained_on = metadata.get("data", {}).get("split_manifest_sha256") if isinstance(metadata.get("data"), dict) else None
    _require(
        manifest.get("split_manifest_sha256") == split_sha and trained_on == split_sha,
        "Artifact was built against a different split manifest.",
    )

    provenance = metadata.get("weights_provenance")
    _require(isinstance(provenance, dict), "Missing weight provenance.")
    if run_kind != "full":
        _require(
            allow_unqualified,
            f"Artifact is a {run_kind!r} run, not a fully trained model; refusing to load it.",
        )
    elif architecture in TRANSFER_ARCHITECTURES:
        _require(provenance.get("pretrained") is True, "Full transfer model lacks verified pretrained weights.")

    checkpoint_path = artifact_dir / CHECKPOINT_FILE
    _require(checkpoint_path.is_file(), "Missing checkpoint file.")
    _require(checkpoint_path.stat().st_size <= MAX_CHECKPOINT_BYTES, "Checkpoint is implausibly large.")
    checkpoint = checkpoint_path.read_bytes()
    digest = sha256_bytes(checkpoint)
    _require(
        digest == manifest.get("model_sha256")
        and digest == files[CHECKPOINT_FILE].get("sha256")
        and digest == metadata.get("checkpoint_sha256"),
        "Checkpoint checksum mismatch.",
    )
    return metadata, manifest, checkpoint
