"""Train-only case index export (consumed by CP02) and validation outputs.

Index directory layout::

    case_embeddings.npz        key "embeddings": float32 [N, 128], unit norm
    cases.jsonl                row i describes embeddings[i]
    case_index_manifest.json   canonical CP05A v1.0 manifest: top-level
                               ``case_embeddings_sha256`` / ``cases_sha256`` plus
                               model/split/class-map bindings (consumed by CP02
                               ``CaseIndex.load``)

Validation directory layout::

    validation_outputs.npz     keys "logits", "embeddings", "labels"
    validation_cases.jsonl     row i describes validation_outputs row i
    validation_manifest.json   canonical CP05A v1.0 manifest: top-level
                               ``validation_outputs_sha256`` /
                               ``validation_cases_sha256`` plus bindings and
                               ``score_type`` / ``temperature`` (consumed by
                               CP02 ``select_policy``)

Only *train* rows enter the index. Validation logits/embeddings go to a
separate directory for threshold selection. Test rows are never read.
"""

from __future__ import annotations

import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

import numpy as np

from .artifacts import atomic_write_bytes, atomic_write_json
from .data import SplitRow, rows_for_split, subsample_per_class
from .spec import (
    CASE_EMBEDDINGS_FILE,
    CASE_EMBEDDINGS_KEY,
    CASE_MANIFEST_FILE,
    CASES_FILE,
    EMBEDDING_DIM,
    NUM_CLASSES,
    SCHEMA_VERSION,
    SEED,
    SPLIT_MANIFEST_PATH,
    canonical_json_bytes,
    case_id,
    class_map_sha256,
    git_blob_sha1,
    sha256_bytes,
)

if TYPE_CHECKING:  # pragma: no cover
    from .runtime import NeuralRuntime

VALIDATION_OUTPUTS_FILE = "validation_outputs.npz"
VALIDATION_CASES_FILE = "validation_cases.jsonl"
VALIDATION_MANIFEST_FILE = "validation_manifest.json"
# Pre-CP05A name; removed on write so a directory never holds two manifests.
_LEGACY_MANIFEST_FILE = "manifest.json"
CASE_ROW_KEYS = ("case_id", "relative_path", "class_id", "class_name", "leaf_group", "image_sha256", "split")


def case_record(row: SplitRow, inventory: Mapping[str, tuple[int, str]]) -> dict[str, Any]:
    return {
        "case_id": case_id(row.relative_path),
        "relative_path": row.relative_path,
        "class_id": row.class_id,
        "class_name": row.class_name,
        "leaf_group": row.leaf_group,
        "image_sha256": inventory[row.relative_path][1],
        "split": row.split,
    }


def compute_outputs(
    runtime: "NeuralRuntime",
    rows: Sequence[SplitRow],
    *,
    inventory: Mapping[str, tuple[int, str]],
    color_root: Path,
    batch_size: int = 32,
    num_workers: int = 2,
    log: Callable[[str], None] = print,
) -> tuple[np.ndarray, np.ndarray]:
    """``(logits [N, 38], embeddings [N, 128])`` in row order; bytes verified."""
    import torch
    from torch.utils.data import DataLoader

    from .torch_data import VerifiedImageDataset

    dataset = VerifiedImageDataset(rows, color_root, runtime.preprocessing, inventory)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    logits = np.empty((len(rows), NUM_CLASSES), dtype=np.float32)
    embeddings = np.empty((len(rows), EMBEDDING_DIM), dtype=np.float32)
    done = 0
    with torch.no_grad():
        for images, indices in loader:
            batch_logits, batch_embeddings = runtime.forward_tensor(images.to(runtime.device))
            index = indices.numpy()
            logits[index] = batch_logits.float().cpu().numpy()
            embeddings[index] = batch_embeddings.float().cpu().numpy()
            done += len(index)
            if done % (batch_size * 100) < batch_size:
                log(f"  embedded {done}/{len(rows)}")
    norms = np.linalg.norm(embeddings, axis=1)
    if not (np.isfinite(embeddings).all() and np.allclose(norms, 1.0, atol=1e-4)):
        raise RuntimeError("Embeddings are not finite unit vectors.")
    return logits, embeddings


def _jsonl(records: Sequence[dict[str, Any]]) -> bytes:
    return "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records).encode("utf-8")


def _npz(**arrays: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    return buffer.getvalue()


def _bindings(runtime: "NeuralRuntime", split_manifest_path: Path) -> dict[str, Any]:
    split_bytes = Path(split_manifest_path).read_bytes()
    split_sha = sha256_bytes(split_bytes)
    trained_on = runtime.metadata.get("data", {}).get("split_manifest_sha256")
    if trained_on and trained_on != split_sha:
        raise ValueError("The model was trained against a different split manifest.")
    return {
        "model_sha256": runtime.model_sha256,
        "checkpoint_sha256": runtime.model_sha256,
        "model_run_kind": runtime.metadata["run_kind"],
        "split_manifest_sha256": split_sha,
        "split_manifest_git_blob_sha1": git_blob_sha1(split_bytes),
        "class_map_sha256": class_map_sha256(runtime.class_names),
        "preprocessing_sha256": sha256_bytes(canonical_json_bytes(runtime.metadata["preprocessing"])),
        "dataset_inventory_digest_sha256": runtime.metadata.get("data", {}).get("inventory_digest_sha256"),
    }


def _write_bundle(
    output_dir: Path,
    files: Mapping[str, bytes],
    manifest: dict[str, Any],
    manifest_file: str = CASE_MANIFEST_FILE,
) -> dict[str, Any]:
    """Write ``files`` then the canonical manifest for this bundle kind.

    Every file also gets a top-level ``<stem>_sha256`` field (for example
    ``case_embeddings_sha256``), which is the field CP02 verifies. The nested
    ``files`` table is kept as CP01 provenance; CP02 ignores unknown fields.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for stale in {manifest_file, CASE_MANIFEST_FILE, _LEGACY_MANIFEST_FILE}:
        (output_dir / stale).unlink(missing_ok=True)  # manifest is written last
    manifest["files"] = {
        name: {"sha256": sha256_bytes(data), "size_bytes": len(data)} for name, data in files.items()
    }
    for name, data in files.items():
        manifest[f"{Path(name).stem}_sha256"] = sha256_bytes(data)
    manifest["created_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for name, data in files.items():
        atomic_write_bytes(output_dir / name, data)
    atomic_write_json(output_dir / manifest_file, manifest)
    return manifest


def _select(split_rows: Sequence[SplitRow], split: str, per_class: int | None, run_kind: str) -> tuple[list[SplitRow], bool]:
    rows = rows_for_split(split_rows, split)
    total = len(rows)
    if per_class is not None:
        if run_kind == "full":
            raise ValueError("A full model's index/outputs must cover the complete split.")
        rows = subsample_per_class(rows, per_class, SEED)
    return rows, len(rows) == total


def export_case_index(
    runtime: "NeuralRuntime",
    *,
    split_rows: Sequence[SplitRow],
    inventory: Mapping[str, tuple[int, str]],
    color_root: Path,
    output_dir: Path,
    batch_size: int = 32,
    num_workers: int = 2,
    per_class: int | None = None,
    split_manifest_path: Path = SPLIT_MANIFEST_PATH,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Write the train-only case index for ``runtime``."""
    bindings = _bindings(runtime, split_manifest_path)
    rows, complete = _select(split_rows, "train", per_class, bindings["model_run_kind"])
    _, embeddings = compute_outputs(
        runtime, rows, inventory=inventory, color_root=color_root,
        batch_size=batch_size, num_workers=num_workers, log=log,
    )
    records = [case_record(row, inventory) for row in rows]
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "kind": "neural_case_index",
        **bindings,
        "split": "train",
        "complete_train_split": complete,
        "rows": len(rows),
        "embedding_dim": EMBEDDING_DIM,
        "dtype": "float32",
        "npz_key": CASE_EMBEDDINGS_KEY,
        "row_keys": list(CASE_ROW_KEYS),
    }
    files = {CASE_EMBEDDINGS_FILE: _npz(**{CASE_EMBEDDINGS_KEY: embeddings}), CASES_FILE: _jsonl(records)}
    return _write_bundle(output_dir, files, manifest)


def export_validation_outputs(
    runtime: "NeuralRuntime",
    *,
    split_rows: Sequence[SplitRow],
    inventory: Mapping[str, tuple[int, str]],
    color_root: Path,
    output_dir: Path,
    batch_size: int = 32,
    num_workers: int = 2,
    per_class: int | None = None,
    split_manifest_path: Path = SPLIT_MANIFEST_PATH,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Validation logits, embeddings and labels for threshold selection (CP02)."""
    bindings = _bindings(runtime, split_manifest_path)
    rows, complete = _select(split_rows, "validation", per_class, bindings["model_run_kind"])
    logits, embeddings = compute_outputs(
        runtime, rows, inventory=inventory, color_root=color_root,
        batch_size=batch_size, num_workers=num_workers, log=log,
    )
    labels = np.asarray([row.class_id for row in rows], dtype=np.int64)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "kind": "neural_validation_outputs",
        **bindings,
        "split": "validation",
        "complete_validation_split": complete,
        "rows": len(rows),
        "score_type": runtime.score_type,
        "temperature": runtime.temperature,
        "npz_keys": ["logits", "embeddings", "labels"],
    }
    files = {
        VALIDATION_OUTPUTS_FILE: _npz(logits=logits, embeddings=embeddings, labels=labels),
        VALIDATION_CASES_FILE: _jsonl([case_record(row, inventory) for row in rows]),
    }
    return _write_bundle(output_dir, files, manifest, manifest_file=VALIDATION_MANIFEST_FILE)
