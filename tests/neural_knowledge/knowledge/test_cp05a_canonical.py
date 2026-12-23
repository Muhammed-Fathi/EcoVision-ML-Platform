"""CP05A conflicts A/B/C: one canonical v1.0 export format (CP01 writer -> CP02 reader).

Fixtures ``export``/``synthetic``/``index`` come from this directory's
conftest (synthetic data only; never trained-model evidence).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.neural_knowledge import select_policy as script
from src.neural_knowledge.knowledge.retrieval import (
    CaseIndex,
    CaseIndexError,
    RetrievedCases,
    class_map_sha256,
    parse_arrays,
    parse_manifest,
    sha256_hex,
)
from src.neural_knowledge.model.cases import (
    VALIDATION_MANIFEST_FILE,
    _write_bundle,
)
from src.neural_knowledge.model.spec import (
    CASE_EMBEDDINGS_FILE,
    CASES_FILE,
    class_map_sha256 as cp01_class_map_sha256,
)


# --- A: case index manifest -------------------------------------------------


def test_cp01_bundle_loads_in_cp02_case_index(export, synthetic, tmp_path):
    source = export.directory
    files = {
        CASE_EMBEDDINGS_FILE: (source / CASE_EMBEDDINGS_FILE).read_bytes(),
        CASES_FILE: (source / CASES_FILE).read_bytes(),
    }
    manifest = _write_bundle(
        tmp_path / "cp01_index",
        files,
        {
            "schema_version": "1.0",
            "kind": "neural_case_index",
            "model_sha256": synthetic.model_sha256,
            "split_manifest_sha256": synthetic.sha256(export.split_path.read_bytes()),
            "class_map_sha256": cp01_class_map_sha256(synthetic.class_names),
        },
    )
    directory = tmp_path / "cp01_index"
    assert (directory / "case_index_manifest.json").exists()
    assert not (directory / "manifest.json").exists()
    # Canonical top-level hashes agree with CP02's hex helper and nested table.
    assert manifest["case_embeddings_sha256"] == sha256_hex(files[CASE_EMBEDDINGS_FILE])
    assert manifest["cases_sha256"] == sha256_hex(files[CASES_FILE])
    assert manifest["files"][CASES_FILE]["sha256"] == manifest["cases_sha256"]

    index = CaseIndex.load(directory, synthetic.model_sha256, export.split_path)
    retrieved = index.retrieve(synthetic.class_vector(0, seed=7), 3)
    assert isinstance(retrieved, RetrievedCases)
    assert retrieved.binding.model_sha256 == synthetic.model_sha256
    assert retrieved.binding.class_names == tuple(synthetic.class_names)


def test_class_map_hash_agrees_between_workstreams(synthetic):
    assert cp01_class_map_sha256(synthetic.class_names) == class_map_sha256(synthetic.class_names)


# --- B: validation manifest ---------------------------------------------------


def test_cp01_validation_bundle_carries_canonical_fields(tmp_path):
    files = {
        "validation_outputs.npz": b"synthetic outputs",
        "validation_cases.jsonl": b"synthetic cases\n",
    }
    manifest = _write_bundle(
        tmp_path / "validation",
        files,
        {
            "schema_version": "1.0",
            "kind": "neural_validation_outputs",
            "model_sha256": "a" * 64,
            "split_manifest_sha256": "b" * 64,
            "class_map_sha256": "c" * 64,
            "score_type": "temperature_scaled_softmax",
            "temperature": 2.5,
        },
        manifest_file=VALIDATION_MANIFEST_FILE,
    )
    directory = tmp_path / "validation"
    assert (directory / VALIDATION_MANIFEST_FILE).exists()
    assert not (directory / "case_index_manifest.json").exists()
    assert not (directory / "manifest.json").exists()
    raw = (directory / VALIDATION_MANIFEST_FILE).read_bytes()
    parsed = parse_manifest(raw, VALIDATION_MANIFEST_FILE, script.VALIDATION_FIELDS)
    assert parsed["validation_outputs_sha256"] == sha256_hex(files["validation_outputs.npz"])
    assert parsed["validation_cases_sha256"] == sha256_hex(files["validation_cases.jsonl"])
    assert manifest["score_type"] == "temperature_scaled_softmax" and manifest["temperature"] == 2.5


# --- C: labels array ----------------------------------------------------------


def _npz_bytes(**arrays) -> bytes:
    import io

    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    return buffer.getvalue()


def test_parse_arrays_stays_strict_without_integer_columns():
    labels = np.asarray([0, 1, 2], dtype=np.int64)
    data = _npz_bytes(embeddings=np.zeros((3, 128), dtype=np.float32), labels=labels)
    with pytest.raises(CaseIndexError, match="exactly"):
        parse_arrays(data, "x.npz", {"embeddings": 128}, 3)
    parsed = parse_arrays(data, "x.npz", {"embeddings": 128}, 3, integer_columns={"labels": 38})
    assert parsed["labels"].tolist() == [0, 1, 2]
    bad_range = _npz_bytes(
        embeddings=np.zeros((3, 128), dtype=np.float32),
        labels=np.asarray([0, 1, 99], dtype=np.int64),
    )
    with pytest.raises(CaseIndexError, match="out-of-range"):
        parse_arrays(bad_range, "x.npz", {"embeddings": 128}, 3, integer_columns={"labels": 38})


class _ValidationExport:
    """Validation dir in canonical CP05A format, optionally with wrong labels."""

    def __init__(self, export, synthetic, directory: Path):
        self.export, self.synthetic = export, synthetic
        self.directory = directory / "validation"
        self.directory.mkdir()
        self.output = directory / "output"
        self.checkpoint = directory / "best_model.pt"
        self.checkpoint.write_bytes(b"SYNTHETIC checkpoint")
        self.rows = [row for row in export.other_rows if row["split"] == "validation"]
        self.embeddings = synthetic.vectors_for(self.rows, seed=10_000)
        self.logits = np.zeros((len(self.rows), 38), dtype=np.float32)
        self.logits[range(len(self.rows)), [row["class_id"] for row in self.rows]] = 9.0
        self.dataset_manifest = directory / "manifest.json"
        inventory = [
            [row["relative_path"], 1, row["image_sha256"]]
            for row in export.rows + export.other_rows
        ]
        self.dataset_manifest.write_text(json.dumps({"inventory": {"rows": inventory}}))

    def write(self, *, labels: np.ndarray | None = None) -> None:
        if labels is None:
            labels = np.asarray([row["class_id"] for row in self.rows], dtype=np.int64)
        outputs = self.synthetic.to_npz(
            embeddings=self.embeddings, logits=self.logits, labels=labels
        )
        rows = self.synthetic.to_jsonl(self.rows)
        (self.directory / "validation_outputs.npz").write_bytes(outputs)
        (self.directory / "validation_cases.jsonl").write_bytes(rows)
        manifest = {
            "schema_version": "1.0",
            "model_sha256": self.synthetic.model_sha256,
            "split_manifest_sha256": self.synthetic.sha256(self.export.split_path.read_bytes()),
            "class_map_sha256": class_map_sha256(self.synthetic.class_names),
            "validation_outputs_sha256": self.synthetic.sha256(outputs),
            "validation_cases_sha256": self.synthetic.sha256(rows),
            "score_type": "softmax_uncalibrated",
            "temperature": 1.0,
        }
        (self.directory / VALIDATION_MANIFEST_FILE).write_text(json.dumps(manifest))

    def run(self) -> int:
        return script.main(
            [
                f"--checkpoint={self.checkpoint}",
                f"--index-dir={self.export.directory}",
                f"--validation-dir={self.directory}",
                f"--output-dir={self.output}",
                f"--split-manifest={self.export.split_path}",
                f"--dataset-manifest={self.dataset_manifest}",
                "--min-accuracy=0.8",
                "--min-coverage=0.5",
            ]
        )


@pytest.fixture
def canonical_validation(export, synthetic, tmp_path):
    builder = _ValidationExport(export, synthetic, tmp_path)
    builder.write()
    return builder


def test_validation_labels_matching_rows_are_accepted(canonical_validation):
    assert canonical_validation.run() == 0
    assert (canonical_validation.output / "policy_candidate.json").exists()


def test_validation_labels_disagreeing_with_rows_are_rejected(canonical_validation, capsys):
    wrong = np.asarray(
        [row["class_id"] for row in canonical_validation.rows], dtype=np.int64
    )
    wrong[0] = (wrong[0] + 1) % 38
    canonical_validation.write(labels=wrong)
    assert canonical_validation.run() == 2
    assert "labels do not match" in capsys.readouterr().err
    assert not canonical_validation.output.exists()
