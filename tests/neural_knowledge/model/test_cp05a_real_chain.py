"""CP05A Phase 3: REAL component chain on synthetic fixtures (no mocks).

NeuralRuntime (random-init smoke artifact, clearly not a trained model)
-> CP01 train-only embedding export (real files)
-> CP02 CaseIndex.load / retrieve (real verification)
-> CP02 reason() with a policy bound to the loaded index identity
-> CP03 Grad-CAM explain() on the same runtime
-> corrupt-artifact and mismatched-hash fail-closed legs.

The FastAPI + React legs are covered by the service binding test
(tests/neural_knowledge/service/test_cp05a_binding.py) and the frontend
suite respectively. Nothing here is a qualified trained-model result.
"""

from __future__ import annotations

import io
import json
import shutil

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")

from src.neural_knowledge.knowledge.reasoning import reason
from src.neural_knowledge.knowledge.retrieval import (
    CaseIndex,
    CaseIndexError,
    RetrievedCases,
    parse_manifest,
)
from src.neural_knowledge.model.cases import export_case_index, export_validation_outputs
from src.neural_knowledge.model.data import rows_for_split
from src.neural_knowledge.model.runtime import NeuralRuntime
from src.neural_knowledge.xai.gradcam import explain

from scripts.neural_knowledge import select_policy as policy_script


def _quiet(_message: str) -> None:
    return None


def _exported_index(tmp_path, smoke_artifact, mini_dataset):
    runtime = NeuralRuntime.load(
        smoke_artifact, split_manifest_path=mini_dataset.split_manifest, allow_unqualified=True
    )
    target = tmp_path / "index"
    export_case_index(
        runtime,
        split_rows=mini_dataset.rows,
        inventory=mini_dataset.inventory,
        color_root=mini_dataset.color_root,
        output_dir=target,
        num_workers=0,
        split_manifest_path=mini_dataset.split_manifest,
        log=_quiet,
    )
    index = CaseIndex.load(target, runtime.model_sha256, mini_dataset.split_manifest)
    return runtime, target, index


def test_real_chain_runtime_to_index_to_reasoning_to_gradcam(tmp_path, smoke_artifact, mini_dataset):
    runtime, _target, index = _exported_index(tmp_path, smoke_artifact, mini_dataset)
    assert index.binding.model_sha256 == runtime.model_sha256
    assert len(index) == len(rows_for_split(mini_dataset.rows, "train"))

    validation_row = rows_for_split(mini_dataset.rows, "validation")[0]
    image = Image.open(mini_dataset.color_root / validation_row.relative_path).convert("RGB")
    prediction, embedding = runtime.predict(image)
    assert embedding.shape == (128,) and prediction["model_sha256"] == runtime.model_sha256

    policy = {
        "schema_version": "1.0",
        "status": "REVIEWED",
        "enabled": True,
        "review": {"reviewer": "CP05A synthetic chain test", "date": "2026-12-22"},
        "model_sha256": index.binding.model_sha256,
        "index_sha256": index.binding.index_sha256,
        "split_manifest_sha256": index.binding.split_manifest_sha256,
        "validation_evidence_sha256": "e" * 64,  # replaced with the real digest below (CP05B)
        "selection_split": "validation",
        "score_type": runtime.score_type,
        "k": 5,
        "min_agreement": 3,
        "min_score": 0.0,
        "min_similarity": 0.0,
    }
    report = {
        "schema_version": "1.0",
        "status": "CANDIDATE_SELECTED",
        "partition": "validation",
        "inputs": {
            "model_sha256": index.binding.model_sha256,
            "index_sha256": index.binding.index_sha256,
            "split_manifest_sha256": index.binding.split_manifest_sha256,
        },
        "score_type": runtime.score_type,
        "grid": {"k": 5},
        "criteria": {"min_accuracy": 0.8, "min_coverage": 0.5},
        "selected": {
            "min_agreement": 3,
            "min_score": 0.0,
            "min_similarity": 0.0,
            "accuracy_low95": 0.9,
            "coverage": 0.9,
        },
    }
    report_bytes = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf-8")
    import hashlib

    policy["validation_evidence_sha256"] = hashlib.sha256(report_bytes).hexdigest()
    retrieved = index.retrieve(embedding, k=policy["k"])
    assert isinstance(retrieved, RetrievedCases)
    outcome = reason(prediction, retrieved, policy=policy, validation_report=report_bytes)
    # A random-init model will almost surely be "uncertain"; what must hold is
    # that every identity gate passes on genuinely exported artifacts.
    assert outcome["decision"] in {"supported", "uncertain"}, outcome
    for gate in ("R1_PREDICTION_VALID", "R2_POLICY_REVIEWED", "R3_INDEX_VERIFIED", "R4_BINDINGS_MATCH", "R5_CLASS_KNOWN", "R6_CASES_VALID"):
        assert f"{gate}:pass" in outcome["applied_rules"], outcome["applied_rules"]

    cam = explain(runtime, image, prediction["class_id"])
    assert cam["status"] != "unavailable", cam
    assert cam["class_id"] == prediction["class_id"]
    overlay = cam["overlay_png"]
    assert isinstance(overlay, (bytes, bytearray)) and overlay[:8] == b"\x89PNG\r\n\x1a\n"
    with Image.open(io.BytesIO(bytes(overlay))) as opened:
        opened.verify()


def test_real_chain_corrupt_and_mismatched_index_fail_closed(tmp_path, smoke_artifact, mini_dataset):
    runtime, target, _index = _exported_index(tmp_path, smoke_artifact, mini_dataset)

    corrupt = tmp_path / "corrupt_index"
    shutil.copytree(target, corrupt)
    cases_path = corrupt / "cases.jsonl"
    cases_path.write_bytes(cases_path.read_bytes() + b" ")
    with pytest.raises(CaseIndexError):
        CaseIndex.load(corrupt, runtime.model_sha256, mini_dataset.split_manifest)

    with pytest.raises(CaseIndexError, match="model_sha256"):
        CaseIndex.load(target, "0" * 64, mini_dataset.split_manifest)


def test_real_validation_export_matches_cp02_manifest_and_labels(tmp_path, smoke_artifact, mini_dataset):
    runtime = NeuralRuntime.load(
        smoke_artifact, split_manifest_path=mini_dataset.split_manifest, allow_unqualified=True
    )
    target = tmp_path / "validation"
    export_validation_outputs(
        runtime,
        split_rows=mini_dataset.rows,
        inventory=mini_dataset.inventory,
        color_root=mini_dataset.color_root,
        output_dir=target,
        num_workers=0,
        split_manifest_path=mini_dataset.split_manifest,
        log=_quiet,
    )
    raw = (target / "validation_manifest.json").read_bytes()
    manifest = parse_manifest(raw, "validation_manifest.json", policy_script.VALIDATION_FIELDS)

    records = [json.loads(line) for line in (target / "validation_cases.jsonl").read_text().splitlines()]
    with np.load(target / "validation_outputs.npz", allow_pickle=False) as saved:
        assert set(saved.files) == {"logits", "embeddings", "labels"}
        assert saved["labels"].tolist() == [record["class_id"] for record in records]
        assert saved["logits"].shape == (len(records), 38)
    from src.neural_knowledge.knowledge.retrieval import sha256_hex

    assert manifest["validation_outputs_sha256"] == sha256_hex((target / "validation_outputs.npz").read_bytes())
    assert manifest["validation_cases_sha256"] == sha256_hex((target / "validation_cases.jsonl").read_bytes())
    assert manifest["score_type"] == runtime.score_type
