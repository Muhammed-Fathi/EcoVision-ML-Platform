"""CP05A conflict D regression + Phase-3 real-component chain (service level).

The runtime/explainer here are the labeled CP04 test doubles, but retrieval
and reasoning are the REAL CP01-written index loaded by CP02's CaseIndex and
the REAL CP02 ``reason`` gates, driven through the real FastAPI app. Before
the CP05A fix the service copied retrieved cases into a plain list, which
discarded ``RetrievedCases.binding``; CP02 gate R3 then failed every valid
request as "unavailable". The second test proves that sensitivity.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.config import REPO_ROOT
from src.neural_knowledge.knowledge.facts import load_facts
from src.neural_knowledge.knowledge.reasoning import reason
from src.neural_knowledge.knowledge.retrieval import CaseIndex, RetrievedCases
from src.neural_knowledge.model.cases import _write_bundle
from src.neural_knowledge.model.spec import (
    CASE_EMBEDDINGS_FILE,
    CASES_FILE,
    class_map_sha256 as cp01_class_map_sha256,
)
from tests.neural_knowledge.service.fakes import (
    CLASS_NAMES,
    FAKE_MODEL_SHA,
    CaseSet,
    image_bytes,
    make_components,
)

PREDICT = "/api/v1/neural-knowledge/predict"
INDEX_SHA = "cd" * 32
EVIDENCE_SHA = "f" * 64


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _real_index(tmp_path: Path, case_set: CaseSet) -> CaseIndex:
    """A CP02-verified index whose files were written by CP01's exporter."""
    rows = [json.loads(line) for line in case_set.cases_file.read_text(encoding="utf-8").splitlines() if line]
    split_path = tmp_path / "split_manifest.csv"
    buffer = io.StringIO()
    writer = csv.DictWriter(
        buffer, fieldnames=["relative_path", "class_name", "leaf_group", "split"], lineterminator="\n"
    )
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                "relative_path": row["relative_path"],
                "class_name": row["class_name"],
                "leaf_group": row["leaf_group"],
                "split": "train",
            }
        )
    # The canonical class map is derived from every split row, so the other
    # classes need (validation) rows even though only train rows are indexed.
    indexed = {row["class_name"] for row in rows}
    for class_name in CLASS_NAMES:
        if class_name not in indexed:
            writer.writerow(
                {
                    "relative_path": f"{class_name}/synthetic_validation.jpg",
                    "class_name": class_name,
                    "leaf_group": "synthetic-validation",
                    "split": "validation",
                }
            )
    split_path.write_bytes(buffer.getvalue().encode("utf-8"))

    embeddings = np.zeros((len(rows), 128), dtype=np.float32)
    for n in range(len(rows)):
        vector = np.zeros(128, dtype=np.float64)
        vector[0] = 1.0
        vector[1] = 0.01 * (n + 1)
        embeddings[n] = (vector / np.linalg.norm(vector)).astype(np.float32)
    emb_buffer = io.BytesIO()
    np.savez(emb_buffer, embeddings=embeddings)

    index_dir = tmp_path / "real_index"
    manifest = _write_bundle(
        index_dir,
        {
            CASE_EMBEDDINGS_FILE: emb_buffer.getvalue(),
            CASES_FILE: case_set.cases_file.read_bytes(),
        },
        {
            "schema_version": "1.0",
            "kind": "neural_case_index",
            "model_sha256": FAKE_MODEL_SHA,
            "split_manifest_sha256": _sha(split_path.read_bytes()),
            "class_map_sha256": cp01_class_map_sha256(CLASS_NAMES),
        },
    )
    assert manifest["case_embeddings_sha256"] == _sha(emb_buffer.getvalue())
    assert manifest["cases_sha256"] == _sha(case_set.cases_file.read_bytes())
    assert (index_dir / "case_index_manifest.json").exists()
    assert not (index_dir / "manifest.json").exists()
    return CaseIndex.load(index_dir, FAKE_MODEL_SHA, split_path)


def _reviewed_policy(index: CaseIndex) -> tuple[dict, bytes]:
    """Synthetic reviewed policy plus the report bytes its evidence hash binds (CP05B)."""
    policy = {
        "schema_version": "1.0",
        "status": "REVIEWED",
        "enabled": True,
        "review": {"reviewer": "CP05A synthetic test", "date": "2026-12-22"},
        "model_sha256": index.binding.model_sha256,
        "index_sha256": index.binding.index_sha256,
        "split_manifest_sha256": index.binding.split_manifest_sha256,
        "validation_evidence_sha256": EVIDENCE_SHA,  # replaced with the real digest below
        "selection_split": "validation",
        "score_type": "softmax_uncalibrated",
        "k": 3,
        "min_agreement": 2,
        "min_score": 0.0,
        "min_similarity": 0.5,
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
        "score_type": "softmax_uncalibrated",
        "grid": {"k": 3},
        "criteria": {"min_accuracy": 0.8, "min_coverage": 0.5},
        "selected": {
            "min_agreement": 2,
            "min_score": 0.0,
            "min_similarity": 0.5,
            "accuracy_low95": 0.9,
            "coverage": 0.9,
        },
    }
    report_bytes = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf-8")
    policy["validation_evidence_sha256"] = hashlib.sha256(report_bytes).hexdigest()
    return policy, report_bytes


def _components(tmp_path, case_set, *, plain_list: bool = False):
    index = _real_index(tmp_path, case_set)
    assessed_policy, report_bytes = _reviewed_policy(index)
    reason_fn = reason
    if plain_list:  # reproduce the pre-CP05A bug: binding discarded before reasoning
        def reason_fn(prediction, cases, *, policy, validation_report=None):  # noqa: F811
            return reason(prediction, list(cases), policy=policy, validation_report=validation_report)

    facts = load_facts(REPO_ROOT / "knowledge_base" / "plant_disease" / "facts.json", CLASS_NAMES)
    components = make_components(
        case_set,
        index=index,
        reason_fn=reason_fn,
        policy=assessed_policy,
        validation_report=report_bytes,
        facts=facts,
    )
    return components, index


def test_retrieved_binding_survives_service_into_real_reasoning(make_app, tmp_path, case_set):
    components, index = _components(tmp_path, case_set)
    assert isinstance(index.binding.index_sha256, str)

    response = TestClient(make_app(components)).post(
        PREDICT, files={"image": ("leaf.png", image_bytes((60, 140, 60)), "image/png")}
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["decision"] == "supported", body
    assert body["prediction"] is not None
    assert len(body["similar_cases"]) == 3
    assert {case["class_id"] for case in body["similar_cases"]} == {0}
    knowledge = body["knowledge"]
    assert knowledge is not None
    assert knowledge["sources"], "real facts must carry sources into the public response"
    assert all(s["url"].startswith("https://") for s in knowledge["sources"])


def test_plain_list_instead_of_retrieved_cases_fails_closed(make_app, tmp_path, case_set):
    # Sensitivity proof: with the binding stripped (the old CP04 behaviour),
    # the same real reasoning must refuse to support the prediction.
    components, _index = _components(tmp_path, case_set, plain_list=True)
    response = TestClient(make_app(components)).post(
        PREDICT, files={"image": ("leaf.png", image_bytes((60, 140, 60)), "image/png")}
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["decision"] == "unavailable"
    assert body["prediction"] is None
    assert body["similar_cases"] == []
    applied = body["reasoning"]["applied_rules"]
    assert "R3_INDEX_VERIFIED:fail" in applied, applied


def test_retrieved_cases_type_carried_by_real_retrieve(tmp_path, case_set):
    index = _real_index(tmp_path, case_set)
    probe = np.zeros(128, dtype=np.float32)
    probe[0] = 1.0
    retrieved = index.retrieve(probe, k=3)
    assert isinstance(retrieved, RetrievedCases)
    assert retrieved.binding is index.binding
