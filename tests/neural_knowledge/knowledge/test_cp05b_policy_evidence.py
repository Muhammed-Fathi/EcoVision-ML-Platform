"""CP05B Part A: reviewed policies need verifiable validation evidence.

A REVIEWED string plus a syntactically valid hash must not authorize changed
thresholds, mismatched artifacts or missing evidence. These tests call the
real ``reason``/``verify_validation_evidence`` directly (no test wrapper).
"""

from __future__ import annotations

import copy
import hashlib
import json

import numpy as np
import pytest

from scripts.neural_knowledge import select_policy as script
from src.neural_knowledge.knowledge.reasoning import reason, verify_validation_evidence
from src.neural_knowledge.knowledge.retrieval import RetrievedCases

TRUE_CLASS = 30


def _report_bytes(index, **deep_changes) -> tuple[dict, bytes]:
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
        "grid": {"k": 5},
        "criteria": {"min_accuracy": 0.9, "min_coverage": 0.5},
        "selected": {
            "min_agreement": 4,
            "min_score": 0.8,
            "min_similarity": 0.9,
            "accuracy_low95": 0.95,
            "coverage": 0.8,
        },
    }
    for path, value in deep_changes.items():
        target = report
        keys = path.split(".")
        for key in keys[:-1]:
            target = target[key]
        target[keys[-1]] = value
    return report, (json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf-8")


@pytest.fixture
def evidence(index):
    report, report_bytes = _report_bytes(index)
    policy = {
        "schema_version": "1.0",
        "status": "REVIEWED",
        "enabled": True,
        "review": {"reviewer": "CP05B synthetic test", "date": "2026-12-22"},
        "model_sha256": index.binding.model_sha256,
        "index_sha256": index.binding.index_sha256,
        "split_manifest_sha256": index.binding.split_manifest_sha256,
        "validation_evidence_sha256": hashlib.sha256(report_bytes).hexdigest(),
        "selection_split": "validation",
        "score_type": "softmax_uncalibrated",
        "k": 5,
        "min_agreement": 4,
        "min_score": 0.8,
        "min_similarity": 0.9,
    }
    return policy, report, report_bytes


@pytest.fixture
def decide(index, synthetic):
    def build(policy, report_bytes, **prediction_changes):
        prediction = {
            "class_id": TRUE_CLASS,
            "class_name": synthetic.class_names[TRUE_CLASS],
            "score": 0.97,
            "score_type": "softmax_uncalibrated",
            "model_sha256": synthetic.model_sha256,
            **prediction_changes,
        }
        cases = RetrievedCases(
            [
                {
                    "case_id": f"{number:064x}",
                    "class_id": TRUE_CLASS,
                    "class_name": synthetic.class_names[TRUE_CLASS],
                    "cosine_similarity": 0.99 - number / 100,
                }
                for number in range(5)
            ],
            index.binding,
        )
        return reason(prediction, cases, policy=policy, validation_report=report_bytes)

    return build


def _assert_r2(decide, policy, report_bytes):
    result = decide(policy, report_bytes)
    assert result["decision"] == "unavailable", result
    assert result["applied_rules"][-1] == "R2_POLICY_REVIEWED:fail", result["applied_rules"]


def test_valid_evidence_authorizes(evidence, decide):
    policy, _report, report_bytes = evidence
    assert decide(policy, report_bytes)["decision"] == "supported"
    assert verify_validation_evidence(policy, report_bytes) is None


@pytest.mark.parametrize("report_bytes", [None, b"", {}, 42], ids=["missing", "empty", "mapping", "int"])
def test_missing_or_unusable_evidence_never_authorizes(evidence, decide, report_bytes):
    policy, _report, _bytes = evidence
    _assert_r2(decide, policy, report_bytes)


def test_changed_report_content_breaks_the_hash(evidence, decide):
    policy, _report, report_bytes = evidence
    tampered = report_bytes.replace(b"0.95", b"0.96", 1)
    assert tampered != report_bytes
    _assert_r2(decide, policy, tampered)


@pytest.mark.parametrize(
    "changes",
    [
        {"min_score": 0.7},
        {"min_similarity": 0.95},
        {"min_agreement": 3},
        {"k": 6},
    ],
    ids=str,
)
def test_changed_thresholds_do_not_match_the_report(evidence, decide, changes):
    policy, _report, report_bytes = evidence
    _assert_r2(decide, {**policy, **changes}, report_bytes)


@pytest.mark.parametrize(
    "changes",
    [
        {"model_sha256": "b" * 64},
        {"index_sha256": "b" * 64},
        {"split_manifest_sha256": "b" * 64},
        {"score_type": "temperature_scaled_softmax"},
    ],
    ids=str,
)
def test_policy_bound_to_other_artifacts_is_rejected(evidence, decide, changes):
    policy, _report, report_bytes = evidence
    _assert_r2(decide, {**policy, **changes}, report_bytes)


def test_rehashed_report_for_other_artifacts_is_still_rejected(evidence, decide, index):
    # Attacker recomputes a self-consistent evidence hash for a report that was
    # produced for different artifacts: bindings in the report must match.
    policy, _report, _bytes = evidence
    _other_report, other_bytes = _report_bytes(index, **{"inputs.model_sha256": "b" * 64})
    forged = {**policy, "validation_evidence_sha256": hashlib.sha256(other_bytes).hexdigest()}
    _assert_r2(decide, forged, other_bytes)


def test_rehashed_report_with_other_thresholds_is_still_rejected(evidence, decide, index):
    policy, _report, _bytes = evidence
    _other_report, other_bytes = _report_bytes(index, **{"selected.min_score": 0.7})
    forged = {**policy, "validation_evidence_sha256": hashlib.sha256(other_bytes).hexdigest()}
    _assert_r2(decide, forged, other_bytes)


def test_report_that_missed_its_targets_does_not_authorize(evidence, decide, index):
    policy, _report, _bytes = evidence
    _weak_report, weak_bytes = _report_bytes(index, **{"selected.accuracy_low95": 0.5})
    forged = {**policy, "validation_evidence_sha256": hashlib.sha256(weak_bytes).hexdigest()}
    _assert_r2(decide, forged, weak_bytes)


def test_candidate_status_is_not_authorized_by_evidence(evidence, decide):
    policy, _report, report_bytes = evidence
    candidate = {**policy, "status": "CANDIDATE_PENDING_CENTRAL_REVIEW", "enabled": False, "review": None}
    _assert_r2(decide, candidate, report_bytes)


def test_no_feasible_policy_report_does_not_authorize(evidence, decide, index):
    policy, _report, _bytes = evidence
    report = copy.deepcopy(_report)
    report["status"] = "NO_FEASIBLE_POLICY"
    report["selected"] = None
    data = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf-8")
    forged = {**policy, "validation_evidence_sha256": hashlib.sha256(data).hexdigest()}
    _assert_r2(decide, forged, data)


# --- A6: group-aware uncertainty -------------------------------------------


def test_cluster_robust_interval_accounts_for_correlated_photos():
    # 10 leaf groups x 10 photos; 5 groups always right, 5 always wrong.
    groups = np.repeat(np.arange(10), 10)
    correct = np.repeat([True] * 5 + [False] * 5, 10)
    chosen = np.ones(100, dtype=bool)
    summary = script.summarize(chosen, correct, groups)
    assert summary["accuracy"] == 0.5
    assert summary["uncertainty_method"] == "cluster_robust_logit_wald"
    assert 0 < summary["accuracy_low95"] < 0.5 < summary["accuracy_high95"] < 1
    # Counting photos as independent would claim a much tighter lower bound.
    naive_low, _naive_high = script.wilson_interval(0.5, 100)
    assert summary["accuracy_low95"] < naive_low
    # The screening bound at the group count is still reported transparently.
    assert summary["accuracy_screening_low95"] == script.wilson_interval(0.5, 10)[0]


def test_boundary_accuracy_uses_named_screening_fallback():
    chosen = np.ones(100, dtype=bool)
    correct = np.ones(100, dtype=bool)
    summary = script.summarize(chosen, correct, np.arange(100) // 10)
    assert summary["uncertainty_method"] == "wilson_screening_at_group_count"
    assert summary["accuracy_low95"] == script.wilson_interval(1.0, 10)[0]
    assert summary["accuracy_screening_low95"] == summary["accuracy_low95"]
