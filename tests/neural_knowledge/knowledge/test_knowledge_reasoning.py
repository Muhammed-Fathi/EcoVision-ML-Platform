"""reason(): rule outcomes, fail-closed behavior and what the reasons may reveal (synthetic)."""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import re
from fractions import Fraction

import numpy as np
import pytest

from src.neural_knowledge.knowledge.reasoning import RULES
from src.neural_knowledge.knowledge.reasoning import reason as _real_reason
from src.neural_knowledge.knowledge.retrieval import IndexBinding, RetrievedCases

GATES = list(RULES)[:6]
EVIDENCE_RULES = list(RULES)[6:]
TRUE_CLASS, OTHER_CLASS = 30, 21  # tomato and potato late blight

# CP05B: a reviewed policy now requires the exact validation-report bytes
# behind its evidence hash. The ``evidence_report`` fixture registers the
# synthetic report bytes that ``policy`` is bound to, and this wrapper —
# used by every test below — supplies them to the real ``reason`` unless a
# test passes its own. Tamper-specific tests live in
# test_cp05b_policy_evidence.py and call the real function directly.
_REPORT_HOLDER: dict[str, bytes] = {}


def reason(prediction, cases, *, policy, validation_report=None):
    if validation_report is None:
        validation_report = _REPORT_HOLDER.get("bytes")
    return _real_reason(prediction, cases, policy=policy, validation_report=validation_report)


@pytest.fixture
def evidence_report(index):
    """SYNTHETIC validation report matching the policy fixture's thresholds."""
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
        "criteria": {"min_accuracy": 0.8, "min_coverage": 0.5},
        "selected": {
            "min_agreement": 4,
            "min_score": 0.8,
            "min_similarity": 0.9,
            "accuracy_low95": 0.9,
            "coverage": 0.9,
        },
    }
    data = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode("utf-8")
    _REPORT_HOLDER["bytes"] = data
    return data


@pytest.fixture
def policy(index, evidence_report):
    """SYNTHETIC reviewed policy. The thresholds are arbitrary and were not selected on data."""
    return {
        "schema_version": "1.0",
        "status": "REVIEWED",
        "enabled": True,
        "review": {"reviewer": "SYNTHETIC reviewer", "date": "2026-01-01"},
        "model_sha256": index.binding.model_sha256,
        "index_sha256": index.binding.index_sha256,
        "split_manifest_sha256": index.binding.split_manifest_sha256,
        "validation_evidence_sha256": hashlib.sha256(evidence_report).hexdigest(),
        "selection_split": "validation",
        "score_type": "softmax_uncalibrated",
        "k": 5,
        "min_agreement": 4,
        "min_score": 0.8,
        "min_similarity": 0.9,
    }


@pytest.fixture
def predict(synthetic):
    def build(true_id=TRUE_CLASS, /, **changes):
        return {
            "class_id": true_id,
            "class_name": synthetic.class_names[true_id],
            "score": 0.97,
            "score_type": "softmax_uncalibrated",
            "model_sha256": synthetic.model_sha256,
            **changes,
        }

    return build


@pytest.fixture
def make_cases(index, synthetic):
    """Hand-made cases that carry the real binding of the synthetic index."""

    def build(class_ids, similarities=None, binding=None):
        similarities = similarities or [0.99 - number / 100 for number in range(len(class_ids))]
        return RetrievedCases(
            [
                {
                    "case_id": f"{number:064x}",
                    "class_id": class_id,
                    "class_name": synthetic.class_names[class_id],
                    "cosine_similarity": similarity,
                }
                for number, (class_id, similarity) in enumerate(zip(class_ids, similarities))
            ],
            binding or index.binding,
        )

    return build


def failed(result):
    return [rule.split(":")[0] for rule in result["applied_rules"] if rule.endswith(":fail")]


def assert_unavailable(result, rule):
    assert result["decision"] == "unavailable"
    assert failed(result) == [rule]
    assert result["applied_rules"][-1] == f"{rule}:fail"  # nothing runs after a failed gate
    assert len(result["reasons"]) == 1


# --- supported --------------------------------------------------------------------------------


def test_supported_when_every_rule_passes(index, policy, predict, synthetic):
    cases = index.retrieve(synthetic.class_vector(TRUE_CLASS, seed=500), policy["k"])
    result = reason(predict(), cases, policy=policy)
    assert result == {
        "decision": "supported",
        "reasons": result["reasons"],
        "applied_rules": [f"{rule}:pass" for rule in RULES],
    }
    assert len(result["reasons"]) == len(EVIDENCE_RULES)
    assert "0.9700 (uncalibrated softmax) meets the minimum of 0.8" in result["reasons"][1]
    assert "5 of the 5 nearest" in result["reasons"][2]


def test_values_exactly_at_the_minimum_pass(make_cases, policy, predict):
    cases = make_cases([TRUE_CLASS] * 4 + [OTHER_CLASS], [0.9, 0.9, 0.9, 0.9, 0.5])
    assert reason(predict(score=0.8), cases, policy=policy)["decision"] == "supported"


def test_only_the_k_validated_neighbors_count(make_cases, policy, predict):
    cases = make_cases([OTHER_CLASS] * 5 + [TRUE_CLASS] * 20)
    assert reason(predict(), cases, policy=policy)["decision"] == "uncertain"


# --- uncertain --------------------------------------------------------------------------------


def test_disagreement_is_uncertain_however_confident_the_classifier_is(
    index, policy, predict, synthetic
):
    cases = index.retrieve(synthetic.class_vector(OTHER_CLASS, seed=500), policy["k"])
    result = reason(predict(TRUE_CLASS, score=1.0), cases, policy=policy)
    assert result["decision"] == "uncertain"
    assert failed(result) == ["R9_AGREEMENT", "R10_SIMILARITY"]
    assert "None of the nearest training cases" in result["reasons"][-1]


@pytest.mark.parametrize(
    ("agreeing", "decision"),
    [(5, "supported"), (4, "supported"), (3, "uncertain"), (0, "uncertain")],
)
def test_agreement_is_counted_in_leaf_groups(make_cases, policy, predict, agreeing, decision):
    cases = make_cases([TRUE_CLASS] * agreeing + [OTHER_CLASS] * (5 - agreeing))
    assert reason(predict(), cases, policy=policy)["decision"] == decision


def test_low_score_is_uncertain(make_cases, policy, predict):
    result = reason(predict(score=0.7999), make_cases([TRUE_CLASS] * 5), policy=policy)
    assert (result["decision"], failed(result)) == ("uncertain", ["R8_SCORE"])
    assert result["reasons"] == [
        "Classifier score 0.7999 (uncalibrated softmax) is below the minimum of 0.8."
    ]


def test_similarity_must_come_from_a_case_that_agrees(make_cases, policy, predict):
    # The nearest case is very similar but of another class, so it is no support.
    cases = make_cases([OTHER_CLASS] + [TRUE_CLASS] * 4, [0.99, 0.6, 0.5, 0.4, 0.3])
    result = reason(predict(), cases, policy=policy)
    assert (result["decision"], failed(result)) == ("uncertain", ["R10_SIMILARITY"])


@pytest.mark.parametrize("found", [0, 4])
def test_too_few_leaf_groups_is_uncertain(make_cases, policy, predict, found):
    result = reason(predict(), make_cases([TRUE_CLASS] * found), policy=policy)
    assert result["decision"] == "uncertain"
    assert "R7_ENOUGH_GROUPS" in failed(result)


def test_every_failed_evidence_rule_is_reported(make_cases, policy, predict):
    result = reason(predict(score=0.1), make_cases([OTHER_CLASS] * 2), policy=policy)
    assert failed(result) == EVIDENCE_RULES
    assert len(result["reasons"]) == len(EVIDENCE_RULES)


# --- unavailable: prediction and class --------------------------------------------------------


@pytest.mark.parametrize(
    "changes",
    [
        {"class_id": 38, "class_name": "Unknown"},
        {"class_id": -1},
        {"class_name": "Tomato___Unknown_blight"},
        {"class_id": 0},  # a real ID and a real name that do not belong together
    ],
    ids=["unknown ID", "negative ID", "unknown name", "mismatched pair"],
)
def test_unknown_class_is_unavailable(make_cases, policy, predict, changes):
    result = reason(predict(**changes), make_cases([TRUE_CLASS] * 5), policy=policy)
    assert_unavailable(result, "R5_CLASS_KNOWN")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("class_id", True),
        ("class_id", "30"),
        ("class_name", None),
        ("score", float("nan")),
        ("score", 1.01),
        ("score", True),
        ("score", "0.9"),
        ("score_type", "probability"),
        ("score_type", []),
        ("model_sha256", "short"),
    ],
)
def test_malformed_prediction_is_unavailable(make_cases, policy, predict, field, value):
    result = reason(predict(**{field: value}), make_cases([TRUE_CLASS] * 5), policy=policy)
    assert_unavailable(result, "R1_PREDICTION_VALID")
    assert field in result["reasons"][0]


@pytest.mark.parametrize("prediction", [None, [], "text", {}])
def test_absent_prediction_is_unavailable(make_cases, policy, prediction):
    result = reason(prediction, make_cases([TRUE_CLASS] * 5), policy=policy)
    assert_unavailable(result, "R1_PREDICTION_VALID")


# --- unavailable: policy ----------------------------------------------------------------------


def test_missing_policy_is_unavailable(make_cases, predict):
    result = reason(predict(score=1.0), make_cases([TRUE_CLASS] * 5), policy=None)
    assert_unavailable(result, "R2_POLICY_REVIEWED")


@pytest.mark.parametrize(
    "changes",
    [
        {"status": "CANDIDATE_PENDING_CENTRAL_REVIEW"},
        {"enabled": False},
        {"enabled": 1},
        {"review": None},
        {"review": {"reviewer": " ", "date": "2026-01-01"}},
        {"review": {"reviewer": "SYNTHETIC reviewer"}},
        {"schema_version": "2.0"},
        {"model_sha256": ""},
        {"index_sha256": None},
        {"split_manifest_sha256": "x"},
        {"validation_evidence_sha256": None},
        {"selection_split": "test"},
        {"score_type": None},
        {"k": 0},
        {"k": 5.0},
        {"min_agreement": 6},
        {"min_agreement": 2},  # two of five is not a majority
        {"min_agreement": None},
        {"min_score": float("nan")},
        {"min_score": 1.5},
        {"min_score": True},
        {"min_similarity": -0.1},
        {"min_similarity": "0.9"},
    ],
    ids=str,
)
def test_unreviewed_or_invalid_policy_is_unavailable(make_cases, policy, predict, changes):
    result = reason(predict(), make_cases([TRUE_CLASS] * 5), policy={**policy, **changes})
    assert_unavailable(result, "R2_POLICY_REVIEWED")


def test_no_policy_field_may_be_left_out(make_cases, policy, predict):
    for field in policy:
        partial = {key: value for key, value in policy.items() if key != field}
        result = reason(predict(), make_cases([TRUE_CLASS] * 5), policy=partial)
        assert_unavailable(result, "R2_POLICY_REVIEWED")


@pytest.mark.parametrize("policy", [[], "text", 0], ids=repr)
def test_policy_of_the_wrong_type_is_unavailable(make_cases, predict, policy):
    result = reason(predict(), make_cases([TRUE_CLASS] * 5), policy=policy)
    assert_unavailable(result, "R2_POLICY_REVIEWED")


@pytest.mark.parametrize(
    ("changes", "named"),
    [
        ({"model_sha256": "b" * 64}, "checkpoint"),
        ({"index_sha256": "b" * 64}, "case index"),
        ({"split_manifest_sha256": "b" * 64}, "data split"),
        ({"score_type": "temperature_scaled_softmax"}, "score type"),
    ],
)
def test_policy_for_something_else_is_unavailable(make_cases, policy, predict, changes, named):
    # CP05B: bindings are verified against the validation report at R2, before
    # the R4 comparison with prediction/index, so a policy re-pointed at other
    # artifacts fails as unverified evidence rather than as a binding mismatch.
    result = reason(predict(), make_cases([TRUE_CLASS] * 5), policy={**policy, **changes})
    assert_unavailable(result, "R2_POLICY_REVIEWED")


def test_prediction_from_another_checkpoint_is_unavailable(make_cases, policy, predict):
    result = reason(predict(model_sha256="b" * 64), make_cases([TRUE_CLASS] * 5), policy=policy)
    assert_unavailable(result, "R4_BINDINGS_MATCH")


def test_index_of_another_checkpoint_is_unavailable(make_cases, index, policy, predict):
    other = IndexBinding(
        index_sha256=index.binding.index_sha256,
        model_sha256="b" * 64,
        split_manifest_sha256=index.binding.split_manifest_sha256,
        class_names=index.binding.class_names,
    )
    result = reason(predict(), make_cases([TRUE_CLASS] * 5, binding=other), policy=policy)
    assert_unavailable(result, "R4_BINDINGS_MATCH")


def test_rebuilt_index_needs_a_new_policy(export, policy, predict, synthetic):
    export.embeddings[0] = synthetic.class_vector(0, seed=9)
    export.write()
    cases = export.load().retrieve(synthetic.class_vector(TRUE_CLASS, seed=500))
    assert_unavailable(reason(predict(), cases, policy=policy), "R4_BINDINGS_MATCH")


# --- unavailable: cases -----------------------------------------------------------------------


@pytest.mark.parametrize(
    "alter",
    [
        lambda cases: [dict(case) for case in cases],
        lambda cases: cases[:5],
        lambda cases: [case for case in cases if case["class_id"] == TRUE_CLASS],
        lambda cases: [],
        lambda cases: None,
    ],
    ids=["plain copy", "slice", "filtered by class", "empty list", "none"],
)
def test_cases_that_bypass_the_verified_index_are_unavailable(make_cases, policy, predict, alter):
    result = reason(predict(), alter(make_cases([TRUE_CLASS] * 5)), policy=policy)
    assert_unavailable(result, "R3_INDEX_VERIFIED")


def _drop_field(cases):
    del cases[0]["case_id"]


@pytest.mark.parametrize(
    "damage",
    [
        _drop_field,
        lambda cases: cases[0].update(leaf_group="extra"),
        lambda cases: cases[0].update(case_id="short"),
        lambda cases: cases[0].update(class_id=38),
        lambda cases: cases[0].update(class_name="Unknown"),
        lambda cases: cases[0].update(cosine_similarity=float("nan")),
        lambda cases: cases[0].update(cosine_similarity=1.5),
        lambda cases: cases.append(None),
        lambda cases: cases.append(cases[-1]),
        lambda cases: cases.reverse(),
    ],
    ids=[
        "missing field",
        "extra field",
        "bad ID",
        "unknown class",
        "wrong name",
        "nan",
        "above one",
        "not a record",
        "repeated",
        "out of order",
    ],
)
def test_damaged_cases_are_unavailable(make_cases, policy, predict, damage):
    cases = make_cases([TRUE_CLASS] * 5)
    damage(cases)
    assert_unavailable(reason(predict(), cases, policy=policy), "R6_CASES_VALID")


# --- unavailable: anything of a strange type ----------------------------------------------------


@pytest.mark.parametrize(
    "value",
    [
        *(None, -1, 2.5, "x", b"x", [], {}, set(), object()),
        *(np.array([]), np.array([1, 2]), np.array(["a", "b"])),
    ],
    ids=lambda value: type(value).__name__,
)
def test_strange_values_never_raise_and_are_never_accepted(make_cases, policy, predict, value):
    """Each field in turn. An empty array matters most: ``array([]) != "REVIEWED"`` is falsy."""
    good = make_cases([TRUE_CLASS] * 5)
    results = [
        reason(value, good, policy=policy),
        reason(predict(), value, policy=policy),
        reason(predict(), good, policy=value),
        reason(predict(), RetrievedCases(good, value), policy=policy),
        *(reason(predict(**{field: value}), good, policy=policy) for field in predict()),
        *(reason(predict(), good, policy={**policy, field: value}) for field in policy),
    ]
    for field in good[0]:
        cases = make_cases([TRUE_CLASS] * 5)
        cases[0][field] = value
        results.append(reason(predict(), cases, policy=policy))
    assert {result["decision"] for result in results} == {"unavailable"}


def test_a_check_that_breaks_counts_as_failed(make_cases, policy, predict):
    cases = make_cases([TRUE_CLASS] * 5)
    del cases.binding
    assert_unavailable(reason(predict(), cases, policy=policy), "R3_INDEX_VERIFIED")


# --- output rules -----------------------------------------------------------------------------


def test_reasons_never_reveal_the_class_or_a_case(make_cases, policy, predict, synthetic):
    """The contract hides the class when abstaining, so no reason may name or number it."""
    words = {
        word.lower()
        for name in synthetic.class_names
        for word in re.findall(r"[A-Za-z]{3,}", name)
    } - {"including", "spot", "leaf"}  # "leaf" is in "leaf groups"; the others are generic
    for class_id, other_id in itertools.product(range(38), (OTHER_CLASS, 5)):
        for cases, change in (
            ([class_id] * 5, {}),
            ([class_id] * 5, {"score": 0.1}),
            ([other_id] * 5, {}),
            ([class_id] * 5, {"class_name": "Unknown"}),
            ([class_id] * 5, {"model_sha256": "b" * 64}),
        ):
            result = reason(predict(class_id, **change), make_cases(cases), policy=policy)
            text = " ".join(result["reasons"] + result["applied_rules"])
            assert not words & set(re.findall(r"[a-z]{3,}", text.lower()))
            assert not re.search(r"[0-9a-f]{16}", text)


def test_output_shape_is_exact_and_rule_ids_are_catalogued(make_cases, policy, predict):
    for active, score in itertools.product((policy, None), (0.97, 0.1, float("nan"))):
        result = reason(predict(score=score), make_cases([TRUE_CLASS] * 5), policy=active)
        assert list(result) == ["decision", "reasons", "applied_rules"]
        assert result["decision"] in ("supported", "uncertain", "unavailable")
        assert result["reasons"] and all(type(text) is str for text in result["reasons"])
        assert {rule.rsplit(":", 1)[0] for rule in result["applied_rules"]} <= set(RULES)


def test_inputs_are_left_unchanged(make_cases, policy, predict):
    prediction, cases = predict(), make_cases([TRUE_CLASS] * 5)
    before = copy.deepcopy((prediction, list(cases), policy))
    reason(prediction, cases, policy=policy)
    assert (prediction, list(cases), policy) == before


def test_other_number_types_are_accepted(make_cases, policy, predict):
    prediction = predict(class_id=np.int64(TRUE_CLASS), score=np.float32(0.97))
    policy = {**policy, "min_score": Fraction(4, 5), "min_similarity": Fraction(9, 10)}
    cases = make_cases([TRUE_CLASS] * 5, [Fraction(19, 20)] * 5)
    result = reason(prediction, cases, policy=policy)
    assert result["decision"] == "supported"
