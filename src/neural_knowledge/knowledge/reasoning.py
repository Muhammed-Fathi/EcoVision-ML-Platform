"""Transparent decision rules over classifier, retrieval and policy evidence.

Implements ``reason`` from the "Knowledge B" part of docs/A6_NEURAL_KNOWLEDGE_CONTRACT.md.

Rules R1 to R6 ask whether a decision can be made at all. They run in order, and the first
failure gives "unavailable". A check that cannot finish has failed. Rules R7 to R10 weigh the
evidence. All four always run, and any failure gives "uncertain". The decision is "supported"
only when all ten pass.

Reasons never name a class, plant, condition or case. They are shown for abstentions too, and
the contract hides the class there.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import math

from ._common import is_between, is_int, is_one_of, is_sha256, parse_json
from .retrieval import IndexBinding, RetrievedCases

POLICY_SCHEMA_VERSION = "1.0"
POLICY_CANDIDATE = "CANDIDATE_PENDING_CENTRAL_REVIEW"
POLICY_REVIEWED = "REVIEWED"
SCORE_LABELS = {
    "softmax_uncalibrated": "uncalibrated softmax",
    "temperature_scaled_softmax": "temperature-scaled softmax",
}

RULES = {
    "R1_PREDICTION_VALID": "The classifier record has every contract field in a valid form.",
    "R2_POLICY_REVIEWED": "A complete, enabled policy with a recorded central review exists, bound to a verifying validation report.",
    "R3_INDEX_VERIFIED": "The cases come straight from retrieve() on a verified index.",
    "R4_BINDINGS_MATCH": "Checkpoint, index, split and score type all match the policy.",
    "R5_CLASS_KNOWN": "The predicted ID and name are one canonical class.",
    "R6_CASES_VALID": "Every case is well formed, unique and in similarity order.",
    "R7_ENOUGH_GROUPS": "At least k distinct training leaf groups were found.",
    "R8_SCORE": "The classifier score is at least min_score.",
    "R9_AGREEMENT": "At least min_agreement of the k nearest leaf groups have the predicted class.",
    "R10_SIMILARITY": "The closest case of the predicted class is at least min_similarity similar.",
}


@dataclass(frozen=True)
class Evidence:
    """The measurements that rules R7 to R10 compare with the policy."""

    score: float
    groups_found: int
    groups_agreeing: int
    best_agreeing_similarity: float | None


def measure_evidence(prediction: Mapping, cases: Sequence[Mapping], k: int) -> Evidence:
    """Measure the ``k`` nearest cases. Each one stands for a different leaf group."""
    nearest = cases[:k]
    agreeing = [
        float(case["cosine_similarity"])
        for case in nearest
        if case["class_id"] == prediction["class_id"]
    ]
    return Evidence(
        score=float(prediction["score"]),
        groups_found=len(nearest),
        groups_agreeing=len(agreeing),
        best_agreeing_similarity=max(agreeing, default=None),
    )


def weigh_evidence(evidence: Evidence, policy: Mapping) -> list[tuple[str, bool, str]]:
    """Apply R7 to R10. Each outcome is (rule ID, passed, reason)."""
    k, needed = policy["k"], policy["min_agreement"]
    min_score, min_similarity = float(policy["min_score"]), float(policy["min_similarity"])

    enough = evidence.groups_found >= k
    found = f"{evidence.groups_found} of the {k} required training leaf groups were found."

    score_ok = evidence.score >= min_score
    score = (
        f"Classifier score {evidence.score:.4f} ({SCORE_LABELS[policy['score_type']]}) "
        f"{'meets' if score_ok else 'is below'} the minimum of {min_score:g}."
    )

    agree_ok = evidence.groups_agreeing >= needed
    agreement = (
        f"{evidence.groups_agreeing} of the {k} nearest training leaf groups share the "
        f"predicted class; at least {needed} are needed."
    )

    best = evidence.best_agreeing_similarity
    similar_ok = best is not None and best >= min_similarity
    if best is None:
        similarity = "None of the nearest training cases has the predicted class."
    else:
        similarity = (
            f"The closest training case of the predicted class has cosine similarity {best:.4f}, "
            f"which {'meets' if similar_ok else 'is below'} the minimum of {min_similarity:g}."
        )
    return [
        ("R7_ENOUGH_GROUPS", enough, found),
        ("R8_SCORE", score_ok, score),
        ("R9_AGREEMENT", agree_ok, agreement),
        ("R10_SIMILARITY", similar_ok, similarity),
    ]


def _is_class(class_names: Sequence[str], class_id: object, class_name: object) -> bool:
    return (
        is_int(class_id)
        and 0 <= class_id < len(class_names)
        and is_one_of(class_name, class_names[class_id])
    )


def _prediction_problem(prediction: object) -> str | None:
    if not isinstance(prediction, Mapping):
        return "There is no classifier prediction."
    get = prediction.get
    valid = {
        "class_id": is_int(get("class_id")),
        "class_name": isinstance(get("class_name"), str),
        "score": is_between(get("score"), 0.0, 1.0),
        "score_type": is_one_of(get("score_type"), *SCORE_LABELS),
        "model_sha256": is_sha256(get("model_sha256")),
    }
    bad = [field for field, ok in valid.items() if not ok]
    return f"The prediction has missing or invalid fields: {', '.join(bad)}." if bad else None


MAX_VALIDATION_REPORT_BYTES = 4 * 1024 * 1024


def _numbers_equal(left: object, right: object) -> bool:
    """Exact numeric equality across int/float/Fraction spellings of a threshold."""
    if isinstance(left, bool) or isinstance(right, bool):
        return False
    try:
        return math.isfinite(float(left)) and float(left) == float(right)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return False


def verify_validation_evidence(policy: Mapping, validation_report: object) -> str | None:
    """Verify a reviewed policy against the exact bytes of its validation report.

    Returns ``None`` only when every check passes, otherwise a problem string.
    A syntactically valid ``validation_evidence_sha256`` or a ``REVIEWED``
    status alone is never sufficient (CP05B): the report bytes must hash to
    the policy's evidence digest, and the report must record the policy's
    exact model, index, split, score type and selected thresholds, selected
    at the predeclared accuracy/coverage targets recorded in the report.
    """
    if isinstance(validation_report, str):
        report_bytes = validation_report.encode("utf-8")
    elif isinstance(validation_report, (bytes, bytearray, memoryview)):
        report_bytes = bytes(validation_report)
    else:
        return "No validation report bytes were supplied for the decision policy."
    if not report_bytes or len(report_bytes) > MAX_VALIDATION_REPORT_BYTES:
        return "The validation report for the decision policy is missing or oversized."
    if hashlib.sha256(report_bytes).hexdigest() != policy.get("validation_evidence_sha256"):
        return "The validation report does not match the decision policy's evidence hash."
    try:
        report = parse_json(report_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return "The validation report for the decision policy is not valid JSON."
    if not isinstance(report, dict):
        return "The validation report for the decision policy is not a JSON object."
    if report.get("schema_version") != POLICY_SCHEMA_VERSION:
        return "The validation report has an unsupported schema_version."
    if report.get("status") != "CANDIDATE_SELECTED" or report.get("partition") != "validation":
        return "The validation report does not record a selected validation policy."
    inputs = report.get("inputs")
    if not isinstance(inputs, Mapping):
        return "The validation report does not record its input bindings."
    bindings = {
        "model_sha256": policy.get("model_sha256"),
        "index_sha256": policy.get("index_sha256"),
        "split_manifest_sha256": policy.get("split_manifest_sha256"),
    }
    if any(inputs.get(field) != value for field, value in bindings.items()):
        return "The validation report was produced for different model, index or split artifacts."
    if report.get("score_type") != policy.get("score_type"):
        return "The validation report used a different score type than the decision policy."
    grid = report.get("grid")
    if not isinstance(grid, Mapping) or not _numbers_equal(grid.get("k"), policy.get("k")):
        return "The validation report's retrieval width does not match the decision policy."
    selected = report.get("selected")
    if not isinstance(selected, Mapping):
        return "The validation report does not record the selected thresholds."
    thresholds = ("min_agreement", "min_score", "min_similarity")
    if any(not _numbers_equal(selected.get(field), policy.get(field)) for field in thresholds):
        return "The decision policy's thresholds do not match the selected validation thresholds."
    criteria = report.get("criteria")
    if not isinstance(criteria, Mapping):
        return "The validation report does not record its selection targets."
    try:
        feasible = (
            float(selected["accuracy_low95"]) >= float(criteria["min_accuracy"])  # type: ignore[index]
            and float(selected["coverage"]) >= float(criteria["min_coverage"])  # type: ignore[index]
        )
    except (KeyError, TypeError, ValueError):
        return "The validation report does not record a feasible selection."
    if not feasible:
        return "The selected validation thresholds did not meet the recorded targets."
    return None


def _policy_problem(policy: object, validation_report: object = None) -> str | None:
    if policy is None:
        return "There is no decision policy."
    if not isinstance(policy, Mapping):
        return "The decision policy is not a record."
    get = policy.get
    review = get("review") if isinstance(get("review"), Mapping) else {}
    signed = [review.get(field) for field in ("reviewer", "date")]
    reviewed = all(isinstance(value, str) and value.strip() for value in signed)
    approved = is_one_of(get("status"), POLICY_REVIEWED) and get("enabled") is True
    if not approved or not reviewed:
        return "The decision policy has not been approved by central review."
    k = get("k")
    valid = {
        "schema_version": is_one_of(get("schema_version"), POLICY_SCHEMA_VERSION),
        "model_sha256": is_sha256(get("model_sha256")),
        "index_sha256": is_sha256(get("index_sha256")),
        "split_manifest_sha256": is_sha256(get("split_manifest_sha256")),
        "validation_evidence_sha256": is_sha256(get("validation_evidence_sha256")),
        "selection_split": is_one_of(get("selection_split"), "validation"),
        "score_type": is_one_of(get("score_type"), *SCORE_LABELS),
        "k": is_int(k) and k >= 1,
        # A strict majority is a fixed floor, whatever validation would have allowed.
        "min_agreement": is_int(k)
        and is_int(get("min_agreement"))
        and k < 2 * get("min_agreement") <= 2 * k,
        "min_score": is_between(get("min_score"), 0.0, 1.0),
        "min_similarity": is_between(get("min_similarity"), 0.0, 1.0),
    }
    bad = [field for field, ok in valid.items() if not ok]
    if bad:
        return f"The decision policy has missing or invalid fields: {', '.join(bad)}."
    # CP05B: a REVIEWED string and a well-formed hash do not authorize anything
    # by themselves. The exact report bytes behind the hash must be supplied
    # and must verify against this policy's bindings and thresholds.
    return verify_validation_evidence(policy, validation_report)  # type: ignore[arg-type]


def _index_problem(cases: object) -> str | None:
    if isinstance(cases, RetrievedCases) and isinstance(cases.binding, IndexBinding):
        return None
    return "The cases do not come straight from a verified index."


def _binding_problem(prediction: Mapping, cases: RetrievedCases, policy: Mapping) -> str | None:
    index = cases.binding
    same = {
        "checkpoint": prediction["model_sha256"] == index.model_sha256 == policy["model_sha256"],
        "case index": index.index_sha256 == policy["index_sha256"],
        "data split": index.split_manifest_sha256 == policy["split_manifest_sha256"],
        "score type": prediction["score_type"] == policy["score_type"],
    }
    bad = [name for name, ok in same.items() if not ok]
    if bad:
        return f"The prediction, case index and policy do not belong together: {', '.join(bad)}."
    return None


def _class_problem(prediction: Mapping, cases: RetrievedCases) -> str | None:
    names = cases.binding.class_names
    if _is_class(names, prediction["class_id"], prediction["class_name"]):
        return None
    return "The predicted class is not one of the canonical classes."


def _cases_problem(cases: RetrievedCases) -> str | None:
    names = cases.binding.class_names
    fields = {"case_id", "class_id", "class_name", "cosine_similarity"}
    positions = []
    for case in cases:
        if not (
            isinstance(case, Mapping)
            and case.keys() == fields
            and is_sha256(case["case_id"])
            and _is_class(names, case["class_id"], case["class_name"])
            and is_between(case["cosine_similarity"], -1.0, 1.0)
        ):
            return "A retrieved case is malformed."
        positions.append((-case["cosine_similarity"], case["case_id"]))
    if len({case_id for _, case_id in positions}) != len(positions):
        return "A retrieved case is repeated."
    if positions != sorted(positions):
        return "The retrieved cases are not in similarity order."
    return None


def _outcome(find_problem: Callable[[], str | None]) -> str | None:
    try:
        return find_problem()
    except Exception:  # whatever went wrong, a check that did not finish has not passed
        return "The evidence is not in a form that can be checked."


def reason(
    prediction: dict,
    cases: list[dict],
    *,
    policy: dict | None,
    validation_report: bytes | str | None = None,
) -> dict:
    """Decide whether independent training cases support the classifier's prediction.

    Pass ``cases`` exactly as ``CaseIndex.retrieve`` returned them, retrieved with the policy's
    ``k``. A reviewed policy additionally requires ``validation_report``: the exact bytes of
    the report whose SHA-256 is the policy's ``validation_evidence_sha256`` (see
    ``verify_validation_evidence``). Without verifiable report bytes a reviewed policy is
    treated as unapproved. Bad input is never an exception: it gives "unavailable".

    ``applied_rules`` lists each rule that ran as "<rule ID>:pass" or "<rule ID>:fail".
    "supported" means only that these experimental checks agree. It is not a diagnosis.
    """
    # Lambdas, because each gate may only look at what the gates before it have checked.
    gates = (
        ("R1_PREDICTION_VALID", lambda: _prediction_problem(prediction)),
        ("R2_POLICY_REVIEWED", lambda: _policy_problem(policy, validation_report)),
        ("R3_INDEX_VERIFIED", lambda: _index_problem(cases)),
        ("R4_BINDINGS_MATCH", lambda: _binding_problem(prediction, cases, policy)),
        ("R5_CLASS_KNOWN", lambda: _class_problem(prediction, cases)),
        ("R6_CASES_VALID", lambda: _cases_problem(cases)),
    )
    applied: list[str] = []
    for rule, find_problem in gates:
        problem = _outcome(find_problem)
        applied.append(f"{rule}:{'fail' if problem else 'pass'}")
        if problem:
            return {"decision": "unavailable", "reasons": [problem], "applied_rules": applied}

    outcomes = weigh_evidence(measure_evidence(prediction, cases, policy["k"]), policy)
    applied += [f"{rule}:{'pass' if passed else 'fail'}" for rule, passed, _ in outcomes]
    failures = [text for _, passed, text in outcomes if not passed]
    return {
        "decision": "uncertain" if failures else "supported",
        "reasons": failures or [text for _, _, text in outcomes],
        "applied_rules": applied,
    }
