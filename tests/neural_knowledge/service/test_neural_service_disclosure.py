"""Unit tests for the public-output disclosure filters."""

from __future__ import annotations

import pytest

from src.neural_knowledge.service import disclosure
from tests.neural_knowledge.service.fakes import CLASS_NAMES

TERMS = disclosure.diagnostic_terms(CLASS_NAMES)


@pytest.mark.parametrize("class_name", CLASS_NAMES)
def test_every_class_name_plant_and_condition_is_detected(class_name):
    plant, condition = class_name.split("___", 1)
    for piece in (class_name, plant, condition):
        assert disclosure.reveals_diagnosis(f"Matched {piece.replace('_', ' ')} here", TERMS), piece


@pytest.mark.parametrize(
    "text",
    [
        "Agreement among 2/5 neighbours is below the minimum",
        "Top similarity 0.41 is below the policy threshold",
        "Softmax score is below the target for a supported result",
        "No reviewed policy is configured",
        "The uploaded image is identical to an indexed training case; it was excluded from the evidence.",
    ],
)
def test_generic_evidence_reasons_are_kept(text):
    assert not disclosure.reveals_diagnosis(text, TERMS)


@pytest.mark.parametrize(
    "text",
    ["rot detected", "Leaf spots visible", "class_id: 12", "case 4f1c2a9b7d3e5a60 disagrees", "A___B"],
)
def test_indirect_identifiers_are_detected(text):
    assert disclosure.reveals_diagnosis(text, TERMS)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("failed to open /home/u/models/x.pt now", "failed to open <path> now"),
        ("bad C:\\data\\raw\\x.jpg", "bad <path>"),
        ("see https://example.org/a/b", "see https://example.org/a/b"),
        ("4/5 agree, ratio a/b", "4/5 agree, ratio a/b"),
    ],
)
def test_path_scrubbing(raw, expected):
    assert disclosure.scrub_paths(raw) == expected


def test_sanitize_knowledge_drops_mismatched_and_unsafe_content():
    entry = {
        "class_name": CLASS_NAMES[1],
        "description": "x",
    }
    assert disclosure.sanitize_knowledge(entry, class_id=0, class_name=CLASS_NAMES[0]) is None
    assert disclosure.sanitize_knowledge("text", class_id=0, class_name=CLASS_NAMES[0]) is None
    cleaned = disclosure.sanitize_knowledge(
        {"sources": [{"url": "file:///etc/passwd"}, {"url": "data:text/html,x", "title": "t"}], "plant": "P"},
        class_id=0,
        class_name=CLASS_NAMES[0],
    )
    assert cleaned == {"class_id": 0, "class_name": CLASS_NAMES[0], "plant": "P", "sources": [{"title": "t"}]}
