"""facts.json covers the real taxonomy, and load_facts rejects anything incomplete."""

from __future__ import annotations

import copy
import json
import re
from collections import Counter

import pytest

from src.neural_knowledge.knowledge.facts import KnowledgeBaseError, load_facts


@pytest.fixture
def facts_path(synthetic):
    return synthetic.root / "knowledge_base/plant_disease/facts.json"


@pytest.fixture
def facts(facts_path, synthetic):
    return load_facts(facts_path, synthetic.class_names)


# --- the real file ----------------------------------------------------------------------------


def test_every_canonical_class_is_covered_in_id_order(facts, synthetic):
    assert tuple(facts) == synthetic.class_names
    assert [record["class_id"] for record in facts.values()] == list(range(38))
    types = Counter(record["condition_type"] for record in facts.values())
    assert types == {"disease": 25, "healthy": 12, "pest": 1}
    assert facts["Tomato___Spider_mites Two-spotted_spider_mite"]["condition_type"] == "pest"


def test_records_agree_with_the_approved_metadata(facts, synthetic):
    metadata = json.loads(
        (synthetic.root / "models/images/metadata.json").read_text(encoding="utf-8")
    )
    assert len(metadata["class_details"]) == 38
    for class_name, details in metadata["class_details"].items():
        record = facts[class_name]
        assert record["class_id"] == details["class_id"]
        assert record["is_healthy"] is details["is_healthy"]
        assert record["plant"] == details["plant"].replace("_", " ")


def test_condition_names_the_disease_of_its_own_class(facts):
    def words(text):
        return set(re.findall(r"[a-z]{4,}", text.lower())) - {"leaf", "spot", "tomato"}

    for class_name, record in facts.items():
        assert words(class_name.partition("___")[2]) & words(record["condition"]), class_name


def test_text_gives_no_treatment_advice_and_never_claims_an_observation(facts):
    advice = r"fungicid|pesticid|insecticid|miticid|bactericid|\bappl(y|ied)\b|\btreat"
    observation = r"\byour?\b|\bupload|\bdetected\b|\bobserved\b|\bthis (image|photo|leaf)\b"
    for class_name, record in facts.items():
        text = " ".join(
            [record["description"], *record["typical_visual_signs"], *record["limitations"]]
        )
        assert not re.search(f"{advice}|{observation}", text, re.IGNORECASE), class_name


def test_healthy_records_promise_nothing(facts):
    for record in facts.values():
        if record["is_healthy"]:
            assert "does not guarantee" in record["limitations"][0]


def test_quote_table_lists_exactly_the_cited_pages(facts, synthetic):
    text = (synthetic.root / "docs/evidence/A6/CP02/source_quotes.csv").read_text("utf-8")
    cited = {source["url"] for record in facts.values() for source in record["sources"]}
    assert cited == set(re.findall(r"^[\d ]+,(https://[^,]+),", text, re.MULTILINE))


# --- rejection --------------------------------------------------------------------------------


@pytest.fixture
def load_changed(facts_path, synthetic, tmp_path):
    """Load a copy of the real file after ``change(content)``."""

    def load(change):
        content = copy.deepcopy(json.loads(facts_path.read_text(encoding="utf-8")))
        change(content)
        path = tmp_path / "facts.json"
        path.write_text(json.dumps(content), encoding="utf-8")
        return load_facts(path, synthetic.class_names)

    return load


def test_unchanged_copy_loads(load_changed, facts):
    assert load_changed(lambda content: None) == facts


@pytest.mark.parametrize(
    "change",
    [
        lambda content: content.update(schema_version="2.0"),
        lambda content: content.pop("classes"),
        lambda content: content["classes"].pop(),
        lambda content: content["classes"].append(content["classes"][0]),
        lambda content: content["classes"].reverse(),
        lambda content: content["classes"].__setitem__(5, None),
    ],
    ids=["schema", "no classes", "37 classes", "39 classes", "order", "not a record"],
)
def test_wrong_coverage_is_rejected(load_changed, change):
    with pytest.raises(KnowledgeBaseError):
        load_changed(change)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"class_id": 1}, "class_id"),
        ({"class_id": False}, "class_id"),
        ({"class_name": "Apple___Unknown"}, "class_name"),
        ({"plant": "Pear"}, "plant"),
        ({"condition_type": "fungus"}, "condition_type"),
        ({"condition_type": "healthy"}, "healthy indicator"),
        ({"is_healthy": True}, "healthy indicator"),
        ({"is_healthy": 0}, "healthy indicator"),
        ({"condition": ""}, "condition or description"),
        ({"description": " "}, "condition or description"),
        ({"typical_visual_signs": []}, "typical_visual_signs"),
        ({"typical_visual_signs": "Spots"}, "typical_visual_signs"),
        ({"limitations": [""]}, "limitations"),
        ({"sources": None}, "sources"),
        ({"sources": []}, "no source supports"),
        ({"treatment": "none"}, "fields differ"),
    ],
    ids=str,
)
def test_invalid_record_is_rejected(load_changed, changes, message):
    with pytest.raises(KnowledgeBaseError, match=f"class 0: .*{message}"):
        load_changed(lambda content: content["classes"][0].update(changes))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"title": ""}, "title or publisher"),
        ({"publisher": None}, "title or publisher"),
        ({"url": None}, "URL"),
        ({"url": "http://example.org/page"}, "https"),
        ({"url": "https:///page"}, "https"),
        ({"url": "https://["}, "https"),
        ({"accessed_date": "22/12/2026"}, "accessed_date"),
        ({"accessed_date": None}, "accessed_date"),
        ({"supported_fields": []}, "which fields"),
        ({"supported_fields": ["condition"]}, "which fields"),
        ({"supported_fields": ["description"]}, "no source supports typical_visual_signs"),
        ({"note": "extra"}, "wrong fields"),
    ],
    ids=str,
)
def test_invalid_source_is_rejected(load_changed, changes, message):
    with pytest.raises(KnowledgeBaseError, match=message):
        load_changed(lambda content: content["classes"][0]["sources"][0].update(changes))


@pytest.mark.parametrize(
    "text",
    [
        "",
        "[]",
        '{"classes": [], "classes": []}',
        "\udcff",
        pytest.param("[" * 200_000, id="deeply nested"),
    ],
    ids=repr,
)
def test_unreadable_file_is_rejected(tmp_path, synthetic, text):
    path = tmp_path / "facts.json"
    path.write_bytes(text.encode("utf-8", "surrogateescape"))
    with pytest.raises(KnowledgeBaseError):
        load_facts(path, synthetic.class_names)


def test_missing_file_is_rejected_without_revealing_its_folder(tmp_path, synthetic):
    with pytest.raises(KnowledgeBaseError) as error:
        load_facts(tmp_path / "facts.json", synthetic.class_names)
    assert str(tmp_path) not in str(error.value)
