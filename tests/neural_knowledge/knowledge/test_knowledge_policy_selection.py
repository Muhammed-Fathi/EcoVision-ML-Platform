"""select_policy.py: validation-only selection and its hand-off to reason() (synthetic)."""

from __future__ import annotations

import csv
import io
import json
import math

import numpy as np
import pytest

from scripts.neural_knowledge import select_policy as script
from src.neural_knowledge.knowledge.reasoning import Evidence, reason
from src.neural_knowledge.knowledge.retrieval import class_map_sha256


class SyntheticValidation:
    """A SYNTHETIC validation export: two photos of one leaf group for each of the 38 classes.

    Images are recognized correctly with a high score, apart from the changes a test makes.
    """

    def __init__(self, export, synthetic, directory):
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
        self.write()

    def write(self, **manifest_changes):
        outputs = self.synthetic.to_npz(embeddings=self.embeddings, logits=self.logits)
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
            **manifest_changes,
        }
        (self.directory / "validation_manifest.json").write_text(json.dumps(manifest))
        inventory = [
            [row["relative_path"], 1, row["image_sha256"]]
            for row in self.export.rows + self.export.other_rows
        ]
        self.dataset_manifest.write_text(json.dumps({"inventory": {"rows": inventory}}))

    def run(self, min_accuracy=0.8, min_coverage=0.5):
        return script.main(
            [
                f"--checkpoint={self.checkpoint}",
                f"--index-dir={self.export.directory}",
                f"--validation-dir={self.directory}",
                f"--output-dir={self.output}",
                f"--split-manifest={self.export.split_path}",
                f"--dataset-manifest={self.dataset_manifest}",
                f"--min-accuracy={min_accuracy}",
                f"--min-coverage={min_coverage}",
            ]
        )

    def read(self, name):
        return json.loads((self.output / name).read_text(encoding="utf-8"))


@pytest.fixture
def validation(export, synthetic, tmp_path):
    return SyntheticValidation(export, synthetic, tmp_path)


# --- the calculation ---------------------------------------------------------------------------


@pytest.mark.parametrize(("share", "n"), [(0.0, 5), (0.3, 40), (0.97, 1449), (1.0, 38)])
def test_wilson_interval_satisfies_its_defining_equation(share, n):
    # Each bound b is a true share that lies exactly 1.96 standard errors from the seen share.
    low, high = script.wilson_interval(share, n)
    assert 0 <= low <= share <= high <= 1
    for bound in (low, high):
        distance = script.Z_95 * math.sqrt(bound * (1 - bound) / n)
        assert abs(share - bound) == pytest.approx(distance, abs=1e-9)


def test_interval_counts_leaves_not_photos():
    chosen = np.ones(100, dtype=bool)
    correct = np.ones(100, dtype=bool)
    separate = script.summarize(chosen, correct, np.arange(100))
    repeated = script.summarize(chosen, correct, np.arange(100) // 10)
    assert separate["accuracy"] == repeated["accuracy"] == 1.0
    assert repeated["leaf_groups"] == 10
    assert repeated["accuracy_low95"] == script.wilson_interval(1.0, 10)[0]
    assert repeated["accuracy_low95"] < separate["accuracy_low95"]


def test_nothing_chosen_gives_no_accuracy_rather_than_a_perfect_one():
    nothing = script.summarize(np.zeros(3, dtype=bool), np.ones(3, dtype=bool), np.arange(3))
    assert (nothing["coverage"], nothing["accuracy"], nothing["accuracy_low95"]) == (0, None, None)


def point(**changes):
    return {
        "images": 50,
        "coverage": 0.5,
        "accuracy": 0.9,
        "accuracy_low95": 0.85,
        "min_agreement": 3,
        "min_similarity": 0.0,
        "min_score": 0.0,
        **changes,
    }


@pytest.mark.parametrize(
    ("points", "winner"),
    [
        ([point(), point(images=60, coverage=0.6)], 1),
        ([point(), point(images=60, coverage=0.6, accuracy_low95=0.79)], 0),
        ([point(), point(accuracy=0.95)], 1),
        ([point(min_agreement=4), point(min_similarity=0.9)], 0),
        ([point(min_similarity=0.5), point(min_score=0.9)], 0),
        ([point(), point(min_score=0.5)], 1),
        ([point(coverage=0.49)], None),
        ([point(images=0, coverage=0.0, accuracy=None, accuracy_low95=None)], None),
    ],
    ids=[
        "more coverage",
        "accuracy bound first",
        "tie: accuracy",
        "tie: agreement",
        "tie: similarity",
        "tie: score",
        "too little coverage",
        "nothing supported",
    ],
)
def test_choice_follows_the_stated_order(points, winner):
    assert script.choose(points, min_accuracy=0.8, min_coverage=0.5) == winner


def test_sweep_applies_all_four_rules():
    evidence = [
        Evidence(score=0.9, groups_found=5, groups_agreeing=5, best_agreeing_similarity=0.95),
        Evidence(score=0.9, groups_found=4, groups_agreeing=4, best_agreeing_similarity=0.95),
        Evidence(score=0.4, groups_found=5, groups_agreeing=5, best_agreeing_similarity=0.95),
        Evidence(score=0.9, groups_found=5, groups_agreeing=3, best_agreeing_similarity=0.95),
        Evidence(score=0.9, groups_found=5, groups_agreeing=5, best_agreeing_similarity=0.40),
        Evidence(score=0.9, groups_found=5, groups_agreeing=0, best_agreeing_similarity=None),
    ]
    points, masks = script.sweep(evidence, np.ones(6, dtype=bool), np.arange(6))
    position = next(
        number
        for number, item in enumerate(points)
        if (item["min_agreement"], item["min_score"], item["min_similarity"]) == (4, 0.5, 0.5)
    )
    assert masks[position].tolist() == [True, False, False, False, False, False]


# --- the whole run -----------------------------------------------------------------------------


def test_candidate_is_disabled_until_central_review_and_then_drives_reason(
    validation, index, synthetic
):
    assert validation.run() == 0
    candidate = validation.read("policy_candidate.json")
    report_bytes = (validation.output / "validation_report.json").read_bytes()
    report = json.loads(report_bytes)
    assert (candidate["status"], candidate["enabled"], candidate["review"]) == (
        "CANDIDATE_PENDING_CENTRAL_REVIEW",
        False,
        None,
    )
    assert candidate["validation_evidence_sha256"] == synthetic.sha256(report_bytes)
    assert candidate["index_sha256"] == index.binding.index_sha256
    assert report["partition"] == candidate["selection_split"] == "validation"
    assert report["selected"]["coverage"] == 1.0

    prediction = {
        "class_id": 12,
        "class_name": synthetic.class_names[12],
        "score": 0.995,
        "score_type": "softmax_uncalibrated",
        "model_sha256": synthetic.model_sha256,
    }
    cases = index.retrieve(synthetic.class_vector(12, seed=321), candidate["k"])
    assert reason(prediction, cases, policy=candidate)["decision"] == "unavailable"
    reviewed = {
        **candidate,
        "status": "REVIEWED",
        "enabled": True,
        "review": {"reviewer": "SYNTHETIC reviewer", "date": "2026-01-01"},
    }
    # CP05B: the flipped-to-REVIEWED policy is authorized only together with
    # the exact report bytes its evidence hash binds (read back from disk).
    assert (
        reason(prediction, cases, policy=reviewed, validation_report=report_bytes)["decision"]
        == "supported"
    )
    assert reason(prediction, cases, policy=reviewed)["decision"] == "unavailable"


def test_retrieval_removes_confident_mistakes_that_the_score_cannot(validation):
    # Three leaves (six photos) get a wrong class at a full score; their vectors stay right.
    for photo in range(6):
        validation.logits[photo] = 0
        validation.logits[photo, 37] = 20.0
    validation.write()
    assert validation.run(min_accuracy=0.9) == 0
    report = validation.read("validation_report.json")
    assert report["classifier_only"]["errors"] == 6
    assert report["selected"]["errors"] == 0
    assert report["selected"]["images"] == 70
    assert report["classifier_only_at_same_coverage"]["images"] == 70
    assert report["classifier_only_at_same_coverage"]["errors"] == 6
    assert report["images_failing_rule"]["R9_AGREEMENT"] == 6
    table = report["per_class"]
    assert [row["images_supported"] for row in table[:4]] == [0, 0, 0, 2]
    assert all(row["few_leaf_groups"] for row in table)


def test_no_feasible_policy_writes_a_report_but_no_candidate(validation):
    # 38 leaf groups cannot show 99% accuracy, even without a single error.
    assert validation.run(min_accuracy=0.99) == 0
    assert validation.read("validation_report.json")["status"] == "NO_FEASIBLE_POLICY"
    assert not (validation.output / "policy_candidate.json").exists()


def test_sweep_file_lists_the_whole_grid_and_is_bound_to_the_report(validation, synthetic):
    validation.run()
    data = (validation.output / "policy_sweep.csv").read_bytes()
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8"))))
    assert len(rows) == 3 * 24 * 24
    report = validation.read("validation_report.json")
    assert report["grid"]["sweep_sha256"] == synthetic.sha256(data)


def test_repeat_run_is_identical_and_never_overwrites(validation, capsys):
    validation.run()
    before = {path.name: path.read_bytes() for path in validation.output.iterdir()}
    assert validation.run() == 2
    assert "Refusing to overwrite" in capsys.readouterr().err
    validation.output = validation.output.with_name("again")
    validation.run()
    assert {path.name: path.read_bytes() for path in validation.output.iterdir()} == before


def test_temperature_changes_the_score_that_is_thresholded(validation):
    validation.write(score_type="temperature_scaled_softmax", temperature=3.0)
    assert validation.run() == 0
    expected = math.exp(3) / (math.exp(3) + 37)  # logit 9 over temperature 3, against 37 zeros
    assert validation.read("policy_candidate.json")["min_score"] <= expected < 0.36


def test_both_targets_must_be_chosen_by_the_reviewer(validation):
    with pytest.raises(SystemExit):
        script.main([f"--checkpoint={validation.checkpoint}"])
    with pytest.raises(SystemExit):
        validation.run(min_accuracy=1.5)


# --- leakage and invalid evidence ----------------------------------------------------------------


@pytest.mark.parametrize("partition", ["test", "train"])
def test_rows_from_other_partitions_stop_the_run(validation, capsys, partition):
    source = validation.export.other_rows + validation.export.rows
    validation.rows[0] = next(row for row in source if row["split"] == partition)
    validation.write()
    assert validation.run() == 2
    assert "not in the validation partition" in capsys.readouterr().err
    assert not validation.output.exists()


def test_partial_validation_export_stops_the_run(validation, capsys):
    validation.rows.pop()
    validation.embeddings, validation.logits = validation.embeddings[:-1], validation.logits[:-1]
    validation.write()
    assert validation.run() == 2
    assert "covers 75 of 76" in capsys.readouterr().err


@pytest.mark.parametrize(
    "changes",
    [
        {"model_sha256": "0" * 64},
        {"split_manifest_sha256": "0" * 64},
        {"class_map_sha256": "0" * 64},
        {"validation_outputs_sha256": "0" * 64},
        {"validation_cases_sha256": "0" * 64},
        {"score_type": "probability"},
        {"temperature": 2.0},
        {"temperature": 0, "score_type": "temperature_scaled_softmax"},
        {"temperature": None, "score_type": "temperature_scaled_softmax"},
    ],
    ids=str,
)
def test_validation_evidence_with_a_wrong_binding_stops_the_run(validation, changes):
    validation.write(**changes)
    assert validation.run() == 2
    assert not validation.output.exists()


def test_other_checkpoint_stops_the_run(validation):
    validation.checkpoint.write_bytes(b"SYNTHETIC other checkpoint")
    assert validation.run() == 2


def test_images_that_differ_from_the_approved_dataset_stop_the_run(validation, capsys):
    content = json.loads(validation.dataset_manifest.read_text())
    content["inventory"]["rows"][0][2] = "0" * 64
    validation.dataset_manifest.write_text(json.dumps(content))
    assert validation.run() == 2
    assert "1 exported image hashes differ" in capsys.readouterr().err


@pytest.mark.parametrize(
    "text",
    [
        "",
        "null",
        "{}",
        '{"inventory": {"rows": [1]}}',
        pytest.param("[" * 200_000, id="deeply nested"),
    ],
)
def test_unreadable_dataset_manifest_stops_the_run(validation, capsys, text):
    validation.dataset_manifest.write_text(text)
    assert validation.run() == 2
    assert "dataset manifest" in capsys.readouterr().err
    assert not validation.output.exists()


def test_unnormalized_validation_vector_stops_the_run(validation, capsys):
    validation.embeddings[0] *= 2
    validation.write()
    assert validation.run() == 2
    assert "not L2-normalized" in capsys.readouterr().err
