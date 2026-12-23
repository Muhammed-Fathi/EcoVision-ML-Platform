"""Train-only case index export, training/resume and selection (integration)."""

from __future__ import annotations

import csv
import json
import shutil

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from conftest import export_random_artifact

from src.neural_knowledge.model.artifacts import ArtifactVerificationError
from src.neural_knowledge.model.cases import (
    CASE_ROW_KEYS,
    export_case_index,
    export_validation_outputs,
)
from src.neural_knowledge.model.data import DataVerificationError, rows_for_split
from src.neural_knowledge.model.runtime import NeuralRuntime
from src.neural_knowledge.model.selection import check_comparable, rank_runs, select_and_export
from src.neural_knowledge.model.spec import case_id, sha256_bytes, sha256_file
from src.neural_knowledge.model.training import TrainConfig, train_model, with_overrides


def quiet(_message: str) -> None:
    return None


def export(runtime, mini, target, **kwargs):
    return export_case_index(
        runtime, split_rows=mini.rows, inventory=mini.inventory, color_root=mini.color_root,
        output_dir=target, num_workers=0, split_manifest_path=mini.split_manifest, log=quiet, **kwargs,
    )


def test_case_index_is_train_only_and_hash_bound(tmp_path, smoke_artifact, mini_dataset):
    runtime = NeuralRuntime.load(smoke_artifact, split_manifest_path=mini_dataset.split_manifest, allow_unqualified=True)
    manifest = export(runtime, mini_dataset, tmp_path)
    assert manifest["model_sha256"] == runtime.model_sha256 and manifest["rows"] == 76
    assert manifest["complete_train_split"] is True and manifest["split"] == "train"
    assert manifest["split_manifest_sha256"] == mini_dataset.split_sha256
    for name, info in manifest["files"].items():
        assert sha256_file(tmp_path / name) == info["sha256"]
    with np.load(tmp_path / "case_embeddings.npz", allow_pickle=False) as saved:
        embeddings = saved["embeddings"]
    assert embeddings.dtype == np.float32 and embeddings.shape == (76, 128)
    assert np.allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-5)
    records = [json.loads(line) for line in (tmp_path / "cases.jsonl").read_text(encoding="utf-8").splitlines()]
    train = rows_for_split(mini_dataset.rows, "train")
    assert [r["relative_path"] for r in records] == [row.relative_path for row in train]
    for record in records:
        assert set(record) == set(CASE_ROW_KEYS) and record["split"] == "train"
        assert record["case_id"] == case_id(record["relative_path"])
        assert record["class_name"] == runtime.class_names[record["class_id"]]
        assert record["image_sha256"] == sha256_bytes((mini_dataset.color_root / record["relative_path"]).read_bytes())
    assert str(mini_dataset.color_root) not in (tmp_path / "case_index_manifest.json").read_text(encoding="utf-8")

    # Row i of the matrix must be the embedding of record i.
    from PIL import Image

    _, vector = runtime.predict(Image.open(mini_dataset.color_root / records[7]["relative_path"]))
    assert np.allclose(vector, embeddings[7], atol=1e-5)


def test_validation_outputs_are_separate(tmp_path, smoke_artifact, mini_dataset):
    runtime = NeuralRuntime.load(smoke_artifact, split_manifest_path=mini_dataset.split_manifest, allow_unqualified=True)
    manifest = export_validation_outputs(
        runtime, split_rows=mini_dataset.rows, inventory=mini_dataset.inventory, color_root=mini_dataset.color_root,
        output_dir=tmp_path, num_workers=0, split_manifest_path=mini_dataset.split_manifest, log=quiet,
    )
    assert manifest["kind"] == "neural_validation_outputs" and manifest["rows"] == 38
    with np.load(tmp_path / "validation_outputs.npz", allow_pickle=False) as saved:
        assert saved["logits"].shape == (38, 38) and saved["embeddings"].shape == (38, 128)
        assert saved["labels"].tolist() == list(range(38))


def test_export_rejects_modified_images_and_partial_full_index(tmp_path, mini_dataset):
    export_random_artifact(tmp_path / "full", mini_dataset, run_kind="full")
    runtime = NeuralRuntime.load(tmp_path / "full", split_manifest_path=mini_dataset.split_manifest)
    with pytest.raises(ValueError, match="complete split"):
        export(runtime, mini_dataset, tmp_path / "partial", per_class=1)
    color = tmp_path / "color"
    shutil.copytree(mini_dataset.color_root, color)
    victim = rows_for_split(mini_dataset.rows, "train")[0].relative_path
    with (color / victim).open("ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(DataVerificationError):
        export_case_index(
            runtime, split_rows=mini_dataset.rows, inventory=mini_dataset.inventory, color_root=color,
            output_dir=tmp_path / "index", num_workers=0, split_manifest_path=mini_dataset.split_manifest, log=quiet,
        )
    assert not (tmp_path / "index" / "case_index_manifest.json").exists()


def _config(**overrides) -> TrainConfig:
    base = TrainConfig(architecture="custom_cnn", run_kind="smoke", batch_size=16, num_workers=0,
                       scratch_epochs=2, patience=5)
    return with_overrides(base, overrides)


def _train(run_dir, mini, config=None, **kwargs):
    kwargs.setdefault("log", quiet)
    return train_model(
        config or _config(),
        train_rows=rows_for_split(mini.rows, "train"),
        val_rows=rows_for_split(mini.rows, "validation"),
        color_root=mini.color_root, run_dir=run_dir, class_names=mini.class_names,
        data_report={"split_manifest_sha256": mini.split_sha256, "inventory_digest_sha256": "0" * 64},
        plots=False, **kwargs,
    )


def test_training_refuses_test_rows_and_partial_full_runs(tmp_path, mini_dataset):
    test_rows = [row for row in mini_dataset.rows if row.split == "test"]
    with pytest.raises(PermissionError):
        train_model(
            _config(), train_rows=test_rows, val_rows=test_rows, color_root=mini_dataset.color_root,
            run_dir=tmp_path, class_names=mini_dataset.class_names, data_report={},
        )
    with pytest.raises(ValueError, match="complete"):
        _train(tmp_path, mini_dataset, config=_config(run_kind="full"))


class _Interrupt(Exception):
    pass


def test_resume_reproduces_uninterrupted_training_then_select_and_load(tmp_path, mini_dataset):
    reference = _train(tmp_path / "reference", mini_dataset)

    def interrupt(message: str) -> None:
        if "epoch 1" in message:
            raise _Interrupt

    with pytest.raises(_Interrupt):
        _train(tmp_path / "resumed", mini_dataset, log=interrupt)
    resumed = _train(tmp_path / "resumed", mini_dataset, resume=True)
    assert resumed["epochs_run"] == reference["epochs_run"] == 2

    def losses(name):
        with (tmp_path / name / "history.csv").open(encoding="utf-8", newline="") as handle:
            return [float(row["val_loss"]) for row in csv.DictReader(handle)]

    assert losses("resumed") == pytest.approx(losses("reference"), rel=1e-4)
    with pytest.raises(ValueError, match="Cannot resume"):
        _train(tmp_path / "resumed", mini_dataset, config=_config(scratch_epochs=3), resume=True)
    with pytest.raises(ValueError, match="all three architectures"):
        select_and_export(
            [tmp_path / "reference"], artifact_dir=None, results_dir=tmp_path / "r", class_names=mini_dataset.class_names
        )

    runs = [tmp_path / "reference", tmp_path / "resumed"]
    with pytest.raises(ArtifactVerificationError, match="different split manifest"):
        # The runs were trained on the synthetic split, not the committed one.
        select_and_export(
            runs, artifact_dir=tmp_path / "wrong", results_dir=tmp_path / "w",
            class_names=mini_dataset.class_names, allow_unqualified=True, latency_iterations=1,
        )
    outcome = select_and_export(
        runs, artifact_dir=tmp_path / "artifact", results_dir=tmp_path / "results",
        class_names=mini_dataset.class_names, allow_unqualified=True, latency_iterations=2,
        split_manifest_path=mini_dataset.split_manifest,
    )
    assert outcome["selection"]["qualified"] is False
    assert (tmp_path / "results" / "model_comparison.csv").is_file()
    runtime = NeuralRuntime.load(
        tmp_path / "artifact", split_manifest_path=mini_dataset.split_manifest, allow_unqualified=True
    )
    assert runtime.metadata["run_kind"] == "smoke"
    assert runtime.model_sha256 == outcome["manifest"]["model_sha256"]


def test_selection_rule_and_comparability():
    def run(architecture, f1, balanced, latency, **extra):
        return {
            "architecture": architecture, "run_kind": "full", "run_dir": architecture,
            "validation": {"macro_f1": f1, "balanced_accuracy": balanced},
            "latency": {"median_ms": latency},
            "data": {"split_manifest_sha256": "s", "validation_images": 4_239}, **extra,
        }

    ranked = rank_runs([
        run("custom_cnn", 0.90, 0.95, 1.0),
        run("mobilenet_v3_small", 0.95, 0.90, 9.0),
        run("efficientnet_b0", 0.95, 0.91, 20.0),
    ])
    assert [r["architecture"] for r in ranked] == ["efficientnet_b0", "mobilenet_v3_small", "custom_cnn"]
    tie = rank_runs([run("custom_cnn", 0.9, 0.9, 5.0), run("mobilenet_v3_small", 0.9, 0.9, 2.0)])
    assert tie[0]["architecture"] == "mobilenet_v3_small"
    runs = [run("custom_cnn", 0.9, 0.9, 1.0), run("mobilenet_v3_small", 0.9, 0.9, 1.0)]
    with pytest.raises(ValueError, match="efficientnet_b0"):
        check_comparable(runs, require_full=True)
    runs[1]["data"] = {"split_manifest_sha256": "other", "validation_images": 4_239}
    with pytest.raises(ValueError, match="different splits"):
        check_comparable(runs, require_full=False)


def test_from_scratch_config_never_claims_pretrained_weights():
    assert TrainConfig("custom_cnn", pretrained=True).pretrained is False
    assert TrainConfig("mobilenet_v3_small").pretrained is True
