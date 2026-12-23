"""NeuralRuntime contract and fail-closed artifact verification."""

from __future__ import annotations

import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

torch = pytest.importorskip("torch")

from conftest import export_random_artifact

from src.neural_knowledge.model.artifacts import ArtifactVerificationError, json_bytes
from src.neural_knowledge.model.runtime import NeuralRuntime
from src.neural_knowledge.model.spec import REPO_ROOT, sha256_bytes


def load(directory, mini, **kwargs):
    kwargs.setdefault("allow_unqualified", True)
    return NeuralRuntime.load(directory, split_manifest_path=mini.split_manifest, **kwargs)


def copy(source: Path, tmp_path: Path) -> Path:
    target = tmp_path / "artifact"
    shutil.copytree(source, target)
    return target


def rewrite(directory: Path, metadata_change=None, checkpoint: bytes | None = None) -> None:
    """Modify metadata/checkpoint *and* re-bind hashes, to reach deeper checks."""
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    manifest = json.loads((directory / "artifact_manifest.json").read_text(encoding="utf-8"))
    if checkpoint is not None:
        (directory / "best_model.pt").write_bytes(checkpoint)
        metadata["checkpoint_sha256"] = manifest["model_sha256"] = sha256_bytes(checkpoint)
        manifest["files"]["best_model.pt"]["sha256"] = sha256_bytes(checkpoint)
    if metadata_change is not None:
        metadata_change(metadata, manifest)
    data = json_bytes(metadata)
    (directory / "metadata.json").write_bytes(data)
    manifest["files"]["metadata.json"]["sha256"] = sha256_bytes(data)
    (directory / "artifact_manifest.json").write_bytes(json_bytes(manifest))


def test_importing_the_runtime_does_not_import_torch():
    code = (
        "import sys\n"
        "import src.neural_knowledge.model.runtime, src.neural_knowledge.model.data\n"
        "import src.neural_knowledge.model.cases, src.neural_knowledge.model.selection\n"
        "print('torch' in sys.modules)"
    )
    completed = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
    assert completed.stdout.strip() == "False"


def test_contract_interface(smoke_artifact, mini_dataset):
    runtime = load(smoke_artifact, mini_dataset)
    assert runtime.class_names == mini_dataset.class_names and isinstance(runtime.class_names, tuple)
    assert runtime.model_sha256 == sha256_bytes((smoke_artifact / "best_model.pt").read_bytes())
    assert isinstance(runtime.cam_target_layer, torch.nn.Module) and not runtime.model.training
    assert runtime.score_type == "softmax_uncalibrated"

    image = Image.open(mini_dataset.color_root / mini_dataset.rows[0].relative_path)
    tensor = runtime.prepare(image)
    assert tensor.shape == (1, 3, 224, 224) and tensor.dtype == torch.float32
    tensor = tensor.clone().requires_grad_(True)
    logits, embedding = runtime.forward_tensor(tensor)
    assert logits.shape == (1, 38) and embedding.shape == (1, 128)
    assert torch.allclose(embedding.norm(dim=1), torch.ones(1), atol=1e-5)
    logits[0, 5].backward()
    assert tensor.grad is not None and tensor.grad.abs().sum() > 0  # autograd preserved for CAM
    scores = runtime.scores(logits.detach())
    assert torch.allclose(scores.sum(dim=1), torch.ones(1))

    prediction, vector = runtime.predict(image)
    assert set(prediction) == {"class_id", "class_name", "score", "score_type", "model_sha256"}
    assert prediction["class_name"] == runtime.class_names[prediction["class_id"]]
    assert vector.shape == (128,)


def test_inference_is_deterministic_without_dropout(smoke_artifact, mini_dataset):
    runtime = load(smoke_artifact, mini_dataset)
    image = Image.new("RGB", (300, 200), (30, 120, 40))
    runtime.model.train()  # forward_tensor restores eval mode (no dropout)
    first = runtime.forward_tensor(runtime.prepare(image))[0]
    second = runtime.forward_tensor(runtime.prepare(image))[0]
    assert torch.equal(first, second) and not runtime.model.training


def test_bad_inputs(smoke_artifact, mini_dataset):
    runtime = load(smoke_artifact, mini_dataset)
    with pytest.raises(ValueError):
        runtime.forward_tensor(torch.zeros(1, 3, 100, 100))
    with pytest.raises(ValueError):
        runtime.forward_tensor(torch.zeros(1, 3, 224, 224, dtype=torch.float64))
    with pytest.raises(ValueError):
        runtime.scores(torch.zeros(1, 10))
    with pytest.raises(TypeError):
        runtime.prepare("leaf.jpg")


def test_unqualified_runs_are_refused_by_default(smoke_artifact, mini_dataset):
    with pytest.raises(ArtifactVerificationError, match="not a fully trained model"):
        NeuralRuntime.load(smoke_artifact, split_manifest_path=mini_dataset.split_manifest)


def test_missing_artifacts(tmp_path, mini_dataset):
    with pytest.raises(ArtifactVerificationError):
        load(tmp_path / "nothing", mini_dataset)
    with pytest.raises(ArtifactVerificationError):
        load(tmp_path, mini_dataset)


def test_tampered_bytes_are_detected(tmp_path, smoke_artifact, mini_dataset):
    directory = copy(smoke_artifact, tmp_path)
    data = bytearray((directory / "best_model.pt").read_bytes())
    data[len(data) // 2] ^= 1
    (directory / "best_model.pt").write_bytes(bytes(data))
    with pytest.raises(ArtifactVerificationError, match="Checkpoint checksum"):
        load(directory, mini_dataset)
    directory = copy(smoke_artifact, tmp_path / "second")
    metadata = (directory / "metadata.json").read_text(encoding="utf-8").replace("cosine", "linear")
    (directory / "metadata.json").write_text(metadata, encoding="utf-8")
    with pytest.raises(ArtifactVerificationError, match="metadata.json checksum"):
        load(directory, mini_dataset)


def _swap_classes(metadata, manifest):
    names = metadata["class_names"]
    names[0], names[1] = names[1], names[0]


def _bad_temperature(metadata, manifest):
    metadata["temperature"] = 0.5  # uncalibrated scores require T = 1


def _other_cam_layer(metadata, manifest):
    metadata["cam_target_layer"] = "features.0"


def _claim_full_transfer_without_weights(metadata, manifest):
    metadata["run_kind"] = manifest["run_kind"] = "full"
    metadata["architecture"] = manifest["architecture"] = "mobilenet_v3_small"
    metadata["cam_target_layer"] = "features.12"


@pytest.mark.parametrize(
    "change, message",
    [
        (_swap_classes, "canonical"),
        (_bad_temperature, "require T=1"),
        (_other_cam_layer, "CAM target"),
        (_claim_full_transfer_without_weights, "pretrained"),
    ],
)
def test_consistent_but_invalid_metadata_is_rejected(tmp_path, smoke_artifact, mini_dataset, change, message):
    directory = copy(smoke_artifact, tmp_path)
    rewrite(directory, metadata_change=change)
    with pytest.raises(ArtifactVerificationError, match=message):
        load(directory, mini_dataset)


def test_different_split_manifest_is_rejected(tmp_path, smoke_artifact, mini_dataset):
    other = tmp_path / "other.csv"
    other.write_bytes(mini_dataset.split_manifest.read_bytes() + b"\n")
    with pytest.raises(ArtifactVerificationError, match="split manifest"):
        NeuralRuntime.load(smoke_artifact, split_manifest_path=other, allow_unqualified=True)


class _Payload:
    pass


@pytest.mark.parametrize("kind", ["object", "wrong_architecture", "nan"])
def test_unsafe_or_mismatched_checkpoints_are_rejected(tmp_path, smoke_artifact, mini_dataset, kind):
    directory = copy(smoke_artifact, tmp_path)
    buffer = io.BytesIO()
    if kind == "object":
        torch.save({"model": _Payload()}, buffer)
    else:
        state = torch.load(directory / "best_model.pt", weights_only=True)
        if kind == "nan":
            state["embedding.weight"][0, 0] = float("nan")
        else:
            state.pop("embedding.weight")
        torch.save(state, buffer)
    rewrite(directory, checkpoint=buffer.getvalue())
    with pytest.raises(ArtifactVerificationError):
        load(directory, mini_dataset)


def test_full_custom_cnn_loads_without_opt_in(tmp_path, mini_dataset):
    export_random_artifact(tmp_path, mini_dataset, run_kind="full")
    runtime = NeuralRuntime.load(tmp_path, split_manifest_path=mini_dataset.split_manifest)
    assert runtime.metadata["run_kind"] == "full"
    assert runtime.metadata["data"]["split_manifest_sha256"] == mini_dataset.split_sha256
