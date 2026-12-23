"""``NeuralRuntime``: the CP00 v1 inference interface consumed by B, C and D.

PyTorch is imported only inside :meth:`NeuralRuntime.load`, so importing this
module never requires torch. Loading fails closed: metadata, checksums, class
map, preprocessing and split provenance must all verify, the checkpoint is a
tensor-only ``state_dict`` loaded with ``weights_only=True``, and artifacts that
are not from a *full* training run are refused unless ``allow_unqualified=True``
(tests and integration smoke checks only).
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from .artifacts import ArtifactVerificationError, load_verified_artifacts
from .preprocessing import PreprocessSpec
from .spec import INPUT_SIZE, NUM_CLASSES, SPLIT_MANIFEST_PATH

if TYPE_CHECKING:  # pragma: no cover
    import torch

__all__ = ["NeuralRuntime", "ArtifactVerificationError"]


class NeuralRuntime:
    """Verified model plus the exact preprocessing it was trained and validated with.

    Attributes (contract): ``model``, ``cam_target_layer``, ``class_names``,
    ``model_sha256``. Extras: ``metadata``, ``score_type``, ``temperature``,
    ``device``, ``preprocessing`` and :meth:`view` for overlay alignment.
    """

    def __init__(self, *, model: Any, metadata: dict[str, Any], model_sha256: str, device: Any):
        self.model = model
        self.metadata = metadata
        self.model_sha256 = model_sha256
        self.device = device
        self.cam_target_layer = model.cam_target_layer
        self.class_names: tuple[str, ...] = tuple(metadata["class_names"])
        self.preprocessing = PreprocessSpec.from_metadata(metadata["preprocessing"])
        self.score_type: str = metadata["score_type"]
        self.temperature = float(metadata["temperature"])

    @classmethod
    def load(
        cls,
        artifact_dir: Path,
        device: str = "cpu",
        *,
        allow_unqualified: bool = False,
        split_manifest_path: Path = SPLIT_MANIFEST_PATH,
    ) -> "NeuralRuntime":
        metadata, manifest, checkpoint = load_verified_artifacts(
            Path(artifact_dir), allow_unqualified=allow_unqualified, split_manifest_path=split_manifest_path
        )
        import torch

        from .architectures import build_model

        device_obj = torch.device(device)
        if device_obj.type not in ("cpu", "cuda"):
            raise ValueError("device must be 'cpu' or 'cuda'.")
        if device_obj.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")
        try:
            state = torch.load(io.BytesIO(checkpoint), map_location="cpu", weights_only=True)
        except Exception as exc:  # anything not loadable as plain tensors
            raise ArtifactVerificationError("Checkpoint is not a tensor-only state_dict.") from exc
        if not isinstance(state, dict) or not all(isinstance(v, torch.Tensor) for v in state.values()):
            raise ArtifactVerificationError("Checkpoint is not a tensor-only state_dict.")
        if not all(torch.isfinite(v).all() for v in state.values() if v.is_floating_point()):
            raise ArtifactVerificationError("Checkpoint contains non-finite weights.")
        dropout = float(metadata.get("architecture_config", {}).get("dropout", 0.0))
        model = build_model(metadata["architecture"], dropout=dropout)
        try:
            model.load_state_dict(state, strict=True)
        except RuntimeError as exc:
            raise ArtifactVerificationError("Checkpoint does not match the recorded architecture.") from exc
        model.to(device_obj).eval()
        return cls(model=model, metadata=metadata, model_sha256=manifest["model_sha256"], device=device_obj)

    def view(self, image: Image.Image) -> Image.Image:
        """The 224x224 RGB image the network sees (for overlays)."""
        return self.preprocessing.view(image)

    def prepare(self, image: Image.Image) -> "torch.Tensor":
        """float32 ``[1, 3, 224, 224]`` tensor on the model device."""
        import torch

        array = self.preprocessing.to_array(image)
        return torch.from_numpy(array).unsqueeze(0).to(self.device)

    def forward_tensor(self, tensor: "torch.Tensor") -> tuple["torch.Tensor", "torch.Tensor"]:
        """``(logits [N, 38], unit embeddings [N, 128])`` with autograd preserved."""
        import torch

        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.ndim != 4
            or tensor.shape[1:] != (3, INPUT_SIZE, INPUT_SIZE)
            or tensor.dtype != torch.float32
        ):
            raise ValueError(f"Expected a float32 tensor shaped [N, 3, {INPUT_SIZE}, {INPUT_SIZE}].")
        if self.model.training:
            self.model.eval()
        logits, embedding = self.model.forward_with_embedding(tensor.to(self.device))
        if not (torch.isfinite(logits).all() and torch.isfinite(embedding).all()):
            raise RuntimeError("Model produced non-finite outputs.")
        return logits, embedding

    def scores(self, logits: "torch.Tensor") -> "torch.Tensor":
        """Softmax of ``logits / T`` (``T = 1`` when uncalibrated); see ``score_type``."""
        import torch

        if not isinstance(logits, torch.Tensor) or logits.ndim != 2 or logits.shape[1] != NUM_CLASSES:
            raise ValueError(f"Expected logits shaped [N, {NUM_CLASSES}].")
        return torch.softmax(logits / self.temperature, dim=1)

    def predict(self, image: Image.Image) -> tuple[dict[str, Any], np.ndarray]:
        """One image: ``(prediction dict for reason(), float32 embedding [128])``."""
        import torch

        with torch.no_grad():
            logits, embedding = self.forward_tensor(self.prepare(image))
            scores = self.scores(logits)[0]
        class_id = int(torch.argmax(scores).item())
        prediction = {
            "class_id": class_id,
            "class_name": self.class_names[class_id],
            "score": float(scores[class_id].item()),
            "score_type": self.score_type,
            "model_sha256": self.model_sha256,
        }
        return prediction, embedding[0].detach().cpu().numpy().astype(np.float32)
