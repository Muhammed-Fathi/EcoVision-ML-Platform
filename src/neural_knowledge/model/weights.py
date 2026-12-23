"""Pretrained weight provenance: official source, integrity check, no substitution.

The torchvision download URLs embed the first 8 hex characters of each file's
SHA-256; that prefix is verified (the same check ``torch.hub`` performs) and the
full digest of the file actually used is recorded in run and artifact metadata.
"""

from __future__ import annotations

import io
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .spec import sha256_bytes

LICENSE_NOTE = (
    "torchvision code is BSD-3-Clause. torchvision states that pre-trained models may carry terms derived from "
    "their training data (ImageNet-1k, distributed for non-commercial research/education); the user is "
    "responsible for checking the permitted use."
)


class WeightsUnavailableError(RuntimeError):
    """Pretrained weights could not be obtained or verified."""


@dataclass(frozen=True)
class PretrainedSource:
    architecture: str
    weights_id: str
    url: str
    sha256_prefix: str

    @property
    def filename(self) -> str:
        return self.url.rsplit("/", 1)[-1]


PRETRAINED_SOURCES = {
    "mobilenet_v3_small": PretrainedSource(
        architecture="mobilenet_v3_small",
        weights_id="torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1",
        url="https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth",
        sha256_prefix="047dcff4",
    ),
    "efficientnet_b0": PretrainedSource(
        architecture="efficientnet_b0",
        weights_id="torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1",
        url="https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth",
        sha256_prefix="7f5810bc",
    ),
}


def verify_weight_bytes(data: bytes, source: PretrainedSource) -> str:
    digest = sha256_bytes(data)
    if not digest.startswith(source.sha256_prefix):
        raise WeightsUnavailableError(
            f"{source.filename}: SHA-256 {digest[:16]}... does not start with the upstream prefix "
            f"{source.sha256_prefix}; refusing to use it."
        )
    return digest


def load_pretrained_state_dict(
    weights_dir: Path, source: PretrainedSource
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verified ``state_dict`` (loaded with ``weights_only=True``) and provenance."""
    path = Path(weights_dir) / source.filename
    if not path.is_file():
        raise WeightsUnavailableError(
            f"Pretrained weights not found: {source.filename} is not in the weights directory. "
            f"Run scripts/neural_training/fetch_pretrained_weights.py (source: {source.url})."
        )
    data = path.read_bytes()
    digest = verify_weight_bytes(data, source)
    import torch

    state_dict = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    provenance = {
        "pretrained": True,
        **asdict(source),
        "sha256": digest,
        "size_bytes": len(data),
        "integrity_check": "SHA-256 starts with the digest prefix embedded in the official filename",
        "license_note": LICENSE_NOTE,
    }
    return state_dict, provenance


def random_init_provenance(architecture: str, reason: str) -> dict[str, Any]:
    return {"pretrained": False, "architecture": architecture, "reason": reason}


def download_weights(weights_dir: Path, source: PretrainedSource) -> tuple[Path, str]:
    """Download from the official URL (training time only, never at inference)."""
    from torch.hub import download_url_to_file

    weights_dir = Path(weights_dir)
    weights_dir.mkdir(parents=True, exist_ok=True)
    destination = weights_dir / source.filename
    if not destination.is_file():
        partial = destination.with_suffix(".partial")
        try:
            download_url_to_file(source.url, str(partial), hash_prefix=source.sha256_prefix, progress=False)
            os.replace(partial, destination)
        except Exception as exc:  # network, TLS or hash failure
            partial.unlink(missing_ok=True)
            raise WeightsUnavailableError(f"Could not download {source.url}: {type(exc).__name__}: {exc}") from exc
    return destination, verify_weight_bytes(destination.read_bytes(), source)
