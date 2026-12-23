"""PyTorch datasets and training-only augmentation."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Callable, Mapping, Sequence

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import v2

from .data import DataVerificationError, SplitRow, image_path
from .preprocessing import PreprocessSpec
from .spec import sha256_bytes


def build_train_augmentation(spec: PreprocessSpec) -> Callable[[Image.Image], Image.Image]:
    """Random geometric/photometric augmentation on the RGB image (train only).

    Leaves have no canonical orientation, so flips and rotations are label
    preserving. Hue jitter is deliberately tiny because colour is a disease cue.
    """
    fill = tuple(int(round(channel * 255)) for channel in spec.mean)
    return v2.Compose(
        [
            v2.RandomResizedCrop(
                size=(spec.input_size, spec.input_size),
                scale=(0.6, 1.0),
                ratio=(3 / 4, 4 / 3),
                interpolation=InterpolationMode.BILINEAR,
                antialias=True,
            ),
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomVerticalFlip(p=0.5),
            v2.RandomApply([v2.RandomRotation(30, interpolation=InterpolationMode.BILINEAR, fill=fill)], p=0.5),
            v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
        ]
    )


class PlantImageDataset(Dataset):
    """``(tensor[3,224,224], class_id, index)`` for already-selected split rows."""

    def __init__(
        self,
        rows: Sequence[SplitRow],
        color_root: Path,
        spec: PreprocessSpec,
        augment: Callable[[Image.Image], Image.Image] | None = None,
    ):
        if any(row.split == "test" for row in rows):
            raise PermissionError("Test rows must never reach a dataset (sealed partition).")
        self.rows = list(rows)
        self.color_root = Path(color_root)
        self.spec = spec
        self.augment = augment

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        row = self.rows[index]
        with Image.open(image_path(self.color_root, row.relative_path)) as handle:
            if self.augment is None:
                view = self.spec.view(handle)
            else:
                view = self.augment(self.spec.load_rgb(handle))
        return torch.from_numpy(self.spec.normalize(view)), row.class_id, index


class VerifiedImageDataset(Dataset):
    """``(tensor, index)`` where every file's bytes must match the inventory SHA-256.

    Used for artifact export (case index, validation outputs) so that recorded
    ``image_sha256`` values are proven, not copied.
    """

    def __init__(
        self,
        rows: Sequence[SplitRow],
        color_root: Path,
        spec: PreprocessSpec,
        inventory: Mapping[str, tuple[int, str]],
    ):
        if any(row.split == "test" for row in rows):
            raise PermissionError("Test rows must never reach a dataset (sealed partition).")
        self.rows = list(rows)
        self.color_root = Path(color_root)
        self.spec = spec
        self.expected = {row.relative_path: inventory[row.relative_path][1] for row in self.rows}

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        relative_path = self.rows[index].relative_path
        data = image_path(self.color_root, relative_path).read_bytes()
        if sha256_bytes(data) != self.expected[relative_path]:
            raise DataVerificationError(f"Image bytes differ from the approved inventory: {relative_path}")
        with Image.open(io.BytesIO(data)) as handle:
            array = self.spec.to_array(handle)
        return torch.from_numpy(array), index
