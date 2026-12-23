"""Resolved runtime configuration for the neural-knowledge service."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - typing only
    from backend.config import Settings

DEFAULT_ARTIFACT_REL = ("models", "images_neural")
DEFAULT_FACTS_REL = ("knowledge_base", "plant_disease", "facts.json")
SPLIT_MANIFEST_REL = ("results", "images", "split_manifest.csv")
CLASS_MAP_REL = ("models", "images", "metadata.json")


@dataclass(frozen=True)
class NeuralServiceConfig:
    """Everything the service needs; no field is ever echoed to clients."""

    enabled: bool
    artifact_dir: Path
    index_dir: Path | None
    policy_path: Path | None
    facts_path: Path
    split_manifest_path: Path
    class_map_path: Path
    dataset_dir: Path | None
    dataset_browser_enabled: bool
    max_image_pixels: int
    max_upload_bytes: int
    inference_timeout_seconds: float

    @classmethod
    def from_settings(cls, settings: Settings) -> NeuralServiceConfig:
        root = settings.repo_root
        return cls(
            enabled=settings.neural_knowledge_enabled,
            artifact_dir=settings.neural_artifact_dir or root.joinpath(*DEFAULT_ARTIFACT_REL),
            index_dir=settings.neural_index_dir,
            policy_path=settings.neural_policy_path,
            facts_path=settings.neural_facts_path or root.joinpath(*DEFAULT_FACTS_REL),
            split_manifest_path=root.joinpath(*SPLIT_MANIFEST_REL),
            class_map_path=root.joinpath(*CLASS_MAP_REL),
            dataset_dir=settings.local_plant_dataset_dir,
            dataset_browser_enabled=settings.local_dataset_browser_enabled,
            max_image_pixels=settings.max_image_pixels,
            max_upload_bytes=settings.max_image_upload_bytes,
            inference_timeout_seconds=settings.inference_timeout_seconds,
        )
