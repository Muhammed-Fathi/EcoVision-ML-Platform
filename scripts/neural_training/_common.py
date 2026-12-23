"""Shared helpers for the CP01 command-line scripts (no PyTorch at import)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

STAGING_ENV = "ECOVISION_NEURAL_STAGING_DIR"
DEFAULT_WEIGHTS_DIR = REPO_ROOT / ".cache" / "neural_weights"
RESULTS_DIR = REPO_ROOT / "results" / "images_neural" / "training"
ARTIFACT_DIR = REPO_ROOT / "models" / "images_neural"


def staging_dir(explicit: str | None = None) -> Path:
    """Local staging area for runs, unapproved artifacts and case indexes."""
    value = explicit or os.getenv(STAGING_ENV, "").strip()
    return Path(value).expanduser() if value else REPO_ROOT / ".cache" / "a6_staging"


def add_data_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--data-root",
        help="Folder containing raw/color (or raw/color itself). Default: "
        "$ECOVISION_LOCAL_PLANT_DATASET_DIR, then the repo-local caches.",
    )


def add_runtime_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda", "auto"))
    parser.add_argument("--threads", type=int, help="torch CPU threads (default: PyTorch's choice)")


def set_threads(threads: int | None) -> None:
    if threads:
        import torch

        torch.set_num_threads(threads)


def load_data(data_root: str | None) -> tuple[tuple[str, ...], list, dict, dict[str, Any], Path]:
    """Verified ``(class_names, split_rows, inventory, report, color_root)``."""
    from src.neural_knowledge.model.data import resolve_color_root, verify_contract_data
    from src.neural_knowledge.model.spec import load_canonical_class_names

    class_names = load_canonical_class_names()
    rows, inventory, report = verify_contract_data(class_names)
    return class_names, rows, inventory, report, resolve_color_root(data_root)


def display_path(path: Path) -> str:
    """Repo-relative path for logs/evidence; external locations are not disclosed."""
    try:
        return Path(path).resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return "<external path>"
