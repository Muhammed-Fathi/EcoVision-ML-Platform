"""Pytest fixtures for the neural-knowledge service tests (SIMULATED components)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from backend.config import REPO_ROOT, Settings
from backend.main import create_app
from src.neural_knowledge.service.components import LoadedComponents
from tests.neural_knowledge.service.fakes import CaseSet, build_case_set, make_components


@pytest.fixture
def case_set(tmp_path: Path) -> CaseSet:
    return build_case_set(tmp_path)


@pytest.fixture
def components(case_set: CaseSet) -> LoadedComponents:
    return make_components(case_set)


@pytest.fixture
def make_app(tmp_path: Path, case_set: CaseSet):
    """Build a real FastAPI app whose neural service uses injected test doubles."""

    def _build(components: LoadedComponents | None = None, **overrides: Any):
        values: dict[str, Any] = {
            "repo_root": REPO_ROOT,
            "frontend_dist_dir": tmp_path / "no_dist",
            "verify_hashes_on_startup": False,
            "neural_knowledge_enabled": True,
            "local_plant_dataset_dir": case_set.root,
        }
        values.update(overrides)
        settings = Settings(**values)
        app = create_app(settings)
        if components is not None:
            # Keep the app's own wiring; only the component loader is replaced.
            app.state.neural_knowledge_service._loader = lambda _config: components
        return app

    return _build
