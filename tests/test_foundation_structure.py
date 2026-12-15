"""Foundation structure/contract tests for EcoVision A0.

These tests verify the repository scaffold exists and key contract files are
well-formed. They do NOT validate trained models or dataset payloads.
"""

from __future__ import annotations

import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def _read_notebook(rel_path: str) -> dict:
    path = REPO_ROOT / rel_path
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _notebook_text(nb: dict) -> str:
    parts: list[str] = []
    for cell in nb.get("cells", []):
        source = cell.get("source", "")
        if isinstance(source, list):
            parts.append("".join(source))
        else:
            parts.append(str(source))
    return "\n".join(parts).lower()


def _validate_notebook_structure(nb: dict, *, path_label: str) -> None:
    assert nb.get("nbformat") == 4, f"{path_label}: expected nbformat 4"
    cells = nb.get("cells")
    assert isinstance(cells, list) and len(cells) > 0, f"{path_label}: must contain cells"
    cell_types = {c.get("cell_type") for c in cells}
    assert "markdown" in cell_types, f"{path_label}: must contain at least one markdown cell"
    assert "code" in cell_types, f"{path_label}: must contain at least one code cell"


def _validate_notebook_lifecycle(nb: dict, *, path_label: str) -> str:
    """Validate notebook lifecycle status.

    Accepted states:
    - scaffold: clearly marked pending/scaffold and explicitly states no fabricated results.
    - implemented: not a scaffold marker; must contain executed code-cell outputs as
      evidence of real execution.

    This is lifecycle-aware: it does NOT require the word "pending" for completed notebooks.
    """
    _validate_notebook_structure(nb, path_label=path_label)
    text = _notebook_text(nb)
    is_scaffold = ("pending" in text) or ("scaffold" in text)

    if is_scaffold:
        assert (
            "no fabricated" in text
            or "not been executed with real training data" in text
        ), (
            f"{path_label}: scaffold notebook must explicitly state that results are not "
            f"fabricated / not executed with real training data"
        )
        return "scaffold"

    # Implemented/completed notebook: require real execution evidence (outputs).
    code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    executed_cells = [c for c in code_cells if c.get("outputs")]
    assert executed_cells, (
        f"{path_label}: non-scaffold (implemented) notebook must retain executed code-cell "
        f"outputs as evidence of real execution"
    )
    return "implemented"


def test_required_top_level_files_exist():
    required = [
        "README.md",
        "requirements.txt",
        "constraints.txt",
        ".gitignore",
        ".gitattributes",
        ".python-version",
        "data/DATA_SOURCES.md",
        "scripts/check_environment.py",
        "docs/PROJECT_REQUIREMENTS.md",
        "docs/ENGINEERING_PLAN.md",
        "docs/INTERFACE_CONTRACT.md",
        "docs/ACCEPTANCE_CRITERIA.md",
        "docs/ENVIRONMENT.md",
    ]
    missing = [p for p in required if not (REPO_ROOT / p).exists()]
    assert not missing, f"Missing required files: {missing}"


def test_required_directories_exist():
    required = [
        "data/air_quality",
        "data/forest_cover",
        "data/plant_disease",
        "notebooks",
        "src/regression",
        "src/classification",
        "src/images",
        "models/regression",
        "models/classification",
        "models/images",
        "results/regression",
        "results/classification",
        "results/images",
        "tests/regression",
        "tests/classification",
        "tests/images",
        "frontend/pages",
        "frontend/assets",
        "presentation",
        "docs/evidence/A0",
    ]
    missing = [p for p in required if not (REPO_ROOT / p).is_dir()]
    assert not missing, f"Missing required directories: {missing}"


def test_python_version_file():
    content = (REPO_ROOT / ".python-version").read_text(encoding="utf-8").strip()
    assert content.startswith("3.11")


def test_requirements_contains_required_packages():
    text = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    required = [
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "matplotlib",
        "seaborn",
        "pillow",
        "scikit-image",
        "joblib",
        "fastapi",
        "uvicorn",
        "pydantic",
        "python-multipart",
        "httpx",
        "jupyterlab",
        "ipykernel",
        "nbformat",
        "nbconvert",
        "pytest",
        "requests",
        "openpyxl",
        "datasets",
    ]
    missing = [pkg for pkg in required if pkg.lower() not in text]
    assert not missing, f"Missing packages in requirements.txt: {missing}"


def test_notebooks_exist_and_are_valid_json():
    notebooks = [
        "notebooks/01_air_pollution_regression.ipynb",
        "notebooks/02_forest_cover_classification.ipynb",
        "notebooks/03_plant_disease_classification.ipynb",
    ]
    for rel in notebooks:
        path = REPO_ROOT / rel
        assert path.exists(), f"Missing notebook: {rel}"
        nb = _read_notebook(rel)
        _validate_notebook_structure(nb, path_label=rel)


def test_notebooks_have_valid_lifecycle_status():
    """Lifecycle-aware: accepts honest scaffolds OR executed implementation notebooks.

    This generic check must NOT require the word "pending" for completed notebooks.
    Completed implementation notebooks are accepted when they retain real executed
    outputs. Scaffold notebooks are accepted when they are explicitly marked pending
    and state that results are not fabricated.
    """
    notebooks = [
        "notebooks/01_air_pollution_regression.ipynb",
        "notebooks/02_forest_cover_classification.ipynb",
        "notebooks/03_plant_disease_classification.ipynb",
    ]
    for rel in notebooks:
        nb = _read_notebook(rel)
        status = _validate_notebook_lifecycle(nb, path_label=rel)
        assert status in {"scaffold", "implemented"}, (
            f"{rel}: unexpected lifecycle status {status!r}"
        )


def test_lifecycle_validator_accepts_scaffold_notebook():
    scaffold = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {},
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["# A1 Notebook (A0 scaffold - PENDING)\n", "No fabricated results.\n"],
            },
            {
                "cell_type": "code",
                "execution_count": 1,
                "metadata": {},
                "outputs": [{"output_type": "stream", "name": "stdout", "text": ["PENDING\n"]}],
                "source": ["print('PENDING')\n"],
            },
        ],
    }
    assert _validate_notebook_lifecycle(scaffold, path_label="sample-scaffold") == "scaffold"


def test_lifecycle_validator_accepts_implemented_notebook():
    # A structurally valid implementation notebook: no "pending" marker, but has real outputs.
    implemented = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {},
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["# A1 Air Pollution Forecasting\n", "Executed analysis and model results.\n"],
            },
            {
                "cell_type": "code",
                "execution_count": 1,
                "metadata": {},
                "outputs": [{"output_type": "stream", "name": "stdout", "text": ["MAE: 12.3\n"]}],
                "source": ["print('MAE: 12.3')\n"],
            },
        ],
    }
    assert _validate_notebook_lifecycle(implemented, path_label="sample-implemented") == "implemented"


def test_interface_contract_mentions_predict_and_artifacts():
    text = (REPO_ROOT / "docs/INTERFACE_CONTRACT.md").read_text(encoding="utf-8")
    assert "predict(input_data)" in text
    assert "models/<project>/best_model.joblib" in text
    assert "models/<project>/metadata.json" in text
    assert "results/<project>/model_comparison.csv" in text
    assert "results/<project>/data_quality.json" in text
    assert "results/<project>/split_summary.json" in text
    assert "results/<project>/handoff.md" in text


def test_project_requirements_contains_rubric():
    text = (REPO_ROOT / "docs/PROJECT_REQUIREMENTS.md").read_text(encoding="utf-8")
    assert "20" in text
    assert "15 minutes" in text
    assert "December 20-21, 2026" in text
    assert "Five (5)" in text or "five" in text.lower()
    # Key rubric numbers
    assert "0.5" in text
    assert "3.0" in text


def test_data_sources_documents_approved_urls():
    text = (REPO_ROOT / "data/DATA_SOURCES.md").read_text(encoding="utf-8")
    assert "https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data" in text
    assert "https://archive.ics.uci.edu/dataset/31/covertype" in text
    assert "https://huggingface.co/datasets/mohanty/PlantVillage" in text
    assert "420768" in text.replace(",", "")
    assert "581012" in text.replace(",", "")
    assert "54306" in text.replace(",", "")


def test_gitignore_covers_venv_and_env():
    text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert ".venv" in text
    assert ".env" in text
    assert "__pycache__" in text


def test_src_packages_importable():
    import src  # noqa: F401
    import src.regression  # noqa: F401
    import src.classification  # noqa: F401
    import src.images  # noqa: F401


def test_check_environment_script_compiles():
    script = REPO_ROOT / "scripts" / "check_environment.py"
    source = script.read_text(encoding="utf-8")
    compile(source, str(script), "exec")
