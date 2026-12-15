"""EcoVision environment and foundation contract check.

Usage:
    python scripts/check_environment.py

Checks:
- Python version is 3.11.x
- Required packages are importable and versions are reported
- Required project contract paths exist

Exit code:
- 0 when all checks pass
- 1 when any check fails
"""

from __future__ import annotations

from pathlib import Path
import importlib
import platform
import sys


REQUIRED_PYTHON = (3, 11)
REQUIRED_PACKAGES = [
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
    "matplotlib",
    "seaborn",
    "PIL",
    "skimage",
    "joblib",
    "fastapi",
    "uvicorn",
    "pydantic",
    "multipart",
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

# Display names for the report (pip package name style where helpful)
DISPLAY_NAME = {
    "sklearn": "scikit-learn",
    "PIL": "Pillow",
    "skimage": "scikit-image",
    "multipart": "python-multipart",
}

REQUIRED_PATHS = [
    "README.md",
    "requirements.txt",
    "constraints.txt",
    ".gitignore",
    ".gitattributes",
    ".python-version",
    "data/air_quality",
    "data/forest_cover",
    "data/plant_disease",
    "data/DATA_SOURCES.md",
    "notebooks/01_air_pollution_regression.ipynb",
    "notebooks/02_forest_cover_classification.ipynb",
    "notebooks/03_plant_disease_classification.ipynb",
    "src/__init__.py",
    "src/regression/__init__.py",
    "src/regression/inference.py",
    "src/classification/__init__.py",
    "src/classification/inference.py",
    "src/images/__init__.py",
    "src/images/inference.py",
    "models/regression",
    "models/classification",
    "models/images",
    "results/regression",
    "results/classification",
    "results/images",
    "scripts/check_environment.py",
    "backend/__init__.py",
    "backend/main.py",
    "backend/config.py",
    "backend/routers",
    "backend/schemas",
    "backend/services",
    "tests/backend",
    "tests/regression",
    "tests/classification",
    "tests/images",
    "frontend/pages",
    "frontend/assets",
    "presentation",
    "docs/PROJECT_REQUIREMENTS.md",
    "docs/ENGINEERING_PLAN.md",
    "docs/INTERFACE_CONTRACT.md",
    "docs/ACCEPTANCE_CRITERIA.md",
    "docs/ENVIRONMENT.md",
    "docs/WEB_ARCHITECTURE.md",
    "docs/API_CONTRACT.md",
    "docs/evidence/A0",
    "docs/evidence/A4/CP01",
]


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def check_python() -> tuple[bool, str]:
    version = sys.version_info
    ok = (version.major, version.minor) == REQUIRED_PYTHON
    detail = (
        f"Python {version.major}.{version.minor}.{version.micro} "
        f"({'OK' if ok else 'EXPECTED 3.11.x'})"
    )
    return ok, detail


def check_package(module_name: str) -> tuple[bool, str]:
    display = DISPLAY_NAME.get(module_name, module_name)
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        return False, f"{display}: IMPORT FAILED ({exc.__class__.__name__}: {exc})"

    version = getattr(module, "__version__", None)
    if version is None:
        # Some packages expose version differently
        if module_name == "PIL":
            try:
                from PIL import Image  # type: ignore

                version = getattr(Image, "__version__", "unknown")
            except Exception:
                version = "unknown"
        else:
            version = "unknown"
    return True, f"{display}: {version}"


def check_paths(root: Path) -> list[tuple[bool, str]]:
    results: list[tuple[bool, str]] = []
    for rel in REQUIRED_PATHS:
        path = root / rel
        exists = path.exists()
        results.append((exists, f"{'OK' if exists else 'MISSING'}  {rel}"))
    return results


def main() -> int:
    root = repo_root()
    failures = 0

    print("=== EcoVision Environment Check ===")
    print(f"Repo root: {root}")
    print(f"Platform: {platform.platform()}")
    print(f"Executable: {sys.executable}")
    print()

    print("[Python]")
    ok, detail = check_python()
    print(f"  {'PASS' if ok else 'FAIL'}  {detail}")
    if not ok:
        failures += 1
    print()

    print("[Packages]")
    for pkg in REQUIRED_PACKAGES:
        ok, detail = check_package(pkg)
        print(f"  {'PASS' if ok else 'FAIL'}  {detail}")
        if not ok:
            failures += 1
    print()

    print("[Contract Paths]")
    for ok, detail in check_paths(root):
        print(f"  {'PASS' if ok else 'FAIL'}  {detail}")
        if not ok:
            failures += 1
    print()

    total = 1 + len(REQUIRED_PACKAGES) + len(REQUIRED_PATHS)
    passed = total - failures
    print(f"Summary: {passed}/{total} checks passed, {failures} failed.")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
