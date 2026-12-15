"""Pytest configuration for EcoVision foundation tests.

Ensures the repository root is importable so `src.*` modules can be imported
when running `pytest` from the repository root.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
