"""Helpers shared by the knowledge modules."""

from __future__ import annotations

import hashlib
import json
import re
from numbers import Integral, Real
from typing import Any

_SHA256 = re.compile(r"[0-9a-f]{64}")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def is_sha256(value: object) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def is_one_of(value: object, *allowed: str) -> bool:
    """True for one of the allowed strings. The type is checked first, because comparing a NumPy
    array with a string gives an array, and an empty one counts as false."""
    return isinstance(value, str) and value in allowed


def is_int(value: object) -> bool:
    """True for a Python or NumPy integer. ``bool`` is an ``int`` in Python, but not a count."""
    return isinstance(value, Integral) and not isinstance(value, bool)


def is_between(value: object, low: float, high: float) -> bool:
    """True for a real number in [low, high]. NaN and ``bool`` are never in range."""
    return isinstance(value, Real) and not isinstance(value, bool) and low <= value <= high


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("JSON object repeats a key.")
    return result


def _reject_constant(name: str) -> None:
    raise ValueError(f"JSON contains {name}.")


def parse_json(text: str) -> Any:
    """``json.loads`` that refuses repeated keys, NaN and Infinity instead of accepting them.

    Every problem is a ``ValueError``, also nesting too deep for Python to follow.
    """
    try:
        return json.loads(
            text, object_pairs_hook=_reject_duplicate_keys, parse_constant=_reject_constant
        )
    except RecursionError as exc:
        raise ValueError("JSON is nested too deeply.") from exc
