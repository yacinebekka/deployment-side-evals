"""The library gives the same numbers as version 0.3.0, the code the preprint was written with.

``tests/golden/v0_3_0.json`` holds every public output of the original single-file library on seeded studies
(see ``tests/golden/cases.py``). Any change to the arithmetic that moves a number by more than rounding fails here.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

import factor_table as ft
from golden.cases import run_all

REFERENCE = json.loads((Path(__file__).parent / "golden" / "v0_3_0.json").read_text())["outputs"]
CURRENT = run_all(ft)

RELATIVE, ABSOLUTE = 1e-10, 1e-13


def _differences(expected: Any, actual: Any, where: str) -> list[str]:
    """Every place where two JSON-ready values differ by more than rounding."""
    if isinstance(expected, dict):
        if set(expected) != set(actual):
            return [f"{where}: keys {sorted(set(expected) ^ set(actual))} differ"]
        return [d for key in expected for d in _differences(expected[key], actual[key], f"{where}/{key}")]
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(expected) != len(actual):
            return [f"{where}: length {len(expected)} expected"]
        return [
            d
            for i, (e, a) in enumerate(zip(expected, actual, strict=True))
            for d in _differences(e, a, f"{where}[{i}]")
        ]
    if isinstance(expected, float) and isinstance(actual, (int, float)):
        if math.isnan(expected) and math.isnan(actual):
            return []
        if math.isclose(expected, actual, rel_tol=RELATIVE, abs_tol=ABSOLUTE):
            return []
        return [f"{where}: expected {expected!r}, got {actual!r}"]
    return [] if expected == actual else [f"{where}: expected {expected!r}, got {actual!r}"]


@pytest.mark.parametrize("case", sorted(REFERENCE))
def test_same_numbers_as_version_0_3_0(case: str) -> None:
    differences = _differences(REFERENCE[case], CURRENT[case], case)
    assert not differences, "\n".join(differences[:20])
