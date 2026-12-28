"""The library gives the same numbers as version 0.3.0, the code the preprint was written with.

``tests/golden/v0_3_0.json`` holds every public output of the original single-file library on seeded studies
(see ``tests/golden/cases.py``). Any change to the arithmetic that moves a number fails here.

Two tolerances are used, because not every number is computed by this library alone.

* The estimates (corrected effects, their covariances, the judge alone, the planning inputs and the variance
  formulas) are plain arithmetic. They must match to a relative 1e-10 on every supported Python, numpy and pandas.
* Every other output passes through a distribution function of scipy: a quantile or a tail probability of a t,
  F, chi-square or normal distribution. scipy changed these algorithms between versions. Its t quantile alone
  moves by 4e-9 between scipy 1.9 and scipy 1.15, the version the reference was written with, and some outputs
  amplify such a drift (an audit size close to the point where it becomes infinite, about 70 times). These
  outputs must match to a relative 1e-5, which is far tighter than any change to the method would produce and
  looser than the drift of scipy itself.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
from scipy import stats

import factor_table as ft
from golden.cases import run_all

REFERENCE = json.loads((Path(__file__).parent / "golden" / "v0_3_0.json").read_text())["outputs"]
CURRENT = run_all(ft)

Tolerance = tuple[float, float]  # relative, absolute
ARITHMETIC: Tolerance = (1e-10, 1e-13)
THROUGH_SCIPY: Tolerance = (1e-5, 1e-7)

ARITHMETIC_OUTPUTS = ("average", "by_category", "plan_inputs", "variance", "bias_variance", "cost_factor")
"""The outputs of ``cases.py`` that are computed without scipy.stats, recognized by the start of their name."""


def _tolerance(output: str) -> Tolerance:
    return ARITHMETIC if output.startswith(ARITHMETIC_OUTPUTS) else THROUGH_SCIPY


def _differences(expected: Any, actual: Any, where: str, tolerance: Tolerance) -> list[str]:
    """Every place where two JSON-ready values differ by more than the tolerance."""
    if isinstance(expected, dict):
        if set(expected) != set(actual):
            return [f"{where}: keys {sorted(set(expected) ^ set(actual))} differ"]
        return [d for key in expected for d in _differences(expected[key], actual[key], f"{where}/{key}", tolerance)]
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(expected) != len(actual):
            return [f"{where}: length {len(expected)} expected"]
        return [
            d
            for i, (e, a) in enumerate(zip(expected, actual, strict=True))
            for d in _differences(e, a, f"{where}[{i}]", tolerance)
        ]
    if isinstance(expected, float) and isinstance(actual, (int, float)):
        if math.isnan(expected) and math.isnan(actual):
            return []
        relative, absolute = tolerance
        if math.isclose(expected, actual, rel_tol=relative, abs_tol=absolute):
            return []
        return [f"{where}: expected {expected!r}, got {actual!r}"]
    return [] if expected == actual else [f"{where}: expected {expected!r}, got {actual!r}"]


def _differences_from_reference(case: str, current: dict[str, Any]) -> list[str]:
    """The outputs of one case that differ from the reference, each compared with the tolerance of its kind."""
    expected, actual = REFERENCE[case], current[case]
    if set(expected) != set(actual):
        return [f"{case}: outputs {sorted(set(expected) ^ set(actual))} differ"]
    return [
        d
        for output in expected
        for d in _differences(expected[output], actual[output], f"{case}/{output}", _tolerance(output))
    ]


@pytest.mark.parametrize("case", sorted(REFERENCE))
def test_same_numbers_as_version_0_3_0(case: str) -> None:
    differences = _differences_from_reference(case, CURRENT)
    assert not differences, "\n".join(differences[:20])


def test_tolerances_absorb_a_drift_of_scipy_and_nothing_else(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every distribution function of scipy that the library calls drift by 1e-8, twice what scipy 1.9 does.

    The outputs classified as arithmetic must not move at all, which proves they do not depend on scipy.
    The others must stay inside their tolerance, which proves the comparison survives another scipy."""
    drift = 1 - 1e-8
    used = [(stats.t, "ppf"), (stats.t, "sf"), (stats.f, "ppf"), (stats.f, "sf"), (stats.chi2, "ppf"),
            (stats.chi2, "sf"), (stats.norm, "ppf"), (stats.norm, "cdf"), (stats.ncf, "sf")]  # fmt: skip
    for distribution, name in used:
        original = getattr(distribution, name)
        monkeypatch.setattr(distribution, name, lambda *a, _f=original, **k: _f(*a, **k) * drift)

    drifted = run_all(ft)
    for case in REFERENCE:
        differences = _differences_from_reference(case, drifted)
        assert not differences, "\n".join(differences[:20])
        for output in REFERENCE[case]:
            if _tolerance(output) == ARITHMETIC:
                moved = _differences(CURRENT[case][output], drifted[case][output], f"{case}/{output}", (0.0, 0.0))
                assert not moved, f"{case}/{output} depends on scipy.stats"
