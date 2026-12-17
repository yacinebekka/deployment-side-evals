"""Intervals and tests (Section 4.5).

One rule keeps intervals and p-values on the same scale. In a family of ``tests`` tests, an interval uses the
t quantile at level ``1 - 0.05 / tests``, and a p-value is multiplied by ``tests`` (Bonferroni). So an interval
excludes zero exactly when its adjusted p-value is below 0.05.

Tests of several contrasts at once use Hotelling's T-squared statistic, read on an F distribution, which is the
multivariate form of the classical F test of the analysis of variance.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from scipy import stats

from ._numerics import FloatArray
from .errors import AuditMaskError, FactorTableError
from .estimation import Estimate

__all__ = ["adjust", "f_test", "is_invertible", "multiplier"]

MAX_CONDITION_NUMBER = 1e10
"""A covariance whose correlation matrix is worse conditioned than this is treated as singular."""


def _check_level(level: float) -> None:
    if not 0 < level < 1:
        raise FactorTableError(f"level must lie strictly between 0 and 1, got {level}")


def _check_tests(tests: object) -> int:
    if isinstance(tests, bool) or not isinstance(tests, (int, np.integer)) or tests < 1:
        raise FactorTableError(f"tests must be a positive integer or 'any', got {tests!r}")
    return int(tests)


def multiplier(e: Estimate, level: float = 0.95, tests: int | Literal["any"] = 1) -> float:
    """What multiplies a standard error to make an interval, in a family of ``tests`` tests.

    ``tests="any"`` covers every possible comparison of the contrasts at once (Scheffe's method), for a
    comparison chosen after looking at the ratings."""
    _check_level(level)
    if tests == "any":
        d = len(e.effect)
        denominator_df = e.df + 1 - d
        if denominator_df < 1:
            raise AuditMaskError(
                f"tests='any' needs more audited tasks than contrasts ({d}), the audit gives {e.df + 1}"
            )
        return float(np.sqrt(d * e.df / denominator_df * stats.f.ppf(level, d, denominator_df)))
    family = _check_tests(tests)
    return float(stats.t.ppf(1 - (1 - level) / (2 * family), e.df))


def adjust(p_value: float, tests: int) -> float:
    """The Bonferroni-adjusted p-value: ``p * tests``, at most one. NaN stays NaN."""
    return float(np.minimum(1.0, p_value * tests))


def is_invertible(V: FloatArray) -> bool:
    """Can this covariance be inverted? Not when a contrast does not vary over the audited tasks, or repeats another."""
    standard_errors = np.sqrt(np.diag(V))
    if not np.isfinite(V).all() or (standard_errors <= 0).any():
        return False
    correlation = V / np.outer(standard_errors, standard_errors)
    return bool(np.linalg.cond(correlation) < MAX_CONDITION_NUMBER)


def f_test(e: Estimate, cols: Sequence[int], bias: bool = False) -> tuple[float, float]:
    """F statistic and p-value of the hypothesis "these contrasts are all zero" (Section 4.5).

    With ``bias=True`` it tests the judge's bias on these contrasts instead. Returns ``(nan, nan)`` when the test
    cannot be computed: no more audited tasks than contrasts, or a covariance that cannot be inverted."""
    columns = list(cols)
    if not columns:
        raise FactorTableError("f_test needs at least one contrast")
    estimates, covariance = (e.bias, e.V_bias) if bias else (e.effect, e.V)
    b = estimates[columns]
    V = covariance[np.ix_(columns, columns)]
    d, n = len(columns), e.df + 1
    if n <= d or not is_invertible(V):
        return float("nan"), float("nan")
    hotelling = b @ np.linalg.solve(V, b)  # T-squared: the estimates in units of their covariance
    F = (n - d) / (d * (n - 1)) * hotelling
    return float(F), float(stats.f.sf(F, d, n - d))
