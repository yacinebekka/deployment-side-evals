"""Comparisons between configurations (Sections 4.5 and 4.6).

Any comparison is a vector of weights, one per configuration, summing to zero. For example "configuration A
minus configuration B" puts 1 on A and -1 on B. How the comparison was chosen decides how it is read:

* ``planned``: fixed *before* the audit. It is estimated as a row of its own, with its own slope for the judge,
  so its variance is display (6) of the paper and a plan made for it holds. With several planned comparisons,
  pass their number as ``tests``.
* ``comparison``: read from the table, with the slopes of the rows it involves. ``tests="any"`` covers a
  comparison chosen *after* looking at the ratings, with a wider interval.
* ``pairwise``: the levels of one factor compared two by two, averaged over the other factors.

With ``category``, the comparison is read inside that category.
"""

from __future__ import annotations

import itertools
from collections.abc import Hashable
from typing import Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats

from . import _validation as check
from .estimation import Estimate, Fit, fit_contrasts
from .inference import adjust, multiplier
from .study import Study

__all__ = ["comparison", "pairwise", "planned"]


def _two_sided_p(estimate: float, standard_error: float, df: int) -> float:
    """The p-value of a t test that the comparison is zero. NaN when the standard error is zero."""
    if not standard_error > 0:
        return float("nan")
    return float(2 * stats.t.sf(abs(estimate) / standard_error, df))


def planned(
    study: Study,
    judge: str,
    weights: npt.ArrayLike,
    level: float = 0.95,
    tests: int = 1,
    category: Hashable | None = None,
) -> pd.Series:
    """A comparison fixed before the audit, in the units of its weights (Sections 4.5 and 4.6).

    Returns a Series with
    ``effect``, ``low``, ``high``, ``p``, ``p_adj``: the corrected comparison, its interval in a family of
    ``tests`` planned comparisons, and its test.
    ``judge_alone``: what the judge alone would report.
    ``bias``, ``bias_low``, ``bias_high``: judge alone minus corrected, with an ordinary interval.
    """
    w = check.check_weights(weights, study.grid.K)
    length = np.linalg.norm(w)
    # The estimator works on unit-length contrasts. Estimate the unit vector, then scale back.
    result = fit_contrasts(study, judge, (w / length)[:, None], {"comparison": [0]})
    e: Estimate = result.average if category is None else check.find_category(result.by_category, category)

    estimate, standard_error = length * e.effect[0], length * np.sqrt(e.V[0, 0])
    bias, bias_standard_error = length * e.bias[0], length * np.sqrt(e.V_bias[0, 0])
    band, ordinary = multiplier(e, level, tests), multiplier(e, level)
    p_value = _two_sided_p(estimate, standard_error, e.df)
    return pd.Series(
        {
            "effect": estimate,
            "low": estimate - band * standard_error,
            "high": estimate + band * standard_error,
            "p": p_value,
            "p_adj": adjust(p_value, tests),
            "judge_alone": length * e.judge[0],
            "bias": bias,
            "bias_low": bias - ordinary * bias_standard_error,
            "bias_high": bias + ordinary * bias_standard_error,
        }
    )


def comparison(
    fit: Fit,
    weights: npt.ArrayLike,
    level: float = 0.95,
    tests: int | Literal["any"] = 1,
    category: Hashable | None = None,
) -> pd.Series:
    """A comparison read from the table, in the units of its weights (Section 4.5).

    It is written as a combination of the table's contrasts and uses their estimates. Its interval is valid,
    and its variance can be below or above display (6) when the judge is not equally good on all the rows.
    For a comparison fixed before the audit, prefer ``planned``.

    Returns a Series with ``effect``, ``low``, ``high``, ``p``, ``p_adj`` and ``judge_alone``.
    """
    w = check.check_weights(weights, fit.grid.K)
    e: Estimate = fit.average if category is None else check.find_category(fit.by_category, category)
    in_contrasts = fit.C.T @ w  # the comparison written in the table's contrasts
    estimate = in_contrasts @ e.effect
    standard_error = np.sqrt(in_contrasts @ e.V @ in_contrasts)
    q = multiplier(e, level, tests)
    p_value = _two_sided_p(estimate, standard_error, e.df)
    if tests == "any":
        # Scheffe: the squared t statistic read on the F distribution that covers every comparison.
        d = len(e.effect)
        denominator_df = e.df + 1 - d
        p_adjusted = (
            float(stats.f.sf((estimate / standard_error) ** 2 * denominator_df / (d * e.df), d, denominator_df))
            if standard_error > 0
            else float("nan")
        )
    else:
        p_adjusted = adjust(p_value, tests)
    return pd.Series(
        {
            "effect": estimate,
            "low": estimate - q * standard_error,
            "high": estimate + q * standard_error,
            "p": p_value,
            "p_adj": p_adjusted,
            "judge_alone": in_contrasts @ e.judge,
        }
    )


def pairwise(fit: Fit, factor: str, level: float = 0.95, category: Hashable | None = None) -> pd.DataFrame:
    """The levels of a factor compared two by two, averaged over the other factors.

    This is what a row with several contrasts says. The pairs are read as a family, so the intervals and
    ``p_adj`` are adjusted over the pairs. One line per pair, named ``"first - second"``."""
    level_of = fit.grid.level_of(factor)
    levels = fit.grid.factors[fit.grid.factor_index(factor)].levels

    def mean_of(level_name: str) -> np.ndarray:
        """Weights that average the configurations at this level."""
        at_level = level_of == level_name
        return at_level / at_level.sum()

    pairs = list(itertools.combinations(levels, 2))
    return pd.DataFrame(
        {f"{a} - {b}": comparison(fit, mean_of(a) - mean_of(b), level, len(pairs), category) for a, b in pairs}
    ).T
