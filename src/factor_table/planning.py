"""Planning a study (Section 5): how many tasks to audit, how many to judge, and whether a judge pays for itself.

A plan needs two numbers per effect, which only ratings can give. ``plan_inputs`` measures them on a pilot (a
study where every task is rated) or on a previous audit:

* ``sd``: the standard deviation across tasks of the human contrast. It is a difference *inside* a task, so it
  is much smaller than the standard deviation of the scores.
* ``rho``: the correlation of the judge's contrast with the human one, inside tasks. It is usually well below
  the agreement of the judge with the raters across systems.

The other functions are the formulas of Section 5. With ``n_a`` audited tasks among ``n_t`` judged ones, an
effect is estimated with variance (display (6))::

    variance = sd**2 * ((1 - rho**2) / n_a + rho**2 / n_t)

so the judge turns the share ``rho**2`` of the variance from audited tasks into judged tasks, which are cheaper.
This is the logic of double sampling (Cochran, 1977). An effect, its ``sd`` and the difference to detect are in
the same units: score units for a row with one contrast, the units of the weights for a comparison.

Only ``rho**2`` matters, so a negative ``rho`` works like a positive one: the estimator learns the sign.

The functions accept numbers or numpy arrays and broadcast like numpy.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats

from . import _validation as check
from ._numerics import score_scale, snap_to_zero
from .design import contrasts
from .study import Study

__all__ = [
    "audit_size",
    "bias_variance",
    "budget",
    "cost_factor",
    "pilot_margin",
    "plan_inputs",
    "power",
    "power_joint",
    "variance",
]


def _result(value: Any) -> Any:
    """A plain float for a single number, an array for an array."""
    array = np.asarray(value, dtype=float)
    return np.float64(array) if array.ndim == 0 else array


def plan_inputs(study: Study, judge: str, weights: npt.ArrayLike | None = None) -> pd.DataFrame:
    """What a plan needs, measured on the audited tasks of a pilot or of a previous audit (Section 5.1).

    One line per row with one contrast, in score units, or one line called ``"comparison"`` for the comparison
    given by ``weights``. With categories, everything is measured inside the categories.

    Columns
    -------
    sd
        Standard deviation across tasks of the human contrast.
    rho
        Correlation of the judge's contrast with the human one.
    sd_gap
        Standard deviation of the judge's contrast minus the human one, for the test of the judge's bias.
    residual
        The variance that the judge leaves unexplained: the mean square of the residuals of the human contrast
        regressed on the judge's.
    kurtosis
        Kurtosis of those residuals, 3 for a normal variable. ``pilot_margin`` takes it.
    """
    check.check_judge_name(study.judge, judge)
    if weights is None:
        C, rows = contrasts(study.grid)
        names = [row for row, cols in rows.items() if len(cols) == 1]
        in_score_units = 2 / np.sqrt(study.grid.K) * C[:, [rows[row][0] for row in names]]
    else:
        names = ["comparison"]
        in_score_units = check.check_weights(weights, study.grid.K).reshape(-1, 1)

    audited = study.audited
    scale = score_scale(study.judge[judge][audited], study.human[audited])
    human = study.human[audited] @ in_score_units  # z: one line per audited task
    judged = study.judge[judge][audited] @ in_score_units  # x

    # Center inside each category, so that differences between categories do not count as noise.
    if study.category is None:
        groups = np.zeros(len(human), dtype=int)
    else:
        groups = np.unique(study.category[audited], return_inverse=True)[1]
    for g in np.unique(groups):
        human[groups == g] -= human[groups == g].mean(axis=0)
        judged[groups == g] -= judged[groups == g].mean(axis=0)
    human, judged = snap_to_zero(human, scale), snap_to_zero(judged, scale)
    df = len(human) - len(np.unique(groups))

    sum_zz, sum_xx, sum_zx = (human**2).sum(axis=0), (judged**2).sum(axis=0), (human * judged).sum(axis=0)
    slope = np.divide(sum_zx, sum_xx, out=np.zeros_like(sum_xx), where=sum_xx > 0)
    residuals = snap_to_zero(human - judged * slope, scale)
    second_moment = (residuals**2).mean(axis=0)
    norm = np.sqrt(sum_zz * sum_xx)
    return pd.DataFrame(
        {
            "sd": np.sqrt(sum_zz / df),
            "rho": np.divide(sum_zx, norm, out=np.zeros_like(norm), where=norm > 0),
            "sd_gap": np.sqrt(((judged - human) ** 2).sum(axis=0) / df),
            "residual": (residuals**2).sum(axis=0) / (df - 1),
            "kurtosis": np.divide(
                (residuals**4).mean(axis=0),
                second_moment**2,
                out=np.full_like(second_moment, 3.0),
                where=second_moment > 0,
            ),  # 3, as for a normal variable, when the judge explains everything
        },
        index=names,
    )


def variance(sd: npt.ArrayLike, rho: npt.ArrayLike, n_a: npt.ArrayLike, n_t: npt.ArrayLike) -> Any:
    """Display (6): variance of a corrected effect with ``n_a`` audited tasks among ``n_t`` judged ones.

    ``rho = 0`` is the audit without a judge: ``sd**2 / n_a``."""
    check.check_non_negative("sd", sd)
    check.check_correlation(rho)
    check.check_positive("n_a", n_a)
    check.check_positive("n_t", n_t)
    sd, rho = np.asarray(sd, dtype=float), np.asarray(rho, dtype=float)
    return _result(sd**2 * ((1 - rho**2) / n_a + rho**2 / n_t))


def bias_variance(
    sd: npt.ArrayLike, rho: npt.ArrayLike, sd_gap: npt.ArrayLike, n_a: npt.ArrayLike, n_t: npt.ArrayLike
) -> Any:
    """Variance of the estimate of the judge's bias on an effect (Section 5.2)."""
    check.check_non_negative("sd", sd)
    check.check_non_negative("sd_gap", sd_gap)
    check.check_correlation(rho)
    check.check_positive("n_a", n_a)
    check.check_positive("n_t", n_t)
    sd, rho, sd_gap = (np.asarray(v, dtype=float) for v in (sd, rho, sd_gap))
    unexplained = (1 - rho**2) * sd**2
    return _result(unexplained / n_a + (sd_gap**2 - unexplained) / n_t)


def power(
    delta: npt.ArrayLike, variance: npt.ArrayLike, n_a: npt.ArrayLike, tests: int = 1, level: float = 0.95
) -> Any:
    """Chance that a two-sided test of one effect rejects when the effect is ``delta`` (Section 5.2).

    ``variance`` is the variance of its estimate, from ``variance`` or ``bias_variance``. The critical value is
    the one of the table with ``n_a`` audited tasks: ``tests = 1`` for a planned comparison, the number of rows
    for a row read from the band, the number of pairs for ``pairwise``."""
    check.check_positive("variance", variance)
    check.check_tests(tests)
    check.check_probability("level", level)
    n_a = np.asarray(n_a, dtype=float)
    check._fail_if(n_a < 2, f"n_a must be at least 2, got {n_a}")
    critical = stats.t.ppf(1 - (1 - level) / (2 * tests), n_a - 1)
    shift = np.abs(delta) / np.sqrt(variance)
    return _result(stats.norm.cdf(shift - critical) + stats.norm.cdf(-shift - critical))


def power_joint(
    ss: npt.ArrayLike, variance: npt.ArrayLike, d: int, n_a: npt.ArrayLike, tests: int = 1, level: float = 0.95
) -> Any:
    """Chance that the F test of ``d`` contrasts rejects when their sum of squares is ``ss`` (Section 5.2).

    For a row with several contrasts, a factor as a whole, or all the configurations. ``variance`` is the
    variance of the estimate of each contrast, taken as common to the ``d`` contrasts, with uncorrelated
    estimates."""
    check.check_non_negative("ss", ss)
    check.check_positive("variance", variance)
    check.check_tests(d)
    check.check_tests(tests)
    check.check_probability("level", level)
    n_a = np.asarray(n_a, dtype=float)
    check._fail_if(n_a <= d, f"n_a must exceed the number of contrasts d = {d}, got {n_a}")
    critical = stats.f.ppf(1 - (1 - level) / tests, d, n_a - d)
    return _result(stats.ncf.sf(critical, d, n_a - d, np.asarray(ss) / variance))


def _target_variance(delta: npt.ArrayLike, power: float, tests: int, level: float) -> Any:
    """Display (7): the variance an estimate must reach to detect ``delta`` with this power, normal quantiles."""
    check.check_probability("power", power)
    check.check_probability("level", level)
    check.check_tests(tests)
    critical = stats.norm.ppf(1 - (1 - level) / (2 * tests))
    return np.asarray(delta, dtype=float) ** 2 / (critical + stats.norm.ppf(power)) ** 2


def audit_size(
    delta: npt.ArrayLike,
    sd: npt.ArrayLike,
    rho: npt.ArrayLike,
    n_t: npt.ArrayLike = np.inf,
    power: float = 0.80,
    tests: int = 1,
    level: float = 0.95,
) -> Any:
    """Audited tasks needed to detect ``delta`` with the given power when ``n_t`` tasks are judged.

    Displays (6) and (7), with normal quantiles. Infinite when ``n_t`` judged tasks cannot reach the target
    whatever the audit: judge more tasks. ``rho = 0`` is the audit without a judge."""
    check.check_non_negative("sd", sd)
    check.check_correlation(rho)
    check.check_positive("n_t", n_t)
    target = _target_variance(delta, power, tests, level)
    sd, rho = np.asarray(sd, dtype=float), np.asarray(rho, dtype=float)
    room = target - rho**2 * sd**2 / n_t  # the variance left for the audit, once the judged tasks are paid
    needed = (1 - rho**2) * sd**2 / np.where(room > 0, room, 1.0)
    return _result(np.where(room > 0, needed, np.inf))


def cost_factor(rho: npt.ArrayLike, cost_ratio: npt.ArrayLike) -> Any:
    """Display (9): what a judge multiplies the cost of a study by, at the best split of judged and audited tasks.

    ``cost_ratio`` is the cost of running and judging a task over the cost of auditing it. Below one, the judge
    pays for itself."""
    check.check_correlation(rho)
    check.check_non_negative("cost_ratio", cost_ratio)
    strength = np.abs(np.asarray(rho, dtype=float))
    return _result((np.sqrt(1 - strength**2) + strength * np.sqrt(cost_ratio)) ** 2)


def budget(
    delta: float,
    sd: float,
    rho: float,
    cost_audit: float,
    cost_judge: float,
    power: float = 0.80,
    tests: int = 1,
    level: float = 0.95,
) -> pd.Series:
    """The cheapest study that detects ``delta`` with the given power: display (8).

    Returns a Series with
    ``n_a``, ``n_t``: audited and judged tasks.
    ``cost``: ``cost_audit * n_a + cost_judge * n_t``.
    ``n_a_no_judge``, ``cost_no_judge``: the same target from ratings alone.
    ``factor``: ``cost / cost_no_judge``, display (9).

    When the judge does not pay for itself (factor of display (9) not below one), the plan is the audit alone:
    ``n_t = n_a`` and factor 1."""
    check.check_positive("sd", sd)
    check.check_correlation(rho, below_one=True)
    check.check_positive("cost_audit", cost_audit)
    check.check_positive("cost_judge", cost_judge)
    check._fail_if(delta == 0, "delta must be non-zero")
    target = float(_target_variance(delta, power, tests, level))
    strength = abs(float(rho))
    ratio = cost_judge / cost_audit
    audit_alone = sd**2 / target
    if not cost_factor(strength, ratio) < 1:
        return pd.Series(
            {
                "n_a": audit_alone,
                "n_t": audit_alone,
                "cost": cost_audit * audit_alone,
                "n_a_no_judge": audit_alone,
                "cost_no_judge": cost_audit * audit_alone,
                "factor": 1.0,
            }
        )
    unexplained = np.sqrt(1 - strength**2)
    n_a = audit_alone * unexplained * (unexplained + strength * np.sqrt(ratio))
    n_t = n_a * strength / unexplained / np.sqrt(ratio)
    return pd.Series(
        {
            "n_a": n_a,
            "n_t": n_t,
            "cost": cost_audit * n_a + cost_judge * n_t,
            "n_a_no_judge": audit_alone,
            "cost_no_judge": cost_audit * audit_alone,
            "factor": float(cost_factor(strength, ratio)),
        }
    )


def pilot_margin(n0: int, confidence: float = 0.80, kurtosis: float = 3.0) -> float:
    """What to multiply the residual variance of a pilot of ``n0`` tasks by (Section 5.1).

    A pilot of a few dozen tasks gives a noisy variance, and a plan that takes it at face value misses its power
    about half of the time. With this margin the plan reaches its target power in about ``confidence`` of the
    pilots. Apply it to the column ``residual`` of ``plan_inputs``, or to the audit it gives.

    A variance estimated on task contrasts that are far from normal is noisier than a chi-square says.
    ``kurtosis``, the column of ``plan_inputs``, shrinks the degrees of freedom to ``2 (n0 - 2) / (kurtosis - 1)``.
    At 3 or below nothing changes."""
    check._fail_if(
        isinstance(n0, bool) or not float(n0).is_integer() or n0 <= 2, f"n0 must be a whole number above 2, got {n0!r}"
    )
    check.check_probability("confidence", confidence)
    check._fail_if(not np.isfinite(kurtosis), f"kurtosis must be finite, got {kurtosis}")
    df = (n0 - 2) * min(1.0, 2.0 / (kurtosis - 1)) if kurtosis > 1 else n0 - 2
    return float(df / stats.chi2.ppf(1 - confidence, df))
