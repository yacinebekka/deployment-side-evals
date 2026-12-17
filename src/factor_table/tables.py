"""The Factor Table and the tests read with it (Sections 4.3 to 4.5).

The table has one line per row of the design: each main effect and each interaction. Read it in this order:

1. ``joint_tests``: do the configurations differ at all? If this test does not reject, stop.
2. ``factor_table``: which rows have an effect? Each row has its corrected effect (for a row with one
   contrast), a test adjusted over the rows, what the judge alone would say, the judge's bias, and shares.
3. ``pairwise`` (in ``comparisons``): which levels of a factor differ?
4. ``factor_table`` column ``p_by_cat_adj``: does a row differ by category?
5. ``category_table``: in which categories?

A row with one contrast is reported in score units: the difference between the two halves of the grid that it
opposes, "first level minus second", averaged over the other factors. A row with several contrasts (a factor
with three levels, for example) has a test and a share but no single effect.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .design import rows_of
from .errors import DegenerateVarianceWarning, FactorTableError
from .estimation import Estimate, Fit
from .inference import adjust, f_test, is_invertible, multiplier

__all__ = ["COLUMNS", "FACTOR_TABLE_COLUMNS", "category_table", "factor_table", "joint_tests"]

FACTOR_TABLE_COLUMNS = [
    "contrasts",  # number of contrasts of the row
    "effect",  # corrected effect, score units, for a row with one contrast
    "low",  # its band, adjusted over the rows
    "high",
    "p",  # test of the row
    "p_adj",  # the same, adjusted over the rows
    "judge_alone",  # the effect from the judge's scores alone
    "bias",  # judge alone minus corrected
    "bias_low",  # its ordinary interval
    "bias_high",
    "p_bias",  # test of the judge's bias
    "p_bias_adj",  # the same, adjusted over the rows
    "share",  # the row's part of the differences between configurations, corrected
    "share_judge",  # the same from the judge alone (without categories)
    "share_by_cat",  # how much the row depends on the category (with categories)
    "p_by_cat",  # test that the row is the same in every category
    "p_by_cat_adj",  # the same, adjusted over the rows
    "nonzero",  # audited tasks on which the contrasts of the row are not all zero
]
COLUMNS = FACTOR_TABLE_COLUMNS  # the name used in version 0.3.0


def _warn_if_missing(tests: pd.Series, what: str) -> None:
    """One warning naming the tests that could not be computed."""
    missing = [str(name) for name, p in tests.items() if np.isnan(p)]
    if missing:
        warnings.warn(
            f"{what}: the test could not be computed for {', '.join(missing)} and is NaN. There are no "
            "more audited tasks than contrasts, or a contrast does not vary over the audited tasks "
            "(see the column 'nonzero')",
            DegenerateVarianceWarning,
            stacklevel=3,
        )


def _nonzero(e: Estimate, cols: list[int]) -> int:
    """The number of audited tasks on which these contrasts are not all zero."""
    if e.nonzero is None:
        raise FactorTableError("this Estimate does not record which contrasts are zero. Build it with fit")
    return int(e.nonzero[:, cols].any(axis=1).sum())


def _score_units(K: int) -> float:
    """What converts a unit-length contrast of a row with one contrast into "first level minus second".

    Such a contrast gives ``+1 / sqrt(K)`` to half the configurations and ``-1 / sqrt(K)`` to the other half.
    The difference between the means of the two halves is ``2 / sqrt(K)`` times the contrast."""
    return 2 / np.sqrt(K)


def _line(e: Estimate, cols: list[int], K: int, level: float, tests: int) -> dict[str, Any]:
    """One line of the table, read in a family of ``tests`` tests.

    Every line gets its test and the test of the judge's bias. A line with one contrast also gets the effect
    and the bias in score units, with intervals: the effect's band uses the family's multiplier, the bias keeps
    an ordinary interval (its raw p-value is a warning, its adjusted p-value supports a claim)."""
    line: dict[str, Any] = {"contrasts": len(cols), "nonzero": _nonzero(e, cols)}
    if len(cols) == 1:
        i, units = cols[0], _score_units(K)
        effect, standard_error = e.effect[i], np.sqrt(e.V[i, i])
        bias, bias_standard_error = e.bias[i], np.sqrt(e.V_bias[i, i])
        band, ordinary = multiplier(e, level, tests), multiplier(e, level)
        line.update(
            effect=units * effect,
            low=units * (effect - band * standard_error),
            high=units * (effect + band * standard_error),
            judge_alone=units * e.judge[i],
            bias=units * bias,
            bias_low=units * (bias - ordinary * bias_standard_error),
            bias_high=units * (bias + ordinary * bias_standard_error),
        )
    for name, of_bias in (("p", False), ("p_bias", True)):
        p_value = f_test(e, cols, of_bias)[1]
        line[name], line[name + "_adj"] = p_value, adjust(p_value, tests)
    return line


def _row_sum_of_squares(e: Estimate, cols: list[int]) -> float:
    """Display (5): the squared length of the row's effects, minus what noise alone adds to it, floored at zero."""
    return max(0.0, float((e.effect[cols] ** 2).sum() - np.trace(e.V[np.ix_(cols, cols)])))


def _dependence_on_category(fit: Fit) -> pd.DataFrame:
    """For each row, how much it depends on the category and the test that it is the same in every category.

    ``ss``: the sum of squares of "row by category" (Section 4.4): the weighted squared distance of each
    category's effects from the average, minus what noise alone adds to it. It may be negative.
    ``p``: the test that the effects are equal in all categories (Section 4.5), a chi-square test of the
    distances to their precision-weighted mean, with a small-sample factor. It needs more than ``d + 2``
    audited tasks in every category, where ``d`` is the number of contrasts of the row."""
    parts, average = list(fit.by_category.values()), fit.average
    shares = np.array([e.n_t for e in parts]) / average.n_t
    out = {}
    for row, cols in fit.rows.items():
        block, d = np.ix_(cols, cols), len(cols)
        noise = np.array([np.trace(e.V[block]) for e in parts])
        ss = sum(
            shares[g]
            * (
                ((e.effect[cols] - average.effect[cols]) ** 2).sum()
                - (1 - 2 * shares[g]) * noise[g]
                - shares**2 @ noise
            )
            for g, e in enumerate(parts)
        )
        if any(e.n_a <= d + 2 or not is_invertible(e.V[block]) for e in parts):
            out[row] = {"ss": ss, "p": float("nan")}
            continue
        precisions = [np.linalg.inv(e.V[block]) for e in parts]
        center = np.linalg.solve(
            sum(precisions), sum(P @ e.effect[cols] for P, e in zip(precisions, parts, strict=True))
        )
        statistic = sum(
            (e.n_a - d - 2) / (e.n_a - 1) * (e.effect[cols] - center) @ P @ (e.effect[cols] - center)
            for P, e in zip(precisions, parts, strict=True)
        )
        out[row] = {"ss": ss, "p": float(stats.chi2.sf(statistic, d * (len(parts) - 1)))}
    return pd.DataFrame.from_dict(out, orient="index")


def factor_table(fit: Fit, level: float = 0.95, gate: float = 0.05) -> pd.DataFrame:
    """The Factor Table: one line per row, read as a family over the rows (Sections 4.1 to 4.5).

    Parameters
    ----------
    fit
        The result of ``fit``.
    level
        Confidence level of the intervals.
    gate
        Shares are shown only when the joint test of all the configurations rejects at this level, and are NaN
        otherwise: without evidence that configurations differ, how the difference splits is not meaningful.

    Returns
    -------
    One line per row, with the columns of ``FACTOR_TABLE_COLUMNS`` that apply: ``share_judge`` without
    categories, ``share_by_cat``, ``p_by_cat`` and ``p_by_cat_adj`` with categories.
    """
    e, rows = fit.average, fit.rows
    n_rows = len(rows)
    table = pd.DataFrame.from_dict(
        {row: _line(e, cols, fit.grid.K, level, n_rows) for row, cols in rows.items()}, orient="index"
    )
    _warn_if_missing(table["p"], "factor_table")

    corrected_ss = pd.Series({row: _row_sum_of_squares(e, cols) for row, cols in rows.items()})
    if fit.by_category:
        dependence = _dependence_on_category(fit)
        by_category_ss = dependence["ss"].clip(lower=0)
        total = corrected_ss.sum() + by_category_ss.sum()
        total = total if total > 0 else np.nan
        table["share"] = corrected_ss / total
        table["share_by_cat"] = by_category_ss / total
        table["p_by_cat"] = dependence["p"]
        table["p_by_cat_adj"] = (dependence["p"] * n_rows).clip(upper=1)
    else:
        judge_ss = pd.Series({row: float((e.judge[cols] ** 2).sum()) for row, cols in rows.items()})
        table["share"] = corrected_ss / (corrected_ss.sum() if corrected_ss.sum() > 0 else np.nan)
        table["share_judge"] = judge_ss / (judge_ss.sum() if judge_ss.sum() > 0 else np.nan)

    all_configurations = list(range(len(e.effect)))
    joint_p = f_test(e, all_configurations)[1]
    if not joint_p < gate:  # the configurations are not shown to differ, or the test cannot be computed
        table[[c for c in table if c.startswith("share")]] = np.nan
    return table.reindex(columns=[c for c in FACTOR_TABLE_COLUMNS if c in table])


def joint_tests(fit: Fit) -> pd.DataFrame:
    """Do the configurations differ at all? And each factor as a whole (Section 4.5).

    The first line tests all the contrasts together. Then each factor is tested as a whole: its main effect and
    every interaction it is part of. The factors are read as a family, so ``p_adj`` is adjusted over them.
    ``nonzero`` counts the audited tasks on which the tested contrasts are not all zero."""
    e, factors = fit.average, fit.grid.factors
    members = rows_of(fit.grid)  # row -> positions of its factors
    families = {"all configurations": (list(range(len(e.effect))), 1)}
    for j, factor in enumerate(factors):
        columns = [i for row, cols in fit.rows.items() if j in members[row] for i in cols]
        families[f"factor: {factor.name}"] = (columns, len(factors))
    out = {}
    for name, (columns, tests) in families.items():
        F, p_value = f_test(e, columns)
        out[name] = {
            "contrasts": len(columns),
            "F": F,
            "p": p_value,
            "p_adj": adjust(p_value, tests),
            "nonzero": _nonzero(e, columns),
        }
    table = pd.DataFrame.from_dict(out, orient="index")
    _warn_if_missing(table["p"], "joint_tests")
    return table


def category_table(fit: Fit, level: float = 0.95) -> pd.DataFrame:
    """Every row inside each category, read as a family over the categories of the row (Section 4.5, step 5).

    Only for a fit with categories. Indexed by ``(row, category)``."""
    if not fit.by_category:
        raise FactorTableError("category_table needs a study with categories")
    lines = {
        (row, category): _line(e, cols, fit.grid.K, level, len(fit.by_category))
        for row, cols in fit.rows.items()
        for category, e in fit.by_category.items()
    }
    table = pd.DataFrame.from_dict(lines, orient="index").rename_axis(["row", "category"])
    _warn_if_missing(table["p"], "category_table")
    return table.reindex(columns=[c for c in FACTOR_TABLE_COLUMNS if c in table])
