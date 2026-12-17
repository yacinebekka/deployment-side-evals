"""Presentation: the Factor Table printed as the paper prints it. No statistics are computed here."""

from __future__ import annotations

import math

import pandas as pd

__all__ = ["format_table"]

MISSING = "n/a"
"""Shown where a number could not be computed (see ``DegenerateVarianceWarning``)."""

SHARE_HEADERS = {"share": "Share, corrected", "share_judge": "Share, judge alone", "share_by_cat": "Share, by category"}


def _signed(value: float) -> str:
    """An effect with its sign and three decimals. Values that round to zero are shown as +0.000."""
    if math.isnan(value):
        return MISSING
    return f"{0.0 if abs(value) < 5e-4 else value:+.3f}"


def _percent(value: float) -> str:
    """A share as a whole percentage, empty when shares are not shown."""
    return "" if math.isnan(value) else f"{100 * value:.0f}%"


def _p_value(value: float) -> str:
    """A p-value as the paper prints it: below 0.001, three decimals below 0.01, two decimals above."""
    if math.isnan(value):
        return f"p = {MISSING}"
    if value < 0.001:
        return "p < 0.001"
    return f"p = {value:.3f}" if value < 0.0095 else f"p = {value:.2f}"


def _with_interval(value: float, low: float, high: float) -> str:
    return f"{_signed(value)} ({_signed(low)} to {_signed(high)})"


def format_table(table: pd.DataFrame) -> pd.DataFrame:
    """The table as the paper prints it, with adjusted p-values for the rows and raw ones for the judge's bias
    of a row with several contrasts. Takes the output of ``factor_table``."""
    out = {}
    for row, r in table.iterrows():
        one_contrast = r["contrasts"] == 1
        line = {
            "Effect, corrected (band)": _with_interval(r["effect"], r["low"], r["high"])
            if one_contrast
            else f"{int(r['contrasts'])} contrasts",
            "Test of the row": _p_value(r["p_adj"]),
            "Judge alone": _signed(r["judge_alone"]) if one_contrast else "",
            "Judge's bias (interval)": _with_interval(r["bias"], r["bias_low"], r["bias_high"])
            if one_contrast
            else _p_value(r["p_bias"]),
        }
        line.update({header: _percent(r[column]) for column, header in SHARE_HEADERS.items() if column in table})
        if "p_by_cat_adj" in table:
            line["Differs by category"] = _p_value(r["p_by_cat_adj"])
        out[row] = line
    return pd.DataFrame.from_dict(out, orient="index")
