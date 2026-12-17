"""Small numerical helpers shared by the estimators.

The only subtle point is how to decide that a number is zero. Contrasts are differences of scores, and a
difference that is exactly zero on paper comes out of floating point as something like 1e-17. The library must
treat it as zero: a contrast that is zero on every audited task has no variance, and its test cannot be computed.

Version 0.3.0 compared such numbers with a fixed threshold of 1e-12, which depends on the units of the scores:
multiplied by 1e-7, every score looked like zero. Here a number is zero when it is negligible next to the size of
the numbers it was computed from (``RELATIVE_TOLERANCE`` times that size). Results no longer depend on the units.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]

RELATIVE_TOLERANCE = 1e-10
"""A value is treated as zero when it is below this fraction of the size of the values it was computed from."""


def score_scale(*arrays: npt.ArrayLike) -> float:
    """The size of the scores: the largest absolute value among the finite entries of the arrays."""
    largest = 0.0
    for array in arrays:
        values = np.asarray(array, dtype=float)
        finite = values[np.isfinite(values)]
        if finite.size:
            largest = max(largest, float(np.abs(finite).max()))
    return largest


def snap_to_zero(values: FloatArray, scale: float) -> FloatArray:
    """A copy of ``values`` where every entry that is negligible next to ``scale`` is exactly zero."""
    snapped = np.array(values, dtype=float)
    snapped[np.abs(snapped) <= RELATIVE_TOLERANCE * scale] = 0.0
    return snapped


def covariance(values: FloatArray, scale: float) -> FloatArray:
    """Sample covariance of the columns of ``values`` (one line per task), always as a 2-D matrix.

    Deviations from the mean that are negligible next to ``scale`` count as zero, so a column that is constant
    on paper gets a variance of exactly zero rather than rounding noise."""
    values = np.asarray(values, dtype=float)
    deviations = snap_to_zero(values - values.mean(axis=0), scale)
    return np.atleast_2d(np.cov(deviations, rowvar=False))


def safe_ratio(numerator: FloatArray, denominator: FloatArray, is_zero: npt.NDArray[np.bool_], fallback: float = 0.0) -> FloatArray:
    """``numerator / denominator``, with ``fallback`` wherever ``is_zero`` says the denominator is zero."""
    numerator = np.asarray(numerator, dtype=float)
    out = np.full(np.broadcast(numerator, denominator).shape, fallback, dtype=float)
    return np.divide(numerator, denominator, out=out, where=~np.asarray(is_zero))
