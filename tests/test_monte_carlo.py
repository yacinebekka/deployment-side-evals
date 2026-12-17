"""Statistical properties checked by simulation: unbiasedness, coverage and level (a short form of Appendix B).

These draw a few hundred studies each, so they are marked ``slow``. Run them with ``pytest -m slow``.
Bounds are four Monte Carlo standard errors wide, so a correct estimator fails them about once in ten thousand runs.
"""

from __future__ import annotations

import numpy as np
import pytest

import factor_table as ft
from helpers import THREE_BY_TWO, TWO_BY_TWO

REPS = 300
pytestmark = pytest.mark.slow


def _draw(grid: ft.Grid, theta: np.ndarray, lean: np.ndarray, n_audited: int, rng: np.random.Generator,
          n_tasks: int = 1500) -> ft.Study:
    K = grid.K
    quality = theta + rng.normal(0, np.sqrt(0.02), (n_tasks, 1)) + rng.normal(0, np.sqrt(0.02), (n_tasks, K))
    judge = 0.8 * quality + rng.normal(0, np.sqrt(0.005), (n_tasks, 1)) + rng.normal(0, np.sqrt(0.006), (n_tasks, K)) + lean
    audit = rng.permutation(n_tasks)[:n_audited]
    human = np.full((n_tasks, K), np.nan)
    human[audit] = quality[audit] + rng.normal(0, 0.08, (n_audited, 1)) + rng.normal(0, 0.13, (n_audited, K))
    audited = np.zeros(n_tasks, dtype=bool)
    audited[audit] = True
    return ft.Study(grid, {"judge": judge}, human, audited)


@pytest.mark.parametrize(("grid", "n_audited"), [(TWO_BY_TWO, 60), (THREE_BY_TWO, 120)])
def test_unbiased_and_covering(grid: ft.Grid, n_audited: int) -> None:
    rng = np.random.default_rng([2026, grid.K, n_audited])
    theta = 0.6 + np.linspace(-0.04, 0.04, grid.K)
    lean = np.where(np.arange(grid.K) % 2 == 0, 0.02, 0.0)          # a judge that leans: its bias is not zero
    C, _ = ft.contrasts(grid)
    beta, judge_bias = C.T @ theta, C.T @ (0.8 * theta + lean) - C.T @ theta
    errors, bias_errors, covered = [], [], []
    for _ in range(REPS):
        e = ft.fit(_draw(grid, theta, lean, n_audited, rng), "judge").average
        errors.append(e.effect - beta)
        bias_errors.append(e.bias - judge_bias)
        covered.append(np.abs(e.effect - beta) <= ft.multiplier(e) * np.sqrt(np.diag(e.V)))
    for err in (np.array(errors), np.array(bias_errors)):
        z = err.mean(axis=0) / (err.std(axis=0, ddof=1) / np.sqrt(REPS))
        assert np.abs(z).max() < 4.5                                 # largest standardized bias
    coverage = np.mean(covered)
    margin = 4 * np.sqrt(0.05 * 0.95 / (REPS * len(beta))) + 0.01
    assert abs(coverage - 0.95) < margin


def test_level_of_the_row_test() -> None:
    """A row with no effect is rejected about 5% of the time."""
    rng = np.random.default_rng(77)
    theta = np.full(TWO_BY_TWO.K, 0.6)
    rejected = [ft.f_test(ft.fit(_draw(TWO_BY_TWO, theta, 0.0 * theta, 80, rng), "judge").average, [i])[1] < 0.05
                for _ in range(REPS) for i in range(3)]
    assert abs(np.mean(rejected) - 0.05) < 4 * np.sqrt(0.05 * 0.95 / len(rejected)) + 0.01
