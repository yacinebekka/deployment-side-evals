"""Mathematical properties the estimator must have, whatever the data.

Each test states a property of the method and checks it on simulated studies, against an independent computation
where there is one (a paired t test, Hotelling's T-squared, level means of a classical factorial analysis).
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

import factor_table as ft
from helpers import SINGLE_THREE, SINGLE_TWO, THREE_BY_TWO, TWO_BY_TWO, audit_mask, scores, study

TIGHT = {"rtol": 1e-9, "atol": 1e-12}


def _with_judge(base: ft.Study, judge: np.ndarray) -> ft.Study:
    return ft.Study(base.grid, {"judge": judge}, base.human, base.audited, category=base.category)


# ---------------------------------------------------------------------------------------------------------------
# The contrasts
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("grid", [SINGLE_TWO, SINGLE_THREE, TWO_BY_TWO, THREE_BY_TWO])
def test_contrasts_are_orthonormal_and_sum_to_zero(grid: ft.Grid) -> None:
    C, rows = ft.contrasts(grid)
    assert C.shape == (grid.K, grid.K - 1)
    np.testing.assert_allclose(C.T @ C, np.eye(grid.K - 1), atol=1e-12)
    np.testing.assert_allclose(C.sum(axis=0), 0, atol=1e-12)
    assert sorted(i for cols in rows.values() for i in cols) == list(range(grid.K - 1))


def test_rows_have_the_degrees_of_freedom_of_factorial_anova() -> None:
    _, rows = ft.contrasts(THREE_BY_TWO)
    assert {row: len(cols) for row, cols in rows.items()} == {"model": 2, "prompt": 1, "model x prompt": 2}


# ---------------------------------------------------------------------------------------------------------------
# The judge
# ---------------------------------------------------------------------------------------------------------------
def test_a_judge_equal_to_the_human_is_recovered_exactly() -> None:
    """When the judge agrees with the raters on every audited task, the correction is exact: the corrected effect
    is the judge's mean over all tasks and the judge's bias is zero."""
    judge, _ = scores(TWO_BY_TWO, 300)
    audited = audit_mask(300, 60)
    s = ft.Study(TWO_BY_TWO, {"judge": judge}, np.where(audited[:, None], judge, np.nan), audited)
    e = ft.fit(s, "judge").average
    np.testing.assert_allclose(e.effect, e.judge, **TIGHT)
    np.testing.assert_allclose(e.bias, 0, atol=1e-12)
    np.testing.assert_allclose(e.V_bias, 0, atol=1e-15)


@pytest.mark.parametrize("grid", [TWO_BY_TWO, THREE_BY_TWO])
def test_uniform_leniency_changes_nothing(grid: ft.Grid) -> None:
    """A judge that adds the same amount to every score (or to every score of a task) says the same thing."""
    base = study(grid)
    reference = ft.fit(base, "judge").average
    per_task = np.random.default_rng(5).normal(0, 1, (base.n_tasks, 1))
    for shifted in (base.judge["judge"] + 0.37, base.judge["judge"] + per_task):
        e = ft.fit(_with_judge(base, shifted), "judge").average
        np.testing.assert_allclose(e.effect, reference.effect, **TIGHT)
        np.testing.assert_allclose(e.V, reference.V, **TIGHT)
        np.testing.assert_allclose(e.judge, reference.judge, **TIGHT)


def test_the_units_of_the_judge_do_not_matter() -> None:
    """Rescaling the judge's scores rescales the slope inversely: the corrected effects do not move."""
    base = study(THREE_BY_TWO)
    reference = ft.fit(base, "judge").average
    e = ft.fit(_with_judge(base, 10.0 * base.judge["judge"] - 3.0), "judge").average
    np.testing.assert_allclose(e.effect, reference.effect, **TIGHT)
    np.testing.assert_allclose(e.V, reference.V, **TIGHT)


@pytest.mark.parametrize("factor", [1e-7, 1e7])
def test_the_units_of_the_scores_do_not_matter(factor: float) -> None:
    """Multiplying every score and rating by a constant multiplies the effects and leaves the tests unchanged.
    Version 0.3.0 failed this for small units, because of absolute thresholds."""
    base = study(THREE_BY_TWO)
    scaled = ft.Study(base.grid, {"judge": factor * base.judge["judge"]}, factor * base.human, base.audited)
    a, b = ft.fit(base, "judge"), ft.fit(scaled, "judge")
    np.testing.assert_allclose(b.average.effect, factor * a.average.effect, rtol=1e-9)
    columns = ["p", "p_bias", "share", "share_judge"]
    np.testing.assert_allclose(ft.factor_table(b)[columns].to_numpy(float), ft.factor_table(a)[columns].to_numpy(float),
                               rtol=1e-8)


def test_a_correlated_judge_reduces_the_variance() -> None:
    base = study(TWO_BY_TWO, n_tasks=4000, n_audited=300, judge_noise=0.03)
    e = ft.fit(base, "judge").average
    z = base.human[base.audited] @ ft.contrasts(base.grid)[0]
    audit_alone = np.diag(np.cov(z, rowvar=False)) / base.n_audited
    assert (np.diag(e.V) < 0.8 * audit_alone).all()


def test_a_useless_judge_costs_little() -> None:
    """A judge of pure noise gets a slope near zero, and the variance stays near that of the audit alone."""
    base = study(TWO_BY_TWO, n_tasks=2000, n_audited=300)
    noise = np.random.default_rng(9).normal(0, 1, base.judge["judge"].shape)
    e = ft.fit(_with_judge(base, noise), "judge").average
    z = base.human[base.audited] @ ft.contrasts(base.grid)[0]
    audit_alone = np.diag(np.cov(z, rowvar=False)) / base.n_audited
    np.testing.assert_allclose(np.diag(e.V), audit_alone, rtol=0.05)


# ---------------------------------------------------------------------------------------------------------------
# A full audit is the classical analysis
# ---------------------------------------------------------------------------------------------------------------
def _full_audit(grid: ft.Grid, n_tasks: int = 60, seed: int = 0) -> ft.Study:
    judge, human = scores(grid, n_tasks, seed)
    return ft.Study(grid, {"judge": judge}, human, np.ones(n_tasks, dtype=bool))


def test_full_audit_is_the_mean_of_the_ratings_whatever_the_judge() -> None:
    s = _full_audit(THREE_BY_TWO)
    C, _ = ft.contrasts(s.grid)
    e = ft.fit(s, "judge").average
    z = s.human @ C
    np.testing.assert_allclose(e.effect, z.mean(axis=0), **TIGHT)
    np.testing.assert_allclose(e.V, np.cov(z, rowvar=False) / s.n_tasks, **TIGHT)
    other = ft.fit(_with_judge(s, np.random.default_rng(3).normal(size=s.human.shape)), "judge").average
    np.testing.assert_allclose(other.effect, e.effect, **TIGHT)
    np.testing.assert_allclose(other.V, e.V, **TIGHT)


def test_full_audit_main_effects_are_level_mean_differences() -> None:
    """In score units, a two-level row is the classical factorial main effect: mean at the first level minus mean
    at the second, over tasks and the other factors."""
    s = _full_audit(TWO_BY_TWO)
    table = ft.factor_table(ft.fit(s, "judge"))
    model = TWO_BY_TWO.level_of("model")
    expected = s.human[:, model == "large"].mean() - s.human[:, model == "small"].mean()
    assert table.loc["model", "effect"] == pytest.approx(expected, rel=1e-10)


def test_full_audit_two_levels_is_a_paired_t_test() -> None:
    s = _full_audit(SINGLE_TWO, n_tasks=50)
    table = ft.factor_table(ft.fit(s, "judge"))
    reference = stats.ttest_1samp(s.human[:, 0] - s.human[:, 1], 0.0)
    assert table.loc["model", "effect"] == pytest.approx(np.mean(s.human[:, 0] - s.human[:, 1]), rel=1e-10)
    assert table.loc["model", "p"] == pytest.approx(reference.pvalue, rel=1e-8)


def test_full_audit_several_levels_is_hotellings_test() -> None:
    s = _full_audit(SINGLE_THREE, n_tasks=40)
    _, p = ft.f_test(ft.fit(s, "judge").average, [0, 1])
    differences = s.human[:, :2] - s.human[:, [2]]          # level a - c and b - c, an independent basis
    n, d = differences.shape
    mean, cov = differences.mean(axis=0), np.cov(differences, rowvar=False)
    t_squared = n * mean @ np.linalg.solve(cov, mean)
    expected = stats.f.sf((n - d) / (d * (n - 1)) * t_squared, d, n - d)
    assert p == pytest.approx(expected, rel=1e-8)


# ---------------------------------------------------------------------------------------------------------------
# Reading the table
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(6))
def test_band_excludes_zero_exactly_when_the_adjusted_p_value_is_below_005(seed: int) -> None:
    table = ft.factor_table(ft.fit(study(THREE_BY_TWO, seed=seed, n_audited=60), "judge"))
    one = table[table["contrasts"] == 1]
    excludes_zero = (one["low"] > 0) | (one["high"] < 0)
    assert (excludes_zero == (one["p_adj"] < 0.05)).all()


def test_the_order_of_the_levels_does_not_change_the_tests() -> None:
    """Another orthonormal basis of the same rows gives the same tests and shares (from Appendix B)."""
    s = study(THREE_BY_TWO, n_audited=120)
    model, prompt = THREE_BY_TWO.factors
    moved = ft.Grid((ft.Factor("model", tuple(model.levels[i] for i in (2, 0, 1))), prompt))
    columns = [THREE_BY_TWO.configs.index(c) for c in moved.configs]
    other = ft.Study(moved, {"judge": s.judge["judge"][:, columns]}, s.human[:, columns], s.audited)
    a, b = (ft.factor_table(ft.fit(x, "judge"))[["p", "p_bias", "share", "share_judge"]].to_numpy(float) for x in (s, other))
    np.testing.assert_allclose(a, b, atol=1e-9)


def test_one_category_is_the_same_as_no_category() -> None:
    s = study(TWO_BY_TWO)
    labelled = ft.Study(s.grid, s.judge, s.human, s.audited, category=np.full(s.n_tasks, "all"))
    a, b = ft.fit(s, "judge").average, ft.fit(labelled, "judge").average
    np.testing.assert_allclose(b.effect, a.effect, **TIGHT)
    np.testing.assert_allclose(b.V, a.V, **TIGHT)
    assert a.df == b.df


def test_planned_comparison_of_a_row_matches_the_row() -> None:
    """A planned comparison along a two-level row, in score units, has the effect of the row (both learn their
    own slope on the same single column)."""
    s = study(SINGLE_TWO, n_audited=100)
    table = ft.factor_table(ft.fit(s, "judge"))
    planned = ft.planned(s, "judge", np.array([0.5, -0.5]) * 2)
    assert planned["effect"] == pytest.approx(table.loc["model", "effect"], rel=1e-10)
    assert planned["p"] == pytest.approx(table.loc["model", "p"], rel=1e-8)
