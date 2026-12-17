"""Small, degenerate and unusual studies: the library gives an answer or a clear error, never a crash or a wrong number."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import factor_table as ft
from helpers import SINGLE_THREE, SINGLE_TWO, THREE_BY_TWO, TWO_BY_TWO, audit_mask, scores, study


def _study(grid: ft.Grid, judge: np.ndarray, human: np.ndarray, audited: np.ndarray, **kwargs: object) -> ft.Study:
    return ft.Study(grid, {"judge": judge}, np.where(audited[:, None], human, np.nan), audited, **kwargs)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------------------------------------------
# Small audits
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n_audited", [2, 3, 4])
def test_below_five_audited_tasks_the_effect_is_the_audit_mean(n_audited: int) -> None:
    s = study(TWO_BY_TWO, n_tasks=100, n_audited=n_audited)
    e = ft.fit(s, "judge").average
    z = s.human[s.audited] @ ft.contrasts(TWO_BY_TWO)[0]
    np.testing.assert_allclose(e.effect, z.mean(axis=0), rtol=1e-12)


def test_no_more_audited_tasks_than_contrasts_gives_nan_tests_and_a_warning() -> None:
    s = study(THREE_BY_TWO, n_tasks=100, n_audited=2)  # 2 audited tasks: rows of 2 contrasts cannot be tested
    with pytest.warns(ft.DegenerateVarianceWarning, match="model, model x prompt"):
        table = ft.factor_table(ft.fit(s, "judge"))
    assert np.isnan(table.loc["model", "p"])
    assert not np.isnan(table.loc["prompt", "p"])  # one contrast, two tasks: still a test
    assert table[["share", "share_judge"]].isna().all().all()  # the joint test is missing, so no shares
    with pytest.warns(ft.DegenerateVarianceWarning, match="all configurations"):
        ft.joint_tests(ft.fit(study(THREE_BY_TWO, n_tasks=100, n_audited=4), "judge"))


def test_tests_any_needs_more_audited_tasks_than_contrasts() -> None:
    s = study(THREE_BY_TWO, n_tasks=100, n_audited=4)
    with pytest.raises(ft.AuditMaskError, match="tests='any'"):
        ft.comparison(ft.fit(s, "judge"), np.array([1, 0, 0, 0, 0, -1.0]), tests="any")


# ---------------------------------------------------------------------------------------------------------------
# Degenerate variance
# ---------------------------------------------------------------------------------------------------------------
def test_ratings_constant_across_configurations_give_nan_not_noise() -> None:
    """Version 0.3.0 reported p = 0.96 here, from rounding noise."""
    judge, _ = scores(TWO_BY_TWO, 200)
    audited = audit_mask(200, 40)
    constant = np.repeat(np.random.default_rng(0).normal(size=(200, 1)), TWO_BY_TWO.K, axis=1)
    s = _study(TWO_BY_TWO, judge, constant, audited)
    with pytest.warns(ft.DegenerateVarianceWarning):
        table = ft.factor_table(ft.fit(s, "judge"))
    assert table["p"].isna().all()
    assert (table["nonzero"] == 0).all()
    assert (table["effect"] == 0).all()
    formatted = ft.format_table(table)
    assert formatted.loc["model", "Test of the row"] == "p = n/a"


def test_only_the_degenerate_row_is_missing() -> None:
    """Ratings that differ by model only: the prompt and the interaction rows cannot be tested, the model can."""
    judge, _ = scores(TWO_BY_TWO, 200)
    audited = audit_mask(200, 60)
    rng = np.random.default_rng(1)
    by_model = (
        rng.normal(size=(200, 1))
        + np.where(TWO_BY_TWO.level_of("model") == "large", 0.3, 0.0)
        + rng.normal(0, 0.1, (200, 1)) * (TWO_BY_TWO.level_of("model") == "large")
    )
    s = _study(TWO_BY_TWO, judge, by_model, audited)
    with pytest.warns(ft.DegenerateVarianceWarning, match="prompt"):
        table = ft.factor_table(ft.fit(s, "judge"))
    assert table.loc["model", "p"] < 0.001
    assert np.isnan(table.loc["prompt", "p"]) and np.isnan(table.loc["model x prompt", "p"])


def test_judge_explaining_ratings_perfectly_is_not_an_error() -> None:
    """Zero residual variance: the ratings are an exact linear function of the judge."""
    judge, _ = scores(TWO_BY_TWO, 300)
    audited = audit_mask(300, 50)
    s = _study(TWO_BY_TWO, judge, 2.0 * judge + 1.0, audited)
    table = ft.factor_table(ft.fit(s, "judge"))
    assert table["p"].notna().all()


def test_a_constant_judge_falls_back_to_the_audit() -> None:
    _, human = scores(TWO_BY_TWO, 300)
    audited = audit_mask(300, 50)
    s = _study(TWO_BY_TWO, np.full(human.shape, 0.5), human, audited)
    e = ft.fit(s, "judge").average
    z = human[audited] @ ft.contrasts(TWO_BY_TWO)[0]
    np.testing.assert_allclose(e.effect, z.mean(axis=0), rtol=1e-12)
    table = ft.factor_table(ft.fit(s, "judge"))
    assert table["share_judge"].isna().all()  # the judge sees no difference at all


def test_pass_fail_scores_near_the_top_of_the_scale() -> None:
    judge, human = scores(TWO_BY_TWO, 500)
    audited = audit_mask(500, 100)
    s = _study(
        TWO_BY_TWO,
        (judge > np.quantile(judge, 0.03)).astype(float),
        (human > np.quantile(human, 0.03)).astype(float),
        audited,
        scale=(0, 1),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ft.DegenerateVarianceWarning)
        table = ft.factor_table(ft.fit(s, "judge"))
    assert table["nonzero"].between(0, 100).all()


# ---------------------------------------------------------------------------------------------------------------
# Designs
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("grid", [SINGLE_TWO, SINGLE_THREE])
def test_single_factor_designs(grid: ft.Grid) -> None:
    result = ft.fit(study(grid, n_audited=60), "judge")
    table = ft.factor_table(result)
    assert list(table.index) == [grid.factors[0].name]
    joint = ft.joint_tests(result)
    assert joint.loc["all configurations", "p"] == pytest.approx(joint.iloc[1]["p"])
    assert (
        len(ft.pairwise(result, grid.factors[0].name))
        == len(grid.factors[0].levels) * (len(grid.factors[0].levels) - 1) // 2
    )


def test_pilot_with_categories() -> None:
    judge, human = scores(TWO_BY_TWO, 30)
    category = np.array(["a", "b", "c"] * 10)
    s = ft.Study(TWO_BY_TWO, {"judge": judge}, human, np.ones(30, dtype=bool), category=category)
    assert ft.plan_inputs(s, "judge").shape == (3, 5)
    assert set(ft.fit(s, "judge").by_category) == {"a", "b", "c"}


def test_category_labels_that_are_not_strings() -> None:
    """Version 0.3.0 accepted category=1 in planned but not in comparison or pairwise."""
    category = np.where(np.arange(400) % 2 == 0, 1, 2)
    s = study(TWO_BY_TWO, n_audited=120, category=category)
    result = ft.fit(s, "judge")
    w = np.array([1.0, 0, 0, -1.0])
    assert ft.comparison(result, w, category=1)["effect"] == ft.comparison(result, w, category="1")["effect"]
    assert ft.planned(s, "judge", w, category=2)["effect"] == ft.planned(s, "judge", w, category="2")["effect"]
    assert len(ft.pairwise(result, "model", category=1)) == 1
    with pytest.raises(ft.UnknownNameError, match="no category 3"):
        ft.comparison(result, w, category=3)


def test_category_table_needs_categories() -> None:
    with pytest.raises(ft.FactorTableError, match="categories"):
        ft.category_table(ft.fit(study(), "judge"))


def test_comparison_with_zero_weights_is_refused() -> None:
    with pytest.raises(ft.ShapeError, match="all zero"):
        ft.comparison(ft.fit(study(), "judge"), np.zeros(4))
    with pytest.raises(ft.ShapeError, match="sum to zero"):
        ft.planned(study(), "judge", np.array([1.0, 0, 0, 0]))


def test_several_judges_share_a_study() -> None:
    base = study(TWO_BY_TWO)
    noisy = base.judge["judge"] + np.random.default_rng(2).normal(0, 0.3, base.judge["judge"].shape)
    s = ft.Study(TWO_BY_TWO, {"good": base.judge["judge"], "noisy": noisy}, base.human, base.audited)
    good, bad = ft.fit(s, "good").average, ft.fit(s, "noisy").average
    assert (np.diag(good.V) < np.diag(bad.V)).all()
