"""The planning formulas of Section 5: identities, agreement with a numerical search, and input checks."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import optimize, stats

import factor_table as ft
from helpers import TWO_BY_TWO


def _target(delta: float, tests: int = 1, power: float = 0.8) -> float:
    return delta**2 / (stats.norm.ppf(1 - 0.05 / (2 * tests)) + stats.norm.ppf(power)) ** 2


def test_variance_is_display_6() -> None:
    assert ft.variance(0.2, 0.0, 100, 1000) == pytest.approx(0.04 / 100)
    assert ft.variance(0.2, 0.6, 100, np.inf) == pytest.approx(0.04 * 0.64 / 100)
    assert ft.variance(0.2, -0.6, 100, 500) == ft.variance(0.2, 0.6, 100, 500)


def test_scalars_in_scalars_out_arrays_in_arrays_out() -> None:
    assert isinstance(ft.audit_size(0.02, 0.1, 0.5), float)
    sizes = ft.audit_size(np.array([0.01, 0.02]), 0.1, 0.5)
    assert isinstance(sizes, np.ndarray) and sizes.shape == (2,)


def test_audit_size_without_a_judge() -> None:
    assert ft.audit_size(0.02, 0.1, 0.0) == pytest.approx(0.01 / _target(0.02))
    assert ft.audit_size(0.02, 0.1, 0.0, tests=7) == pytest.approx(0.01 / _target(0.02, tests=7))


def test_audit_size_is_infinite_when_judged_tasks_cannot_reach_the_target() -> None:
    assert np.isinf(ft.audit_size(0.02, 0.1, 0.9, n_t=10))


def test_audit_size_reaches_the_power_it_was_asked_for() -> None:
    sd, rho, n_t = 0.1, 0.6, 20000
    n_a = float(ft.audit_size(0.01, sd, rho, n_t))  # large, so normal and t quantiles agree
    assert ft.power(0.01, ft.variance(sd, rho, n_a, n_t), n_a) == pytest.approx(0.80, abs=0.005)


def test_budget_is_the_cheapest_design() -> None:
    """Display (8) against a numerical search over the number of audited tasks (Appendix B, check 7)."""
    sd, delta, tests = 0.12, 0.03, 7
    target = _target(delta, tests)
    for rho, cost_audit, cost_judge in ((0.6, 8.0, 0.08), (0.9, 8.0, 0.08), (0.8, 8.0, 0.4)):
        plan = ft.budget(delta, sd, rho, cost_audit, cost_judge, tests=tests)

        def cost(n_a: float, rho: float = rho, cost_audit: float = cost_audit, cost_judge: float = cost_judge) -> float:
            n_t = rho**2 * sd**2 / (target - (1 - rho**2) * sd**2 / n_a)  # judged tasks reaching the target
            return cost_audit * n_a + cost_judge * n_t

        search = optimize.minimize_scalar(cost, bounds=((1 - rho**2) * sd**2 / target * 1.0001, 1e7), method="bounded")
        assert plan["cost"] == pytest.approx(search.fun, rel=1e-3)
        assert ft.variance(sd, rho, plan["n_a"], plan["n_t"]) == pytest.approx(target, rel=1e-9)


def test_budget_ignores_the_sign_of_rho() -> None:
    """Version 0.3.0 returned a negative number of judged tasks for a negative rho."""
    positive, negative = ft.budget(0.02, 0.1, 0.5, 8.0, 0.08), ft.budget(0.02, 0.1, -0.5, 8.0, 0.08)
    np.testing.assert_allclose(negative.to_numpy(), positive.to_numpy())
    assert (negative > 0).all()


def test_budget_without_a_worthwhile_judge_is_the_audit_alone() -> None:
    plan = ft.budget(0.02, 0.1, 0.1, cost_audit=8.0, cost_judge=4.0)
    assert plan["factor"] == 1.0 and plan["n_a"] == plan["n_t"] == plan["n_a_no_judge"]


def test_cost_factor_break_even() -> None:
    """A judge pays for itself exactly when rho > 2 sqrt(c) / (1 + c), c the cost ratio."""
    for ratio in (0.01, 0.1, 0.3):
        break_even = 2 * np.sqrt(ratio) / (1 + ratio)
        assert ft.cost_factor(break_even, ratio) == pytest.approx(1.0)
        assert ft.cost_factor(break_even + 0.01, ratio) < 1 < ft.cost_factor(break_even - 0.01, ratio)


def test_pilot_margin() -> None:
    assert ft.pilot_margin(30) == pytest.approx(1.30, abs=0.005)  # the figure quoted in the README
    assert ft.pilot_margin(30) > ft.pilot_margin(100) > ft.pilot_margin(10_000) > 1
    assert ft.pilot_margin(10**7) == pytest.approx(1.0, abs=1e-3)
    assert ft.pilot_margin(30, kurtosis=2.0) == ft.pilot_margin(30)  # 3 or below changes nothing
    assert ft.pilot_margin(30, kurtosis=6.0) > ft.pilot_margin(30)


def test_power_joint_with_one_contrast_is_close_to_power() -> None:
    v = ft.variance(0.1, 0.5, 200, 2000)
    assert ft.power_joint(0.02**2, v, 1, 200) == pytest.approx(ft.power(0.02, v, 200), abs=0.01)


def test_plan_inputs_recovers_a_known_correlation() -> None:
    """A large pilot where the judge's contrast is the human's plus independent noise of the same size."""
    rng = np.random.default_rng(4)
    n = 20000
    human = rng.normal(0, 1, (n, 1)) + rng.normal(0, 0.1, (n, 4))
    judge = human + rng.normal(0, 0.1, (n, 4))
    s = ft.Study(TWO_BY_TWO, {"judge": judge}, human, np.ones(n, dtype=bool))
    inputs = ft.plan_inputs(s, "judge")
    # In score units a row of the 2 x 2 grid is (h1 + h2 - h3 - h4) / 2, so its sd is 0.1. The judge adds as much
    # independent noise, so rho is 1 / sqrt(2).
    np.testing.assert_allclose(inputs["sd"], 0.1, rtol=0.03)
    np.testing.assert_allclose(inputs["rho"], 1 / np.sqrt(2), atol=0.02)
    np.testing.assert_allclose(inputs["kurtosis"], 3.0, atol=0.15)


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: ft.variance(0.1, 1.2, 100, 1000), "between -1 and 1"),
        (lambda: ft.variance(-0.1, 0.5, 100, 1000), "sd must be zero or positive"),
        (lambda: ft.variance(0.1, 0.5, 0, 1000), "n_a must be positive"),
        (lambda: ft.budget(0.02, 0.1, 1.0, 8.0, 0.08), "strictly between -1 and 1"),
        (lambda: ft.budget(0.02, 0.1, 0.5, 8.0, 0.0), "cost_judge must be positive"),
        (lambda: ft.budget(0.0, 0.1, 0.5, 8.0, 0.08), "delta must be non-zero"),
        (lambda: ft.audit_size(0.02, 0.1, 0.5, power=80), "power must lie strictly between 0 and 1"),
        (lambda: ft.audit_size(0.02, 0.1, 0.5, tests=0), "positive integer"),
        (lambda: ft.power(0.02, 0.001, 1), "n_a must be at least 2"),
        (lambda: ft.power_joint(0.01, 0.001, 3, 3), "exceed the number of contrasts"),
        (lambda: ft.pilot_margin(2), "above 2"),
        (lambda: ft.pilot_margin(30, confidence=1.5), "confidence"),
        (lambda: ft.cost_factor(0.5, -0.1), "cost_ratio"),
    ],
)
def test_planning_inputs_are_checked(call: object, message: str) -> None:
    with pytest.raises(ft.PlanningInputError, match=message):
        call()  # type: ignore[operator]
