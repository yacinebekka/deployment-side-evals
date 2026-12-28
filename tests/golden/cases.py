"""Seeded studies and library calls whose outputs are frozen in ``v0_3_0.json``.

The functions here take the library module as an argument, so the same calls can run against the original
single-file ``factor_table.py`` (to write the reference) and against the current package (to check it).
Only the public API of version 0.3.0 is used.

To regenerate the reference from the original code::

    git show 497bbfd:factor_table.py > /some/empty/dir/factor_table.py
    PYTHONPATH=/some/empty/dir python tests/golden/generate_golden.py
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

SEED = 20261217


def _simulate(
    ft: Any,
    grid: Any,
    n_tasks: int,
    n_audited: int,
    seed: int,
    *,
    pass_fail: float | None = None,
    categories: tuple[str, ...] | None = None,
    judges: int = 1,
) -> Any:
    """A study with a known truth: a configuration effect, a task effect, a judge that leans toward one prompt."""
    rng = np.random.default_rng(seed)
    K = grid.K
    truth = 0.6 + np.linspace(-0.05, 0.05, K)
    quality = truth + rng.normal(0, 0.15, (n_tasks, 1)) + rng.normal(0, 0.15, (n_tasks, K))
    lean = np.where(np.arange(K) % 2 == 0, 0.03, 0.0)
    scores = {}
    for j in range(judges):
        scores["judge" if j == 0 else f"judge {j}"] = (
            0.8 * quality + lean + rng.normal(0, 0.08 + 0.04 * j, (n_tasks, K))
        )
    ratings = quality + rng.normal(0, 0.10, (n_tasks, K))
    if pass_fail is not None:
        ratings = (ratings > np.quantile(ratings, 1 - pass_fail)).astype(float)
        scores = {name: (s > np.quantile(s, 1 - pass_fail)).astype(float) for name, s in scores.items()}
    category = None
    if categories is not None:
        category = np.array(categories)[rng.integers(0, len(categories), n_tasks)]
        audited = np.zeros(n_tasks, dtype=bool)
        for label in categories:
            members = np.flatnonzero(category == label)
            audited[rng.choice(members, n_audited // len(categories), replace=False)] = True
    else:
        audited = np.zeros(n_tasks, dtype=bool)
        audited[rng.choice(n_tasks, n_audited, replace=False)] = True
    human = np.where(audited[:, None], ratings, np.nan)
    return ft.Study(grid, scores, human, audited, category=category)


def studies(ft: Any) -> dict[str, Any]:
    """The studies of the reference, by name."""
    two_by_two = ft.Grid((ft.Factor("model", ("large", "small")), ft.Factor("prompt", ("detailed", "short"))))
    three_two_two = ft.Grid(
        (
            ft.Factor("model", ("small", "medium", "large")),
            ft.Factor("prompt", ("detailed", "short")),
            ft.Factor("retriever", ("bm25", "dense")),
        )
    )
    two_two_two = ft.Grid(
        (
            ft.Factor("model", ("large", "small")),
            ft.Factor("prompt", ("detailed", "short")),
            ft.Factor("retriever", ("bm25", "dense")),
        )
    )
    single_two = ft.Grid((ft.Factor("model", ("large", "small")),))
    single_three = ft.Grid((ft.Factor("prompt", ("a", "b", "c")),))
    three_by_two = ft.Grid(
        (ft.Factor("model", ("small", "medium", "large")), ft.Factor("prompt", ("detailed", "short")))
    )
    return {
        "2x2": _simulate(ft, two_by_two, 400, 60, SEED + 1),
        "3x2x2 two judges": _simulate(ft, three_two_two, 600, 120, SEED + 2, judges=2),
        "3x2x2 categories": _simulate(
            ft, three_two_two, 900, 150, SEED + 3, categories=("finance", "legal", "support")
        ),
        "single factor, 2 levels": _simulate(ft, single_two, 300, 40, SEED + 4),
        "single factor, 3 levels, categories": _simulate(ft, single_three, 500, 80, SEED + 5, categories=("x", "y")),
        "pass/fail 2x2x2": _simulate(ft, two_two_two, 800, 200, SEED + 6, pass_fail=0.6),
        "pilot 3x2": _simulate(ft, three_by_two, 40, 40, SEED + 7),
        "small audit 2x2": _simulate(ft, two_by_two, 200, 4, SEED + 8),
    }


def _plain(value: Any) -> Any:
    """Convert library outputs to JSON-ready values, keeping NaN and infinity."""
    if isinstance(value, pd.DataFrame):
        return {
            "index": [str(i) for i in value.index],
            "columns": [str(c) for c in value.columns],
            "data": [[_plain(v) for v in row] for row in value.itertuples(index=False)],
        }
    if isinstance(value, pd.Series):
        return {"index": [str(i) for i in value.index], "data": [_plain(v) for v in value.to_numpy()]}
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    return value


def _estimate(e: Any) -> dict[str, Any]:
    return {
        "effect": e.effect,
        "V": e.V,
        "judge": e.judge,
        "V_bias": e.V_bias,
        "n_a": e.n_a,
        "n_t": e.n_t,
        "df": e.df,
        "nonzero": int(e.nonzero.sum()),
    }


def study_outputs(ft: Any, study: Any) -> dict[str, Any]:
    """Every public output of the library on one study."""
    out: dict[str, Any] = {}
    grid = study.grid
    fit = ft.fit(study, "judge")
    out["average"] = _estimate(fit.average)
    out["by_category"] = {name: _estimate(e) for name, e in fit.by_category.items()}
    out["factor_table"] = ft.factor_table(fit)
    out["factor_table 0.90"] = ft.factor_table(fit, level=0.90, gate=0.20)
    out["joint_tests"] = ft.joint_tests(fit)
    out["format_table"] = ft.format_table(ft.factor_table(fit))
    everything = list(range(len(fit.average.effect)))
    out["f_test"] = [ft.f_test(fit.average, everything), ft.f_test(fit.average, everything, bias=True)]
    out["multiplier"] = [
        ft.multiplier(fit.average),
        ft.multiplier(fit.average, 0.9, 5),
        ft.multiplier(fit.average, tests="any"),
    ]
    if fit.by_category:
        out["category_table"] = ft.category_table(fit)
    w = np.zeros(grid.K)
    w[0], w[-1] = 1.0, -1.0
    out["planned"] = ft.planned(study, "judge", w)
    out["planned 0.90, 3 tests"] = ft.planned(study, "judge", w, level=0.90, tests=3)
    out["comparison"] = ft.comparison(fit, w)
    out["comparison any"] = ft.comparison(fit, w, tests="any")
    for factor in grid.factors:
        out[f"pairwise {factor.name}"] = ft.pairwise(fit, factor.name)
    if fit.by_category:
        first = sorted(fit.by_category)[0]
        out["planned in category"] = ft.planned(study, "judge", w, category=first)
        out["comparison in category"] = ft.comparison(fit, w, category=first)
        out["pairwise in category"] = ft.pairwise(fit, grid.factors[0].name, category=first)
    if any(len(c) == 1 for c in fit.rows.values()):
        out["plan_inputs"] = ft.plan_inputs(study, "judge")
    out["plan_inputs weights"] = ft.plan_inputs(study, "judge", weights=w)
    for name in study.judge:
        if name != "judge":
            out[f"factor_table {name}"] = ft.factor_table(ft.fit(study, name))
    return out


def planning_outputs(ft: Any) -> dict[str, Any]:
    """The planning formulas over a grid of inputs."""
    out: dict[str, Any] = {}
    for sd in (0.1, 0.3):
        for rho in (0.0, 0.5, 0.9):
            for n_a in (50, 200):
                for n_t in (1000, np.inf):
                    key = f"sd={sd} rho={rho} n_a={n_a} n_t={n_t}"
                    v = ft.variance(sd, rho, n_a, n_t)
                    out[f"variance {key}"] = v
                    out[f"bias_variance {key}"] = ft.bias_variance(sd, rho, 0.2, n_a, n_t)
                    out[f"power {key}"] = [ft.power(0.05, v, n_a), ft.power(0.05, v, n_a, tests=7, level=0.9)]
                    out[f"power_joint {key}"] = [
                        ft.power_joint(0.01, v, 3, n_a),
                        ft.power_joint(0.01, v, 3, n_a, tests=2),
                    ]
            for n_t in (100, 5000, np.inf):
                out[f"audit_size sd={sd} rho={rho} n_t={n_t}"] = [
                    ft.audit_size(0.02, sd, rho, n_t),
                    ft.audit_size(0.02, sd, rho, n_t, power=0.9, tests=7),
                ]
            for ratio in (0.01, 0.1, 0.5):
                out[f"cost_factor rho={rho} ratio={ratio}"] = ft.cost_factor(rho, ratio)
            out[f"budget sd={sd} rho={rho}"] = ft.budget(0.02, sd, rho, cost_audit=8.0, cost_judge=0.08, tests=7)
            out[f"budget expensive judge sd={sd} rho={rho}"] = ft.budget(0.02, sd, rho, cost_audit=8.0, cost_judge=6.0)
    out["audit_size array"] = ft.audit_size(np.array([0.01, 0.02, 0.05]), 0.1, np.array([0.0, 0.5, 0.9]), 5000)
    for n0 in (10, 30, 100):
        out[f"pilot_margin n0={n0}"] = [
            ft.pilot_margin(n0),
            ft.pilot_margin(n0, 0.9),
            ft.pilot_margin(n0, kurtosis=1.0),
            ft.pilot_margin(n0, kurtosis=2.0),
            ft.pilot_margin(n0, 0.9, 6.0),
        ]
    return out


def run_all(ft: Any) -> dict[str, Any]:
    """Everything the reference holds, as JSON-ready values."""
    result = {name: study_outputs(ft, study) for name, study in studies(ft).items()}
    result["planning"] = planning_outputs(ft)
    return _plain(result)
