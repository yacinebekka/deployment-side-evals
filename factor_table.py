"""The Factor Table: which factor of a compound LLM system matters, from a judge and a human audit.

A study is a grid of configurations run on the same tasks, a judge's score on every output, and human ratings on
an audited sample of the tasks. This module turns it into the Factor Table of the paper "Which Factor of a
Compound LLM System Matters? Deployment-Side Evals with a Judge and a Human Audit": one line per main effect and
interaction, with the corrected effect, the judge alone, the judge's bias, shares, and tests.

    import factor_table as ft

    grid = ft.Grid((ft.Factor("model", ("large", "small")), ft.Factor("prompt", ("detailed", "short"))))
    study = ft.Study(grid, {"judge": judge_scores}, human_ratings, audited)       # arrays with one line per task
    result = ft.fit(study, "judge")
    ft.joint_tests(result)                    # step 1: do the configurations differ at all?
    ft.format_table(ft.factor_table(result))  # step 2: the table, as the paper prints it

| Step                    | Function                                   | Paper              |
| ----------------------- | ------------------------------------------ | ------------------ |
| Describe the study      | Factor, Grid, Study                        | Section 3.1        |
| Contrasts of the grid   | contrasts                                  | Section 3.2        |
| Estimate                | fit                                        | Sections 4.1 - 4.4 |
| The table               | joint_tests, factor_table, format_table    | Sections 4.3, 4.5  |
| Inside each category    | category_table                             | Sections 4.4, 4.5  |
| Comparisons             | planned, pairwise, comparison              | Sections 4.5, 4.6  |
| Plan a study            | plan_inputs, variance, power, audit_size,  | Section 5          |
|                         | budget, cost_factor, pilot_margin          |                    |

Reading order (Section 4.5). Every p-value has an adjusted twin, p_adj, over the family it is read in, and the
intervals are on the same scale: an interval excludes zero exactly when p_adj is below 0.05.

| Step | Question                                | Where                                   | Family                       |
| ---- | --------------------------------------- | --------------------------------------- | ---------------------------- |
| 1    | Do the configurations differ at all?    | joint_tests                             | one test                     |
| 2    | Which rows have an effect?              | factor_table: effect, low, high, p_adj  | the rows                     |
| 3    | Which levels of a factor differ?        | pairwise                                | the pairs of that factor     |
| 4    | Does a row differ by category?          | factor_table: p_by_cat_adj              | the rows                     |
| 5    | In which categories?                    | category_table                          | the categories of that row   |
| 6    | Which levels differ inside a category?  | pairwise(..., category=)                | the pairs of that factor     |

Outside this order: each factor as a whole (joint_tests), a comparison planned before the audit (planned) or chosen
after looking at the ratings (comparison), and the judge's bias, whose raw p-value is a warning and whose adjusted
p-value supports a claim.

Conventions. Scores are arrays with one line per task and one column per configuration, in the order of
Grid.configs (the first factor varies slowest). A row with one contrast is reported in score units, first level
minus second level. Requires numpy, pandas and scipy.

When a test cannot be computed, its p-value is NaN and the shares are not shown: no more audited tasks than contrasts,
or a contrast that does not vary over the audited tasks, as happens with pass/fail scores near the end of the scale.
The column `nonzero` counts the audited tasks on which the contrasts of a test are not all zero. A joint test needs
about ten of them per contrast to keep its level with pass/fail scores (Section 7.1).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

__version__ = "0.3.0"
__all__ = ["Factor", "Grid", "Study", "contrasts", "Estimate", "Fit", "fit", "multiplier", "f_test", "factor_table",
           "joint_tests", "category_table", "format_table", "planned", "comparison", "pairwise",
           "plan_inputs", "variance", "bias_variance", "power", "power_joint", "audit_size", "budget", "cost_factor", "pilot_margin"]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


# ---------------------------------------------------------------------------------------------------------------
# 1. The study (Section 3.1)
# ---------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Factor:
    """One component of the system that is varied, with its candidate versions."""
    name: str
    levels: tuple[str, ...]


@dataclass(frozen=True)
class Grid:
    """The factors that vary. A configuration is one level of each factor."""
    factors: tuple[Factor, ...]

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(len(f.levels) for f in self.factors)

    @property
    def configs(self) -> list[tuple[str, ...]]:
        """All configurations, the first factor varying slowest."""
        return list(itertools.product(*(f.levels for f in self.factors)))

    @property
    def K(self) -> int:
        return len(self.configs)


@dataclass
class Study:
    """The scores of a study. Lines are tasks; columns are configurations, in the order of grid.configs."""
    grid: Grid
    judge: dict[str, np.ndarray]                 # judge name -> (n_t, K) scores on every sampled task
    human: np.ndarray                            # (n_t, K) ratings, NaN on tasks outside the audit
    audited: np.ndarray                          # (n_t,) bool: is the task in the audit
    category: np.ndarray | None = None           # (n_t,) category of each task
    scale: tuple[float, float] | None = None     # lowest and highest possible score, if every score is to be checked against them

    def __post_init__(self):
        n_t, K = self.human.shape
        _require(K == self.grid.K, "human needs one column per configuration")
        _require(self.audited.shape == (n_t,) and self.audited.dtype == bool, "audited needs one boolean per task")
        _require(all(f.shape == (n_t, K) and not np.isnan(f).any() for f in self.judge.values()),
                 "a judge needs a score on every task and configuration")
        _require(not np.isnan(self.human[self.audited]).any(), "an audited task must be rated on the full grid")
        _require(bool(np.isnan(self.human[~self.audited]).all()), "a task outside the audit has a rating")
        _require(self.audited.sum() >= 2, "the audit needs at least two tasks")       # all the tasks may be rated, as in a pilot
        _require(self.category is None or np.shape(self.category) == (n_t,), "category needs one value per task")
        if self.scale is not None:
            low, high = self.scale
            inside = lambda a: bool(((a >= low) & (a <= high)).all())
            _require(inside(self.human[self.audited]) and all(inside(f) for f in self.judge.values()), "a score is outside the scale")

    def __repr__(self) -> str:
        grid = " x ".join(f"{f.name}({len(f.levels)})" for f in self.grid.factors)
        return f"Study({grid}; {len(self.human)} tasks, {self.audited.sum()} audited; judges: {', '.join(self.judge)})"


# ---------------------------------------------------------------------------------------------------------------
# 2. Contrasts (Section 3.2)
#
# A row of the table is a main effect or an interaction. It is described by one contrast per degree of freedom: a
# vector of K weights that sum to zero. For a factor with two levels the contrast is "first level minus second".
# ---------------------------------------------------------------------------------------------------------------
def _helmert(L: int) -> np.ndarray:
    """(L, L - 1): orthonormal columns that each sum to zero. For L = 2: (1, -1) / sqrt(2)."""
    H = np.zeros((L, L - 1))
    for i in range(1, L):
        H[:i, i - 1], H[i, i - 1] = 1.0, -i
        H[:, i - 1] /= np.sqrt(i * (i + 1))
    return H


def contrasts(grid: Grid) -> tuple[np.ndarray, dict[str, list[int]]]:
    """C: (K, K - 1), one orthonormal column per contrast. rows: name of a row -> its columns in C."""
    blocks, rows, start = [], {}, 0
    p = len(grid.factors)
    for size in range(1, p + 1):                              # main effects first, then interactions
        for S in itertools.combinations(range(p), size):      # S: the factors of this row
            M = np.ones((1, 1))
            for j, L in enumerate(grid.shape):                # "differences" on the factors of S, "average" on the others
                M = np.kron(M, _helmert(L) if j in S else np.ones((L, 1)) / np.sqrt(L))
            rows[" x ".join(grid.factors[j].name for j in S)] = list(range(start, start + M.shape[1]))
            start += M.shape[1]
            blocks.append(M)
    return np.hstack(blocks), rows


# ---------------------------------------------------------------------------------------------------------------
# 3. Estimation (Sections 4.1, 4.2 and 4.4)
#
# fit reduces every task to its contrast values, then applies display (2) of the paper: the audit's mean, corrected
# by what the judge says the audit missed, with a weight learned on the other audited tasks. With categories the
# same is done inside each category, and the average weights the categories by their share of the tasks.
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class Estimate:
    """Estimates of the K - 1 contrasts over a set of tasks, on the unit-norm scale of the contrasts."""
    effect: np.ndarray      # corrected effects, display (2)
    V: np.ndarray           # their covariance, Fact 1
    judge: np.ndarray       # the judge alone
    V_bias: np.ndarray      # covariance of the judge's bias
    n_a: int                # audited tasks
    n_t: int                # sampled tasks
    df: int                 # degrees of freedom of the t and F references
    nonzero: np.ndarray | None = None     # (audited tasks, contrasts) bool: is the human contrast of the task not zero

    @property
    def bias(self) -> np.ndarray:
        """Judge alone minus corrected (Section 4.2)."""
        return self.judge - self.effect


@dataclass
class Fit:
    """What fit returns: the estimates over all the tasks and, with categories, inside each category."""
    grid: Grid
    C: np.ndarray                       # (K, K - 1) contrasts
    rows: dict[str, list[int]]          # row of the table -> its columns in C
    average: Estimate                   # over all sampled tasks
    by_category: dict[str, Estimate]    # inside each category; empty without categories


def _cov(a: np.ndarray) -> np.ndarray:
    return np.atleast_2d(np.cov(a, rowvar=False))


def _weights(xa: list, z: list, rows: dict) -> list:
    """Leave-one-out weights of display (2), one (n, d) array per category.

    For an audited task: the slope of the human contrast on the judge's among the other audited tasks, centred
    within categories. A row of the table has one weight, shared by its columns. Zero with fewer than five audited tasks."""
    lam = [np.zeros(v.shape) for v in z]
    if sum(len(v) for v in z) < 5:
        return lam
    for cols in rows.values():
        full, loo = [], []                                    # centred sums of products and of squares, per category
        for X, Z in ((a[:, cols], b[:, cols]) for a, b in zip(xa, z)):
            n, Sx, Sz, Sxz, Sxx = len(X), X.sum(0), Z.sum(0), (X * Z).sum(), (X * X).sum()
            full.append((Sxz - Sx @ Sz / n, Sxx - Sx @ Sx / n))
            loo.append((Sxz - (X * Z).sum(1) - ((Sx - X) * (Sz - Z)).sum(1) / (n - 1),       # the same without task t
                        Sxx - (X * X).sum(1) - ((Sx - X) ** 2).sum(1) / (n - 1)))
        for g in range(len(z)):                               # all categories, with task t left out of its own
            num = sum(f[0] for f in full) - full[g][0] + loo[g][0]
            den = sum(f[1] for f in full) - full[g][1] + loo[g][1]
            lam[g][:, cols] = np.divide(num, den, out=np.zeros_like(num), where=den > 1e-12)[:, None]
    return lam


def fit(study: Study, judge: str) -> Fit:
    """Corrected effects, judge alone and judge's bias of every contrast (Sections 4.1, 4.2 and 4.4).

    Without categories, the audit is taken as a simple random sample of the tasks.
    With categories, it is taken as drawn at random inside each category."""
    return _fit(study, judge, *contrasts(study.grid))


def _fit(study: Study, judge: str, C: np.ndarray, rows: dict[str, list[int]]) -> Fit:
    """The estimator on any set of contrasts: those of the grid for the table, one column for a planned comparison."""
    x = study.judge[judge] @ C                                # (n_t, K - 1): one line per task
    n_t = len(x)
    labels = np.unique(study.category) if study.category is not None else [None]
    masks = [np.ones(n_t, dtype=bool) if lab is None else study.category == lab for lab in labels]
    xa = [x[m & study.audited] for m in masks]
    z = [study.human[m & study.audited] @ C for m in masks]
    _require(all(len(v) >= 2 for v in z), "each category needs at least two audited tasks")
    parts = []
    for m, xg, zg, lam in zip(masks, xa, z, _weights(xa, z, rows)):
        N, n = int(m.sum()), len(zg)
        rest = x[m & ~study.audited]
        x_rest = rest.mean(0) if len(rest) else xg.mean(0)
        effect = (zg + (1 - n / N) * lam * (x_rest - xg)).mean(0)              # display (2)
        eta = (zg - zg.mean(0)) - lam * (xg - xg.mean(0))                      # what the judge leaves unexplained
        tail = (1 - n / N) * _cov(eta) / n
        parts.append(Estimate(effect, _cov(zg) / N + tail, x[m].mean(0), _cov(xg - zg) / N + tail, n, N, n - 1, np.abs(zg) > 1e-12))

    p = np.array([e.n_t for e in parts]) / n_t                # share of each category among the sampled tasks

    def pooled(values, covs):
        """Mean over the categories and its covariance (Section 4.4). With one category, the category itself."""
        values = np.array(values)
        mean = p @ values
        dev = values - mean
        return mean, np.einsum("g,gij->ij", p ** 2, np.array(covs)) + (dev.T * p) @ dev / n_t

    effect, V = pooled([e.effect for e in parts], [e.V for e in parts])
    _, V_bias = pooled([e.bias for e in parts], [e.V_bias for e in parts])
    n_a = sum(e.n_a for e in parts)
    average = Estimate(effect, V, x.mean(0), V_bias, n_a, n_t, n_a - len(parts), np.vstack([e.nonzero for e in parts]))
    by_category = dict(zip(map(str, labels), parts)) if study.category is not None else {}
    return Fit(study.grid, C, rows, average, by_category)


# ---------------------------------------------------------------------------------------------------------------
# 4. Intervals and tests (Section 4.5)
#
# One rule keeps intervals and p-values on the same scale (Bonferroni). In a family of `tests` tests, an interval
# uses the t quantile at level 1 - 0.05 / tests, and a p-value is multiplied by `tests`.
# ---------------------------------------------------------------------------------------------------------------
def multiplier(e: Estimate, level: float = 0.95, tests: int | str = 1) -> float:
    """What multiplies a standard error to make an interval, in a family of `tests` tests.
    tests="any" covers every possible comparison at once, for one chosen after looking at the ratings."""
    if tests == "any":
        d = len(e.effect)
        return float(np.sqrt(d * e.df / (e.df + 1 - d) * stats.f.ppf(level, d, e.df + 1 - d)))
    return float(stats.t.ppf(1 - (1 - level) / (2 * tests), e.df))


def _invertible(V: np.ndarray) -> bool:
    """Can this covariance be inverted? Not when a contrast does not vary over the audited tasks, or repeats another."""
    s = np.sqrt(np.diag(V))
    if not np.isfinite(V).all() or (s <= 0).any():
        return False
    return bool(np.linalg.cond(V / np.outer(s, s)) < 1e10)


def f_test(e: Estimate, cols: list[int], bias: bool = False) -> tuple[float, float]:
    """F statistic and p-value of "these contrasts are all zero" (Section 4.5); bias=True tests the judge's bias.
    (nan, nan) when the test cannot be computed: no more audited tasks than contrasts, or a covariance that cannot be inverted."""
    b, V = (e.bias, e.V_bias) if bias else (e.effect, e.V)
    b, V, d, n = b[cols], V[np.ix_(cols, cols)], len(cols), e.df + 1
    if n <= d or not _invertible(V):
        return float("nan"), float("nan")
    F = (n - d) / (d * (n - 1)) * b @ np.linalg.solve(V, b)
    return float(F), float(stats.f.sf(F, d, n - d))


# ---------------------------------------------------------------------------------------------------------------
# 5. The table (Sections 4.3 to 4.5)
#
# Rows with one contrast are given in score units: the difference between the two halves of the grid that the
# contrast opposes. Rows with several contrasts have a test and a share; pairwise compares their levels.
# ---------------------------------------------------------------------------------------------------------------
COLUMNS = ["contrasts", "effect", "low", "high", "p", "p_adj", "judge_alone", "bias", "bias_low", "bias_high", "p_bias", "p_bias_adj",
           "share", "share_judge", "share_by_cat", "p_by_cat", "p_by_cat_adj", "nonzero"]


def _line(e: Estimate, cols: list[int], K: int, level: float, tests: int) -> dict:
    """One row of the table from a set of estimates, read in a family of `tests` tests: its test, the test of the
    judge's bias and, with one contrast, the effect and the bias in score units."""
    line = {"contrasts": len(cols), "nonzero": int(e.nonzero[:, cols].any(1).sum())}
    if len(cols) == 1:
        i, k = cols[0], 2 / np.sqrt(K)
        eff, se, b, se_b = e.effect[i], np.sqrt(e.V[i, i]), e.bias[i], np.sqrt(e.V_bias[i, i])
        q, q_one = multiplier(e, level, tests), multiplier(e, level)
        line.update(effect=k * eff, low=k * (eff - q * se), high=k * (eff + q * se), judge_alone=k * e.judge[i],
                    bias=k * b, bias_low=k * (b - q_one * se_b), bias_high=k * (b + q_one * se_b))    # the bias keeps an ordinary interval
    for name, bias in (("p", False), ("p_bias", True)):
        p = f_test(e, cols, bias)[1]
        line[name], line[name + "_adj"] = p, float(np.minimum(1.0, p * tests))
    return line


def _dependence_on_category(fit: Fit) -> pd.DataFrame:
    """For each row: the sum of squares of "row by category" (Section 4.4) and the test that the row is the same in
    all categories (Section 4.5)."""
    E, avg = list(fit.by_category.values()), fit.average
    p = np.array([e.n_t for e in E]) / avg.n_t
    out = {}
    for row, c in fit.rows.items():
        sub, d = np.ix_(c, c), len(c)
        tr = np.array([np.trace(e.V[sub]) for e in E])
        ss = sum(p[g] * (((e.effect[c] - avg.effect[c]) ** 2).sum() - (1 - 2 * p[g]) * tr[g] - p ** 2 @ tr) for g, e in enumerate(E))
        if any(e.n_a <= d + 2 or not _invertible(e.V[sub]) for e in E):       # the test needs n_ag > d_S + 2 in every category
            out[row] = {"ss": ss, "p": float("nan")}
            continue
        P = [np.linalg.inv(e.V[sub]) for e in E]
        centre = np.linalg.solve(sum(P), sum(Pg @ e.effect[c] for Pg, e in zip(P, E)))       # precision-weighted mean
        Q = sum((e.n_a - d - 2) / (e.n_a - 1) * (e.effect[c] - centre) @ Pg @ (e.effect[c] - centre) for Pg, e in zip(P, E))
        out[row] = {"ss": ss, "p": float(stats.chi2.sf(Q, d * (len(E) - 1)))}
    return pd.DataFrame.from_dict(out, orient="index")


def factor_table(fit: Fit, level: float = 0.95, gate: float = 0.05) -> pd.DataFrame:
    """The Factor Table: one line per row, read as a family over the rows (Sections 4.1 to 4.5).

    effect, low, high         corrected effect and its band over the rows, for rows with one contrast
    p, p_adj                  test of the row; p_adj < 0.05 exactly when the band excludes zero
    judge_alone               what the judge alone would report
    bias, bias_low, bias_high judge alone minus corrected, with an ordinary interval
    p_bias, p_bias_adj        test of the judge's bias: raw as a warning, adjusted to claim it
    share                     the row's part of the differences between configurations, shown if the joint test rejects at `gate`
                              and at least one row has a positive estimate
    share_judge               the same from the judge alone (without categories)
    share_by_cat              how much the row depends on the category (with categories)
    p_by_cat, p_by_cat_adj    test that the row is the same in every category
    nonzero                   audited tasks on which the contrasts of the row are not all zero"""
    e, rows = fit.average, fit.rows
    t = pd.DataFrame.from_dict({row: _line(e, c, fit.grid.K, level, len(rows)) for row, c in rows.items()}, orient="index")
    ss = pd.Series({row: (e.effect[c] ** 2).sum() - np.trace(e.V[np.ix_(c, c)]) for row, c in rows.items()}).clip(lower=0)   # display (5), floored
    if fit.by_category:
        dep = _dependence_on_category(fit)
        total = ss.sum() + dep["ss"].clip(lower=0).sum()
        total = total if total > 0 else np.nan
        t["share"], t["share_by_cat"] = ss / total, dep["ss"].clip(lower=0) / total
        t["p_by_cat"], t["p_by_cat_adj"] = dep["p"], (dep["p"] * len(rows)).clip(upper=1)
    else:
        ss_judge = pd.Series({row: (e.judge[c] ** 2).sum() for row, c in rows.items()})
        t["share"], t["share_judge"] = ss / (ss.sum() if ss.sum() > 0 else np.nan), ss_judge / ss_judge.sum()
    if not f_test(e, list(range(len(e.effect))))[1] < gate:   # the configurations are not shown to differ, or the test cannot be computed
        t[[c for c in t if c.startswith("share")]] = np.nan
    return t.reindex(columns=[c for c in COLUMNS if c in t])


def joint_tests(fit: Fit) -> pd.DataFrame:
    """Do the configurations differ at all? And each factor as a whole (its main effect and all its interactions),
    read as a family over the factors (Section 4.5). nonzero: audited tasks on which the tested contrasts are not all zero."""
    e, factors = fit.average, fit.grid.factors
    lines = {"all configurations": (list(range(len(e.effect))), 1)}
    for f in factors:
        lines[f"factor: {f.name}"] = ([i for row, c in fit.rows.items() if f.name in row.split(" x ") for i in c], len(factors))
    out = {name: {"contrasts": len(c), "F": f_test(e, c)[0], "p": f_test(e, c)[1], "p_adj": float(np.minimum(1.0, f_test(e, c)[1] * tests)),
            "nonzero": int(e.nonzero[:, c].any(1).sum())}
           for name, (c, tests) in lines.items()}
    return pd.DataFrame.from_dict(out, orient="index")


def category_table(fit: Fit, level: float = 0.95) -> pd.DataFrame:
    """Every row inside each category, read as a family over the categories of the row (Section 4.5, step 5)."""
    lines = {(row, cat): _line(e, c, fit.grid.K, level, len(fit.by_category))
             for row, c in fit.rows.items() for cat, e in fit.by_category.items()}
    t = pd.DataFrame.from_dict(lines, orient="index").rename_axis(["row", "category"])
    return t.reindex(columns=[c for c in COLUMNS if c in t])


def format_table(table: pd.DataFrame) -> pd.DataFrame:
    """The table as the paper prints it, with adjusted p-values."""
    signed = lambda v: f"{0.0 if abs(v) < 5e-4 else v:+.3f}"
    pct = lambda v: "" if np.isnan(v) else f"{100 * v:.0f}%"
    pval = lambda v: "p < 0.001" if v < 0.001 else f"p = {v:.3f}" if v < 0.0095 else f"p = {v:.2f}"
    names = {"share": "Share, corrected", "share_judge": "Share, judge alone", "share_by_cat": "Share, by category"}
    out = {}
    for row, r in table.iterrows():
        one = r["contrasts"] == 1
        line = {"Effect, corrected (band)": f"{signed(r['effect'])} ({signed(r['low'])} to {signed(r['high'])})" if one else f"{int(r['contrasts'])} contrasts",
                "Test of the row": pval(r["p_adj"]),
                "Judge alone": signed(r["judge_alone"]) if one else "",
                "Judge's bias (interval)": f"{signed(r['bias'])} ({signed(r['bias_low'])} to {signed(r['bias_high'])})" if one else pval(r["p_bias"])}
        line.update({names[c]: pct(r[c]) for c in names if c in table})
        if "p_by_cat_adj" in table:
            line["Differs by category"] = pval(r["p_by_cat_adj"])
        out[row] = line
    return pd.DataFrame.from_dict(out, orient="index")


# ---------------------------------------------------------------------------------------------------------------
# 6. Comparisons (Section 4.5)
#
# Any comparison between configurations is a vector of K weights that sum to zero.
# planned: a comparison fixed before the audit. It is estimated as a row of its own, with its own weight for the
#          judge, so display (6) is its variance and the plan made for it holds. `tests` is the number of planned
#          comparisons.
# comparison: a comparison read from the table, with the weights of the rows it involves. pairwise uses it for the
#          levels of a factor, and tests="any" covers one chosen after looking at the ratings. Its interval is valid
#          as well. Its variance can be below or above display (6) when the judge is not equally good on all the rows.
# With `category`, the comparison is read inside that category.
# ---------------------------------------------------------------------------------------------------------------
def planned(study: Study, judge: str, weights, level: float = 0.95, tests: int = 1, category: str | None = None) -> pd.Series:
    """A comparison fixed before the audit, in the units of its weights, with a weight of its own (Sections 4.5 and 4.6).

    effect, low, high, p, p_adj   corrected comparison, its interval in a family of `tests` planned comparisons, its test
    judge_alone                   what the judge alone would report
    bias, bias_low, bias_high     judge alone minus corrected, with an ordinary interval"""
    w = np.asarray(weights, dtype=float)
    _require(w.shape == (study.grid.K,) and abs(w.sum()) < 1e-9 and bool(np.any(w != 0)), "one weight per configuration, summing to zero")
    norm = np.linalg.norm(w)
    result = _fit(study, judge, (w / norm)[:, None], {"comparison": [0]})
    e = result.average if category is None else result.by_category[str(category)]
    est, se, bias, se_bias = norm * e.effect[0], norm * np.sqrt(e.V[0, 0]), norm * e.bias[0], norm * np.sqrt(e.V_bias[0, 0])
    q, q_one = multiplier(e, level, tests), multiplier(e, level)
    p = float(2 * stats.t.sf(abs(est) / se, e.df)) if se > 0 else float("nan")
    return pd.Series({"effect": est, "low": est - q * se, "high": est + q * se, "p": p, "p_adj": float(np.minimum(1.0, p * tests)),
                      "judge_alone": norm * e.judge[0], "bias": bias, "bias_low": bias - q_one * se_bias, "bias_high": bias + q_one * se_bias})


def comparison(fit: Fit, weights, level: float = 0.95, tests: int | str = 1, category: str | None = None) -> pd.Series:
    """A comparison between configurations read from the table, in the units of its weights (Section 4.5), on average
    or inside a category. It uses the weights of the rows it involves. For a comparison fixed before the audit, use planned."""
    w = np.asarray(weights, dtype=float)
    _require(len(w) == fit.grid.K and abs(w.sum()) < 1e-9, "one weight per configuration, summing to zero")
    e = fit.average if category is None else fit.by_category[category]
    a = fit.C.T @ w                                           # the comparison written in the table's contrasts
    est, se, q, d = a @ e.effect, np.sqrt(a @ e.V @ a), multiplier(e, level, tests), len(e.effect)
    p = 2 * stats.t.sf(abs(est) / se, e.df)
    p_adj = stats.f.sf((est / se) ** 2 * (e.df + 1 - d) / (d * e.df), d, e.df + 1 - d) if tests == "any" else min(1.0, p * tests)
    return pd.Series({"effect": est, "low": est - q * se, "high": est + q * se, "p": p, "p_adj": p_adj, "judge_alone": a @ e.judge})


def pairwise(fit: Fit, factor: str, level: float = 0.95, category: str | None = None) -> pd.DataFrame:
    """The levels of a factor compared in pairs, read as a family over the pairs: what a row with several contrasts says."""
    j = [f.name for f in fit.grid.factors].index(factor)
    at = np.array([c[j] for c in fit.grid.configs])
    mean_of = lambda lev: (at == lev) / (at == lev).sum()
    pairs = list(itertools.combinations(fit.grid.factors[j].levels, 2))
    return pd.DataFrame({f"{a} - {b}": comparison(fit, mean_of(a) - mean_of(b), level, len(pairs), category) for a, b in pairs}).T


# ---------------------------------------------------------------------------------------------------------------
# 7. Planning a study (Section 5)
#
# A plan needs two numbers per effect, which only ratings can give: the standard deviation across tasks of the human
# contrast (sd) and the correlation of the judge's contrast with it (rho). plan_inputs measures them on a pilot or
# on a previous audit; the other functions are the formulas of Section 5. An effect, its sd and the difference to
# detect are in the same units: score units for a row with one contrast, the units of the weights for a comparison.
# In a family of `tests` tests the multiplier is the Bonferroni one, as in Section 4.5.
# ---------------------------------------------------------------------------------------------------------------
def plan_inputs(study: Study, judge: str, weights=None) -> pd.DataFrame:
    """What a plan needs, measured on the audited tasks of a pilot or of a previous audit (Section 5.1).

    One line per row with one contrast, in score units; or one line for the comparison given by `weights`.
    sd      standard deviation across tasks of the human contrast
    rho     correlation of the judge's contrast with the human one
    sd_gap  standard deviation of the judge's contrast minus the human one, for the test of the judge's bias
    residual  variance that the judge leaves unexplained, R: the mean square of the residuals of the human contrast on the judge's
    kurtosis  kurtosis of those residuals, 3 for a normal variable; pilot_margin takes it
    With categories, all are measured inside the categories."""
    if weights is None:
        C, rows = contrasts(study.grid)
        names = [row for row, c in rows.items() if len(c) == 1]
        A = 2 / np.sqrt(study.grid.K) * C[:, [rows[row][0] for row in names]]
    else:
        names, A = ["comparison"], np.asarray(weights, dtype=float).reshape(-1, 1)
        _require(len(A) == study.grid.K and abs(A.sum()) < 1e-9, "one weight per configuration, summing to zero")
    a = study.audited
    z, x = study.human[a] @ A, study.judge[judge][a] @ A
    groups = np.zeros(int(a.sum()), dtype=int) if study.category is None else np.unique(study.category[a], return_inverse=True)[1]
    for g in np.unique(groups):                               # centre inside each category
        z[groups == g] -= z[groups == g].mean(0)
        x[groups == g] -= x[groups == g].mean(0)
    df = len(z) - len(np.unique(groups))
    sxx = (x ** 2).sum(0)
    r = z - x * np.divide((z * x).sum(0), sxx, out=np.zeros_like(sxx), where=sxx > 1e-12)       # residuals of the human contrast on the judge's
    m2 = (r ** 2).mean(0)
    scale = np.sqrt((z ** 2).sum(0) * sxx)
    return pd.DataFrame({"sd": np.sqrt((z ** 2).sum(0) / df), "rho": np.divide((z * x).sum(0), scale, out=np.zeros_like(scale), where=scale > 1e-12),
                         "sd_gap": np.sqrt(((x - z) ** 2).sum(0) / df), "residual": (r ** 2).sum(0) / (df - 1),
                         "kurtosis": np.divide((r ** 4).mean(0), m2 ** 2, out=np.full_like(m2, 3.0), where=m2 > 0)}, index=names)


def _normal_multiplier(tests: int, level: float) -> float:
    return float(stats.norm.ppf(1 - (1 - level) / (2 * tests)))


def variance(sd, rho, n_a, n_t):
    """Display (6): variance of a corrected effect with n_a audited tasks among n_t judged ones. rho = 0: no judge."""
    return sd ** 2 * ((1 - rho ** 2) / n_a + rho ** 2 / n_t)


def bias_variance(sd, rho, sd_gap, n_a, n_t):
    """Variance of the estimate of the judge's bias on an effect (Section 5.2)."""
    residual = (1 - rho ** 2) * sd ** 2
    return residual / n_a + (sd_gap ** 2 - residual) / n_t


def power(delta, variance, n_a, tests: int = 1, level: float = 0.95):
    """Chance that a two-sided test of one effect rejects when the effect is `delta` (Section 5.2).

    `variance` is the variance of its estimate, from variance() or bias_variance(). The multiplier is the one of the
    table with n_a audited tasks: tests = 1 for a planned comparison, the number of rows for a row read off the band."""
    q = stats.t.ppf(1 - (1 - level) / (2 * tests), n_a - 1)
    shift = np.abs(delta) / np.sqrt(variance)
    return stats.norm.cdf(shift - q) + stats.norm.cdf(-shift - q)


def power_joint(ss, variance, d: int, n_a, tests: int = 1, level: float = 0.95):
    """Chance that the F test of d contrasts rejects when their sum of squares is `ss`: a row with several contrasts,
    a factor as a whole, or all the configurations (Section 5.2). `variance` is the variance of the estimate of each
    contrast, taken as common to the d contrasts and their estimates as uncorrelated."""
    critical = stats.f.ppf(1 - (1 - level) / tests, d, n_a - d)
    return stats.ncf.sf(critical, d, n_a - d, ss / variance)


def audit_size(delta, sd, rho, n_t=np.inf, power: float = 0.80, tests: int = 1, level: float = 0.95):
    """Audited tasks needed to detect `delta` with the given power when n_t tasks are judged: displays (6) and (7),
    with normal quantiles. Infinite when n_t judged tasks cannot reach the target, whatever the audit. rho = 0: no judge."""
    target = delta ** 2 / (_normal_multiplier(tests, level) + stats.norm.ppf(power)) ** 2          # display (7)
    room = target - rho ** 2 * sd ** 2 / n_t
    return np.where(room > 0, (1 - rho ** 2) * sd ** 2 / np.where(room > 0, room, 1.0), np.inf) + 0.0


def cost_factor(rho, cost_ratio):
    """Display (9): what a judge multiplies the cost of a study by, at the best split between judged and audited
    tasks. cost_ratio = cost of running and judging a task / cost of auditing it. Below one, the judge pays for itself."""
    return (np.sqrt(1 - rho ** 2) + rho * np.sqrt(cost_ratio)) ** 2


def budget(delta, sd, rho, cost_audit: float, cost_judge: float, power: float = 0.80, tests: int = 1, level: float = 0.95) -> pd.Series:
    """The cheapest study that detects `delta` with the given power: display (8).

    n_a, n_t           audited and judged tasks
    cost               cost_audit * n_a + cost_judge * n_t
    n_a_no_judge, cost_no_judge   the same target from ratings alone
    factor             cost / cost_no_judge, display (9)
    When the judge does not pay for itself (factor of display (9) not below one), the plan is the audit alone: n_t = n_a, factor 1."""
    target = delta ** 2 / (_normal_multiplier(tests, level) + stats.norm.ppf(power)) ** 2
    ratio = cost_judge / cost_audit
    if not cost_factor(rho, ratio) < 1:
        alone = sd ** 2 / target
        return pd.Series({"n_a": alone, "n_t": alone, "cost": cost_audit * alone, "n_a_no_judge": alone, "cost_no_judge": cost_audit * alone, "factor": 1.0})
    n_a = sd ** 2 / target * np.sqrt(1 - rho ** 2) * (np.sqrt(1 - rho ** 2) + rho * np.sqrt(ratio))
    n_t = n_a * rho / np.sqrt(1 - rho ** 2) / np.sqrt(ratio)
    return pd.Series({"n_a": n_a, "n_t": n_t, "cost": cost_audit * n_a + cost_judge * n_t, "n_a_no_judge": sd ** 2 / target,
                      "cost_no_judge": cost_audit * sd ** 2 / target, "factor": cost_factor(rho, ratio)})


def pilot_margin(n0: int, confidence: float = 0.80, kurtosis: float = 3.0) -> float:
    """What to multiply the residual variance of a pilot of n0 tasks by (column `residual` of plan_inputs), so that the
    plan reaches its target power in about `confidence` of the pilots (Section 5.1).

    A variance estimated on task contrasts that are far from normal is noisier than a chi-square says. `kurtosis`, the
    column of plan_inputs, shrinks the degrees of freedom to 2 (n0 - 2) / (kurtosis - 1). At 3 or below nothing changes."""
    df = (n0 - 2) * min(1.0, 2.0 / (kurtosis - 1)) if kurtosis > 1 else n0 - 2
    return float(df / stats.chi2.ppf(1 - confidence, df))