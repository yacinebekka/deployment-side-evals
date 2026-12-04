"""Simulation checks of the paper, run on the library (Appendix B).

    python simulation_checks.py              every check, with the numbers of audits of the paper (several minutes)
    python simulation_checks.py 0.1          a tenth of the audits, for a quick look
    python simulation_checks.py 1 power      one check, by a word of its name

Each check draws studies from a population whose truth is known, runs factor_table.py on them, and prints the figures
that the paper quotes. A line starts with "ok" when the figure is where the theory puts it, within Monte Carlo error,
and with "LOOK" when it is not. The script ends with the number of lines to look at.

The population (Appendix B). 1,500 sampled tasks. The quality of an output is the mean of its configuration, plus a
part common to the outputs of a task (variance 0.020), plus its own part (0.020). The judge follows quality with slope
0.8, with an error common to the task (0.005) and its own (0.006), and may lean toward some configurations. One rater
grades all the outputs of an audited task: a severity common to the task (0.0064), a preference for an output (0.0032)
and noise (0.0132). Scores are centred near 0.6 and are not truncated.
"""
import sys

import numpy as np
from scipy import optimize, stats

import factor_table as ft

SEED = 20261204
N_T = 1500
S2_TASK, S2_OWN = 0.020, 0.020                                  # quality: common to the task, own to the output
S2_SEVERITY, S2_PREFERENCE, S2_NOISE = 0.0064, 0.0032, 0.0132   # one rater per audited task
SLOPE, S2_JUDGE_TASK, S2_JUDGE_OWN = 0.8, 0.005, 0.006          # the judge

GRID_222 = ft.Grid((ft.Factor("model", ("large", "small")), ft.Factor("prompt", ("detailed", "short")), ft.Factor("retriever", ("bm25", "dense"))))
GRID_332 = ft.Grid((ft.Factor("model", ("small", "medium", "large")), ft.Factor("prompt", ("short", "detailed", "few-shot")),
                    ft.Factor("retriever", ("bm25", "dense"))))


def levels(grid: ft.Grid) -> np.ndarray:
    """(K, factors): the index of the level of each factor in each configuration."""
    return np.array([[f.levels.index(lev) for lev, f in zip(cfg, grid.factors)] for cfg in grid.configs])


def truth(grid: ft.Grid, scale: float = 1.0, interaction: bool = True):
    """Mean quality of each configuration. 2 x 2 x 2: the model is worth 0.060, the prompt 0.030, their interaction
    0.020, the retriever nothing. 3 x 3 x 2: effects of the model and of the prompt, a small interaction, nothing for
    the retriever."""
    i, j = levels(grid)[:, 0], levels(grid)[:, 1]
    if grid is GRID_222:
        a, b = np.where(i == 0, 1, -1), np.where(j == 0, 1, -1)
        return 0.60 + scale * (0.030 * a + 0.015 * b + 0.010 * a * b * interaction)
    return 0.60 + scale * (np.array([-0.04, 0.01, 0.03])[i] + np.array([-0.02, 0.0, 0.02])[j]
                           + 0.006 * np.outer([-1, 0, 1], [1, -2, 1])[i, j] * interaction)


def leaning(grid: ft.Grid, size: float | None = None) -> np.ndarray:
    """What the judge adds to some configurations: it prefers one level of the prompt."""
    j = levels(grid)[:, 1]
    return (0.020 if size is None else size) * np.where(j == 0, 1, -1) if grid is GRID_222 else (0.032 if size is None else size) * (j == 2)


def draw(grid: ft.Grid, theta, lean, n_a, rng, category=None) -> ft.Study:
    """One study. theta: (K,) mean of each configuration, or (n_t, K) when it depends on the category of the task.
    n_a: audited tasks, or one number per category (in the order of the sorted labels)."""
    K = grid.K
    quality = theta + rng.normal(0, np.sqrt(S2_TASK), N_T)[:, None] + rng.normal(0, np.sqrt(S2_OWN), (N_T, K))
    judge = SLOPE * quality + rng.normal(0, np.sqrt(S2_JUDGE_TASK), N_T)[:, None] + rng.normal(0, np.sqrt(S2_JUDGE_OWN), (N_T, K)) + lean
    if category is None:
        audit = rng.permutation(N_T)[:n_a]
    else:
        audit = np.concatenate([rng.permutation(np.flatnonzero(category == g))[:n] for g, n in zip(np.unique(category), n_a)])
    human = np.full((N_T, K), np.nan)
    human[audit] = (quality[audit] + rng.normal(0, np.sqrt(S2_SEVERITY), len(audit))[:, None]
                    + rng.normal(0, np.sqrt(S2_PREFERENCE), (len(audit), K)) + rng.normal(0, np.sqrt(S2_NOISE), (len(audit), K)))
    audited = np.zeros(N_T, dtype=bool)
    audited[audit] = True
    return ft.Study(grid, {"judge": judge}, human, audited, category)


# ---------------------------------------------------------------------------------------------------------------
# What a figure should be, within Monte Carlo error
# ---------------------------------------------------------------------------------------------------------------
TO_LOOK_AT = []


def expect(what: str, value: float, low: float, high: float, digits: int = 1) -> None:
    ok = low <= value <= high
    if not ok:
        TO_LOOK_AT.append(what)
    print(f"   {'ok  ' if ok else 'LOOK'} {what}: {value:.{digits}f}   (expected {low:.{digits}f} to {high:.{digits}f})")


def around(target: float, draws: float, slack: float = 0.5) -> tuple[float, float]:
    """Where a rate in percent should fall when its true value is `target` and it is estimated on `draws` draws:
    four Monte Carlo standard errors, plus a slack for what the theory only promises approximately."""
    margin = 4 * 100 * np.sqrt(target / 100 * (1 - target / 100) / draws) + slack
    return target - margin, target + margin


def z_of(errors) -> np.ndarray:
    """Standardized bias of each column: mean error over its Monte Carlo standard error."""
    errors = np.asarray(errors, dtype=float)
    return errors.mean(0) / (errors.std(0, ddof=1) / np.sqrt(len(errors)))


# ---------------------------------------------------------------------------------------------------------------
# 1. Estimates, band, rows, tests and judge's bias (Sections 4.1 to 4.3 and 4.5)
# ---------------------------------------------------------------------------------------------------------------
def estimates_and_tests(scale: float) -> None:
    reps = max(20, round(2000 * scale))
    print(f"\n1. Estimates, band, rows, tests and judge's bias: Sections 4.1 to 4.3 and 4.5 ({reps} audits per case)")
    for grid, sizes in ((GRID_222, (50, 100, 200)), (GRID_332, (100, 200))):
        theta, lean = truth(grid), leaning(grid)
        C, rows = ft.contrasts(grid)
        beta = C.T @ theta
        bias = C.T @ (SLOPE * theta + lean) - beta
        names, d = list(rows), len(beta)
        ss_true = np.array([(beta[c] ** 2).sum() for c in rows.values()])
        no_effect, no_bias = ss_true < 1e-12, np.array([(bias[c] ** 2).sum() for c in rows.values()]) < 1e-12
        for n_a in sizes:
            rng = np.random.default_rng([SEED, 1, grid.K, n_a])
            err, err_bias, ss, one, together, reject, reject_bias, joint = [], [], [], [], [], [], [], []
            for _ in range(reps):
                e = ft.fit(draw(grid, theta, lean, n_a, rng), "judge").average
                t = np.abs(e.effect - beta) / np.sqrt(np.diag(e.V))
                err.append(e.effect - beta)
                err_bias.append(e.bias - bias)
                one.append(t <= ft.multiplier(e))
                together.append(t.max() <= ft.multiplier(e, tests=d))
                ss.append([(e.effect[c] ** 2).sum() - np.trace(e.V[np.ix_(c, c)]) for c in rows.values()])       # display (5)
                reject.append([ft.f_test(e, c)[1] < 0.05 for c in rows.values()])
                reject_bias.append([ft.f_test(e, c, bias=True)[1] < 0.05 for c in rows.values()])
                joint.append(ft.f_test(e, list(range(d)))[1] < 0.05)
            ss, reject, reject_bias = np.array(ss), np.array(reject).mean(0), np.array(reject_bias).mean(0)
            floored = np.maximum(ss, 0)
            shares = floored / floored.sum(1, keepdims=True)
            label = f"{'x'.join(map(str, grid.shape))}, {n_a} audited"
            print(f"  {label}")
            expect("largest standardized bias of an effect", np.abs(z_of(err)).max(), 0, 4)
            expect("largest standardized bias of a row's sum of squares", np.abs(z_of(ss - ss_true)).max(), 0, 4)
            expect("largest standardized bias of the judge's bias", np.abs(z_of(err_bias)).max(), 0, 4)
            expect("one interval covers, %", 100 * np.mean(one), *around(95, reps * d))
            expect(f"the {d} contrasts at once, Bonferroni, cover, %", 100 * np.mean(together), 95 - 4 * 100 * np.sqrt(0.05 * 0.95 / reps) - 0.7, 99.5)
            expect("a row with no effect is rejected, %", 100 * reject[no_effect].mean(), *around(5, reps * no_effect.sum()))
            expect("a row with no judge's bias is rejected, %", 100 * reject_bias[no_bias].mean(), *around(5, reps * no_bias.sum()))
            print("        rows with an effect are rejected: " + ", ".join(f"{n} {100 * r:.0f}%" for n, r, none in zip(names, reject, no_effect) if not none)
                  + "; rows with a judge's bias: " + ", ".join(f"{n} {100 * r:.0f}%" for n, r, none in zip(names, reject_bias, no_bias) if not none)
                  + f"; the joint test rejects in {100 * np.mean(joint):.0f}%")
            print("        shares (true | median, 5% to 95%): " + "; ".join(
                f"{n} {ss_true[k] / ss_true.sum():.2f} | {np.median(shares[:, k]):.2f}, {np.quantile(shares[:, k], 0.05):.2f} to {np.quantile(shares[:, k], 0.95):.2f}"
                for k, n in enumerate(names) if not no_effect[k]))
            print(f"        rows with no effect: their shares sum to {100 * shares[:, no_effect].sum(1).mean():.0f}% on average; "
                  f"their sum of squares is below zero in {100 * np.mean(ss[:, no_effect] < 0):.0f}% of audits")

    # another orthonormal basis of the same rows: the levels of the model in another order
    study = draw(GRID_332, truth(GRID_332), leaning(GRID_332), 150, np.random.default_rng([SEED, 1, 0]))
    model, rest = GRID_332.factors[0], GRID_332.factors[1:]
    moved = ft.Grid((ft.Factor("model", tuple(model.levels[i] for i in (2, 0, 1))),) + rest)
    columns = [GRID_332.configs.index(c) for c in moved.configs]
    other = ft.Study(moved, {"judge": study.judge["judge"][:, columns]}, study.human[:, columns], study.audited)
    a, b = (ft.factor_table(ft.fit(s, "judge"))[["p", "p_bias", "share", "share_judge"]].to_numpy(float) for s in (study, other))
    expect("largest difference between the rows from two bases, one audit", np.abs(a - b).max(), 0, 1e-9, digits=12)


# ---------------------------------------------------------------------------------------------------------------
# 2. The test of a factor (Section 4.5)
# ---------------------------------------------------------------------------------------------------------------
def test_of_a_factor(scale: float) -> None:
    reps = max(20, round(2000 * scale))
    print(f"\n2. The test of a factor that does nothing: Section 4.5 (retriever on the 3 x 3 x 2 grid, nine contrasts, {reps} audits per case)")
    theta, lean = truth(GRID_332), leaning(GRID_332)
    for n_a in (100, 200):
        rng = np.random.default_rng([SEED, 2, n_a])
        f_reference, chi2_reference = [], []
        for _ in range(reps):
            line = ft.joint_tests(ft.fit(draw(GRID_332, theta, lean, n_a, rng), "judge")).loc["factor: retriever"]
            d = int(line["contrasts"])
            f_reference.append(line["p"] < 0.05)
            chi2_reference.append(stats.chi2.sf(line["F"] * d * (n_a - 1) / (n_a - d), d) < 0.05)      # the same statistic, read on a chi-square
        expect(f"{n_a} audited: the F reference rejects, %", 100 * np.mean(f_reference), *around(5, reps, slack=0.7))
        print(f"        a chi-square reference would reject in {100 * np.mean(chi2_reference):.1f}%")


# ---------------------------------------------------------------------------------------------------------------
# 3. Rows by category (Sections 4.4 and 4.5)
# ---------------------------------------------------------------------------------------------------------------
CATEGORIES, SHARES = np.array(["a", "b", "c"]), np.array([0.5, 0.3, 0.2])
LEVEL, SCALE_OF_MODEL = np.array([0.70, 0.60, 0.45]), np.array([1.5, 2 / 3, 0.25])      # the effect of the model by category, 1 on average


def rows_by_category(scale: float) -> None:
    reps = max(20, round(1500 * scale))
    print(f"\n3. Rows by category: Sections 4.4 and 4.5 (three categories, {reps} audits per case)")
    for grid in (GRID_222, GRID_332):
        i, j = levels(grid)[:, 0], levels(grid)[:, 1]
        model = np.where(i == 0, 0.030, -0.030) if grid is GRID_222 else np.array([-0.04, 0.01, 0.03])[i]
        prompt = np.where(j == 0, 0.015, -0.015) if grid is GRID_222 else np.array([-0.02, 0.0, 0.02])[j]
        theta = np.array([LEVEL[g] + SCALE_OF_MODEL[g] * model + prompt for g in range(3)])           # (categories, K)
        C, rows = ft.contrasts(grid)
        beta_g = theta @ C
        beta = SHARES @ beta_g
        ss_true = np.array([(beta[c] ** 2).sum() for c in rows.values()])
        by_cat_true = np.array([sum(SHARES[g] * ((beta_g[g, c] - beta[c]) ** 2).sum() for g in range(3)) for c in rows.values()])
        same = by_cat_true < 1e-12                                                              # rows that do not depend on the category
        k, first = 2 / np.sqrt(grid.K), rows["model"][0]
        for per_category in (50, 100):
            rng = np.random.default_rng([SEED, 3, grid.K, per_category])
            ss, by_cat, covers, reject, reject_plain, se_average, se_inside, effects = [], [], [], [], [], [], [], []
            for _ in range(reps):
                g = rng.choice(3, N_T, p=SHARES)
                result = ft.fit(draw(grid, theta[g], 0.0, [per_category] * 3, rng, category=CATEGORIES[g]), "judge")
                e, parts = result.average, list(result.by_category.values())
                dependence = ft._dependence_on_category(result)                                 # the library's own sum of squares and test
                ss.append([(e.effect[c] ** 2).sum() - np.trace(e.V[np.ix_(c, c)]) for c in rows.values()])
                by_cat.append(dependence["ss"].to_numpy())
                reject.append(dependence["p"].to_numpy() < 0.05)
                covers.append(np.abs(e.effect - beta) <= ft.multiplier(e) * np.sqrt(np.diag(e.V)))
                plain = []                                                                      # the same test without its small-sample factor
                for c in rows.values():
                    P = [np.linalg.inv(p.V[np.ix_(c, c)]) for p in parts]
                    centre = np.linalg.solve(sum(P), sum(Pg @ p.effect[c] for Pg, p in zip(P, parts)))
                    Q = sum((p.effect[c] - centre) @ Pg @ (p.effect[c] - centre) for Pg, p in zip(P, parts))
                    plain.append(stats.chi2.sf(Q, len(c) * 2) < 0.05)
                reject_plain.append(plain)
                se_average.append(k * np.sqrt(e.V[first, first]))
                se_inside.append([k * np.sqrt(p.V[first, first]) for p in parts])
                effects.append([k * e.effect[first]] + [k * p.effect[first] for p in parts])
            reject, reject_plain = np.array(reject).mean(0), np.array(reject_plain).mean(0)
            print(f"  {'x'.join(map(str, grid.shape))}, {per_category} audited per category")
            expect("largest standardized bias of a row on average", np.abs(z_of(np.array(ss) - ss_true)).max(), 0, 4)
            expect("largest standardized bias of a row by category", np.abs(z_of(np.array(by_cat) - by_cat_true)).max(), 0, 4)
            expect("one interval on average covers, %", 100 * np.mean(covers), *around(95, reps * len(beta)))
            expect("a row that does not depend on the category is rejected, largest %", 100 * reject[same].max(), 0, around(5, reps, slack=1.0)[1])
            expect("a row that does not depend on the category is rejected, smallest %", 100 * reject[same].min(), around(5, reps, slack=1.0)[0], 100)
            print(f"        without the small-sample factor: {100 * reject_plain[same].min():.1f}% to {100 * reject_plain[same].max():.1f}%; "
                  f"the model, which depends on the category, is rejected in {100 * reject[~same].min():.0f}%")
            if grid is GRID_222:
                effects = np.array(effects)
                print(f"        standard error of the model's effect, in score units: {np.mean(se_average):.4f} on average over the categories "
                      f"(spread of the estimates {effects[:, 0].std(ddof=1):.4f}); inside a category "
                      + ", ".join(f"{m:.4f}" for m in np.mean(se_inside, axis=0)) + " (spread " + ", ".join(f"{s:.4f}" for s in effects[:, 1:].std(0, ddof=1)) + ")")


# ---------------------------------------------------------------------------------------------------------------
# 4. Arithmetic from the variances of the population (Sections 4.1, 4.3 and 5.1)
# ---------------------------------------------------------------------------------------------------------------
def arithmetic(scale: float) -> None:
    print("\n4. Arithmetic from the variances of the population: Sections 4.1, 4.3 and 5.1")
    own, common = S2_OWN + S2_PREFERENCE + S2_NOISE, S2_TASK + S2_SEVERITY
    one_score, K = own + common, 8
    print(f"   variance of a rating: {common:.4f} common to the outputs of a task, {own:.4f} own to an output, {one_score:.4f} in all")
    print(f"   an effect: standard error by output / by task = {np.sqrt(one_score / own):.2f}")
    print(f"   the mean of the {K} configurations: standard error by output / by task = {np.sqrt((one_score / K) / (common + own / K)):.2f}")
    print(f"   a difference between two halves of the grid: variance by task {4 * own / K:.4f}, a plan by output uses {4 * one_score / K:.4f}: "
          f"an audit {one_score / own:.1f} times too large")
    print("   a row with no effect has a sum of squares below zero, normal approximation: "
          + ", ".join(f"{100 * stats.chi2.cdf(d, d):.0f}% with {d} contrast{'s' if d > 1 else ''}" for d in (1, 2, 4)))


# ---------------------------------------------------------------------------------------------------------------
# 5. Power (Section 5.2): the formulas against the rejection rate of the estimator
# ---------------------------------------------------------------------------------------------------------------
def power(scale: float) -> None:
    reps = max(20, round(3000 * scale))
    var_z, var_x, cov_xz = S2_OWN + S2_PREFERENCE + S2_NOISE, SLOPE ** 2 * S2_OWN + S2_JUDGE_OWN, SLOPE * S2_OWN      # of a unit-norm contrast
    sd, rho, sd_gap = np.sqrt(var_z), cov_xz / np.sqrt(var_z * var_x), np.sqrt(var_x + var_z - 2 * cov_xz)
    print(f"\n5. Power: Section 5.2, formula | rejection rate, in % ({reps} audits per case; unit-norm contrast: sd {sd:.4f}, rho {rho:.3f})")
    gaps = []
    for grid, n_a, size, lean_size in ((GRID_222, 60, 0.5, 0.012), (GRID_222, 100, 0.4, 0.010), (GRID_222, 200, 0.3, 0.008),
                                       (GRID_332, 100, 0.25, 0.0), (GRID_332, 200, 0.2, 0.0)):
        theta, lean = truth(grid, size, interaction=grid is GRID_222), leaning(grid, lean_size)
        C, rows = ft.contrasts(grid)
        beta = C.T @ theta
        bias = C.T @ (SLOPE * theta + lean) - beta
        d, row = len(beta), rows["model"]
        factor = [i for name, c in rows.items() if "model" in name.split(" x ") for i in c]
        v, v_bias = ft.variance(sd, rho, n_a, N_T), ft.bias_variance(sd, rho, sd_gap, n_a, N_T)
        formula = {"planned comparison": ft.power(beta[0], v, n_a), "read off the band": ft.power(beta[0], v, n_a, tests=d),
                   "judge's bias": ft.power(bias[1], v_bias, n_a), "row": ft.power_joint((beta[row] ** 2).sum(), v, len(row), n_a),
                   "factor": ft.power_joint((beta[factor] ** 2).sum(), v, len(factor), n_a), "all configurations": ft.power_joint((beta ** 2).sum(), v, d, n_a)}
        rng = np.random.default_rng([SEED, 5, grid.K, n_a])
        rejected = dict.fromkeys(formula, 0)
        for _ in range(reps):
            result = ft.fit(draw(grid, theta, lean, n_a, rng), "judge")
            e, joint = result.average, ft.joint_tests(result)["p"]
            first = ft.comparison(result, C[:, 0], tests=d)                    # the first contrast, read as planned and off a band over d
            rejected["planned comparison"] += first["p"] < 0.05
            rejected["read off the band"] += first["p_adj"] < 0.05
            rejected["judge's bias"] += ft.f_test(e, [1], bias=True)[1] < 0.05
            rejected["row"] += ft.f_test(e, row)[1] < 0.05
            rejected["factor"] += joint["factor: model"] < 0.05
            rejected["all configurations"] += joint["all configurations"] < 0.05
        gaps += [abs(100 * formula[name] - 100 * rejected[name] / reps) for name in formula]
        print(f"   {'x'.join(map(str, grid.shape))}, {n_a} audited, effects x {size}: "
              + "; ".join(f"{name} {100 * formula[name]:.0f} | {100 * rejected[name] / reps:.0f}" for name in formula))
    expect("largest gap between the formula and the rejection rate, points", max(gaps), 0, 3 * 100 * np.sqrt(0.25 / reps) + 2.0)

    # the band against the joint test, from the formulas, for an effect sized by display (7) (Section 5.2)
    n_a, q = 150, stats.norm.ppf(1 - 0.05 / 14)
    shift = q + stats.norm.ppf(0.80)                                           # effect / its standard error, for 80% on the band
    each = stats.norm.cdf(shift / np.sqrt(3) - q) + stats.norm.cdf(-shift / np.sqrt(3) - q)
    print(f"   seven contrasts, 150 audited: an effect that the band detects in 80% is detected by the joint test in {100 * ft.power_joint(shift ** 2, 1.0, 7, n_a):.0f}%; "
          f"spread evenly over three contrasts, the band detects at least one in {100 * (1 - (1 - each) ** 3):.0f}%")
    print(f"   a planned comparison needs {100 * float(ft.audit_size(1, 1, 0)) / float(ft.audit_size(1, 1, 0, tests=7)):.0f}% of the audit of the same effect read off a band over seven rows")


# ---------------------------------------------------------------------------------------------------------------
# 6. Plans made from a pilot (Section 5.1)
# ---------------------------------------------------------------------------------------------------------------
def plans_from_a_pilot(scale: float) -> None:
    draws = max(2000, round(400_000 * scale))
    print(f"\n6. Plans made from a pilot: Section 5.1 (target: 80% power for a row read off a band over seven rows; {draws} pilots per case)")
    rng = np.random.default_rng([SEED, 6])
    q, z = stats.norm.ppf(1 - 0.05 / 14), stats.norm.ppf(0.80)
    for n0 in (20, 30, 50, 100):
        estimated = rng.chisquare(n0 - 2, draws) / (n0 - 2)                    # estimated residual variance / its true value
        for label, planned in (("the estimate as it is", estimated), ("with the margin", estimated * ft.pilot_margin(n0))):
            achieved = stats.norm.cdf((q + z) * np.sqrt(planned) - q)          # the audit is proportional to the planned variance
            print(f"   pilot of {n0:3d} tasks, {label:21s}: audit x {np.median(planned):.2f} (median); the target is reached in "
                  f"{100 * np.mean(achieved >= 0.80 - 1e-9):.0f}% of pilots; one pilot in ten leaves the power below {100 * np.quantile(achieved, 0.10):.0f}%")
        expect(f"pilot of {n0} tasks, with the margin: the target is reached, % of pilots", 100 * np.mean(achieved >= 0.80 - 1e-9), *around(80, draws, slack=0.1))
    print(f"   relative standard error of a variance estimated on 30 tasks: about {100 * np.sqrt(2 / 30):.0f}%")


# ---------------------------------------------------------------------------------------------------------------
# 7. Budget (Section 5.3): display (8) against a numerical search
# ---------------------------------------------------------------------------------------------------------------
def budget(scale: float) -> None:
    print("\n7. Budget: Section 5.3 (a difference of 0.03 read off a band over seven rows, 80% power)")
    var_z, var_x, cov_xz = S2_OWN + S2_PREFERENCE + S2_NOISE, SLOPE ** 2 * S2_OWN + S2_JUDGE_OWN, SLOPE * S2_OWN
    sd, rho_population = np.sqrt(var_z * 4 / 8), cov_xz / np.sqrt(var_z * var_x)           # a difference between two halves of a 2 x 2 x 2 grid
    target = 0.03 ** 2 / (stats.norm.ppf(1 - 0.05 / 14) + stats.norm.ppf(0.80)) ** 2
    for rho, cost_audit, cost_judge in ((rho_population, 8.0, 0.08), (0.9, 8.0, 0.08), (rho_population, 8.0, 0.8), (0.8, 8.0, 0.4)):
        plan = ft.budget(0.03, sd, rho, cost_audit, cost_judge, tests=7)
        cost = lambda n_a: cost_audit * n_a + cost_judge * rho ** 2 * sd ** 2 / (target - (1 - rho ** 2) * sd ** 2 / n_a)       # n_t that reaches the target
        search = optimize.minimize_scalar(cost, bounds=((1 - rho ** 2) * sd ** 2 / target * 1.0001, 1e6), method="bounded")
        print(f"   rho {rho:.2f}, costs {cost_audit} and {cost_judge}: {plan['n_a']:.0f} audited, {plan['n_t']:.0f} judged, cost {plan['cost']:.0f}; "
              f"no judge: {plan['n_a_no_judge']:.0f} audited, cost {plan['cost_no_judge']:.0f}; factor {plan['factor']:.2f}")
        expect("cost by display (8) / cheapest cost found by search", plan["cost"] / search.fun, 0.999, 1.001, digits=4)
    breakeven = optimize.brentq(lambda r: ft.cost_factor(0.8, r) - ft.cost_factor(0.6, 0.01), 0.001, 0.9)
    print(f"   a judge with correlation 0.6 at 1% of an audited task: factor {ft.cost_factor(0.6, 0.01):.2f}; a judge with 0.8 is the better buy below {100 * breakeven:.1f}%")
    print(f"   a judge pays for itself when its correlation is above {2 * np.sqrt(0.01) / 1.01:.2f} at 1% of an audited task, {2 * np.sqrt(0.10) / 1.10:.2f} at 10%")


CHECKS = [estimates_and_tests, test_of_a_factor, rows_by_category, arithmetic, power, plans_from_a_pilot, budget]

if __name__ == "__main__":
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    wanted = [c for c in CHECKS if len(sys.argv) < 3 or any(word in c.__name__ for word in sys.argv[2:])]
    print(f"Simulation checks on factor_table {ft.__version__}, {scale:g} x the audits of the paper")
    for check in wanted:
        check(scale)
    print(f"\n{len(TO_LOOK_AT)} line(s) to look at" + ("" if not TO_LOOK_AT else ": " + "; ".join(TO_LOOK_AT)))
    sys.exit(1 if TO_LOOK_AT else 0)