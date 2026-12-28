# Deployment-side evals

[![CI](https://github.com/yacinebekka/deployment-side-evals/actions/workflows/ci.yml/badge.svg)](https://github.com/yacinebekka/deployment-side-evals/actions/workflows/ci.yml)
[![Python 3.10 to 3.13](https://img.shields.io/badge/python-3.10%20to%203.13-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE.md)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24869690.svg)](https://zenodo.org/records/24869690)

**Which factor of a compound LLM system matters?** You change the model, the prompt and the retriever, run every combination on the same tasks, and score the outputs with an LLM judge. This library tells you which of those changes actually moved quality, with honest intervals, by correcting the judge with human ratings on a small random audit. It also tells you how large that audit must be.

It is the companion code of the preprint (not peer reviewed) *Which Factor of a Compound LLM System Matters? Deployment-Side Evals with a Judge and a Human Audit*, at [https://zenodo.org/records/24869690](https://zenodo.org/records/24869690) (DOI 10.5281/zenodo.24869690).

- [When you need this](#when-you-need-this)
- [Install](#install)
- [Quick start](#quick-start)
- [Your data](#your-data)
- [Reading the table](#reading-the-table)
- [Planning a study](#planning-a-study)
- [Errors and guarantees](#errors-and-guarantees)
- [How it works](#how-it-works)
- [Project structure and development](#project-structure-and-development)
- [Citation and credits](#citation-and-credits)

## When you need this

**Deterministic checks or a golden set are enough** when the right answer can be checked by code: an exact match, a schema, a unit test, an extracted field compared to a gold label. Then measure every output directly and compare configurations with ordinary statistics. You do not need a judge, and you do not need this library.

**An LLM judge plus a blind human audit is needed** when

- quality needs judgment (faithfulness, helpfulness, tone, completeness), so only people can say what is right,
- rating every output by hand costs too much, so a judge must score most of them,
- the judge may favor some configurations over others (longer answers, its own model family, a prompt style), so its differences between configurations cannot be taken at face value,
- several components change at once, and you need to know which one carries the difference.

The judge scores every output. People rate the outputs of a random sample of the tasks, without knowing which configuration produced which output. The library combines the two into the **Factor Table**: one line per factor and per interaction, with the effect corrected by the audit, what the judge alone would have said, and the judge's bias.

The library does not call models or collect ratings. It takes the scores your pipeline produced.

## Install

```bash
pip install "git+https://github.com/yacinebekka/deployment-side-evals"
```

Pin a tag or a commit in a pipeline (`...deployment-side-evals@<tag>`). From a clone, for development:

```bash
pip install -e ".[dev]"
```

It needs Python 3.10 or later, with numpy, pandas and scipy. The package installs as `deployment-side-evals` and imports as `factor_table`.

## Quick start

Two models and two prompts, run on 1,000 tasks. A judge scores every output, and humans rate the outputs of 150 tasks drawn at random. The scores are simulated, and the judge is given a taste for the detailed prompt. The same code is in [`examples/quickstart.py`](examples/quickstart.py).

```python
import numpy as np
import pandas as pd

import factor_table as ft

# 1. The design: the factors you vary and their levels. Effects read "first level minus second".
grid = ft.Grid(
    (
        ft.Factor("model", ("large", "small")),
        ft.Factor("prompt", ("detailed", "short")),
    )
)

# 2. An evaluation run, as a long table: one line per task and configuration, with the judge's score.
rng = np.random.default_rng(7)
tasks = [f"task-{i:04d}" for i in range(1000)]
true_mean = {
    ("large", "detailed"): 0.66,
    ("large", "short"): 0.64,
    ("small", "detailed"): 0.60,
    ("small", "short"): 0.58,
}
difficulty = dict(zip(tasks, rng.normal(0, 0.15, len(tasks)), strict=True))
lines = []
for task in tasks:
    for model, prompt in grid.configs:
        quality = true_mean[model, prompt] + difficulty[task] + rng.normal(0, 0.10)
        leaning = 0.03 if prompt == "detailed" else 0.0  # the judge prefers detailed answers
        lines.append(
            {
                "task": task,
                "model": model,
                "prompt": prompt,
                "judge": 0.8 * quality + leaning + rng.normal(0, 0.05),
                "quality": quality,
            }
        )
runs = pd.DataFrame(lines)

# 3. The audit: tasks drawn at random, rated by humans on every configuration.
audit = ft.sample_audit(tasks, 150, seed=2026)
rated = runs["task"].isin(audit)
runs["human"] = np.where(rated, runs["quality"] + rng.normal(0, 0.08, len(runs)), np.nan)

# 4. The study, the fit and the table.
study = ft.Study.from_long(runs, grid)
result = ft.fit(study, "judge")

print(study)
print()
print(ft.joint_tests(result).round(4))
print()
print(ft.format_table(ft.factor_table(result)).to_string())
```

```text
Study(model(2) x prompt(2) | 1000 tasks, 150 audited | judges: judge)

                    contrasts        F       p   p_adj  nonzero
all configurations          3  21.2275  0.0000  0.0000      150
factor: model               2  30.6115  0.0000  0.0000      150
factor: prompt              2   1.2708  0.2837  0.5673      150

                 Effect, corrected (band) Test of the row Judge alone    Judge's bias (interval) Share, corrected Share, judge alone
model           +0.069 (+0.048 to +0.091)       p < 0.001      +0.055  -0.014 (-0.031 to +0.003)              98%                61%
prompt          +0.013 (-0.007 to +0.032)        p = 0.36      +0.043  +0.031 (+0.015 to +0.046)               2%                37%
model x prompt  -0.005 (-0.026 to +0.016)        p = 1.00      +0.008  +0.013 (-0.004 to +0.029)               0%                 1%
```

Read it from the top. The configurations differ (first line of the joint tests), and the model is what differs. The judge alone would credit the detailed prompt with a third of the differences (`Share, judge alone`). The audit shows that most of this is the judge's own taste: a bias of +0.031 on the prompt, whose interval excludes zero, and a corrected prompt effect that is not distinguishable from zero.

## Your data

A study is three things: the **grid** of factors and levels, the **judge's score** on every task and configuration, and **human ratings** on the audited tasks.

`Study.from_long` reads them from a long table, one line per task and configuration:

| Column | Holds | Rule |
| --- | --- | --- |
| `task` | the task ID | not missing, one line per task and configuration |
| one column per factor | the level, such as `"large"` | a level of the grid, every task covers every configuration |
| `judge` (or the names given in `judges=`) | the judge's score | a finite number on every line |
| `human` | the human rating | a finite number on every configuration of an audited task, missing elsewhere |
| `category` (optional, named by `category=`) | the task's category, such as its topic | constant within a task |

Human ratings may also come in a separate table with `task`, the factor columns and `human`, passed as `ratings=`. Several judges can share a study, with `judges=("judge A", "judge B")` and `ft.fit(study, "judge B")`.

If your scores are already arrays, build the study directly: `ft.Study(grid, {"judge": scores}, ratings, audited)`, with one line per task and one column per configuration in the order of `grid.configs`.

Two assumptions are yours to keep, because no check can see them in the data:

1. **The audit is a random sample of the tasks.** `ft.sample_audit(task_ids, n, seed=...)` draws one, and inside each category with `category=`.
2. **The judge is fixed before the audit** and is the same on every task.

## Reading the table

`fit` computes everything. The functions below read it in the order of Section 4.6 of the paper.

| Step | Question | Call |
| --- | --- | --- |
| 1 | Do the configurations differ at all? | `joint_tests(result)`, first line. If it does not reject, stop. |
| 2 | Which rows have an effect? | `factor_table(result)`: `effect`, `low`, `high`, `p_adj` |
| 3 | Which levels of a factor differ? | `pairwise(result, "model")` |
| 4 | Does a row differ by category? | `factor_table(result)`: `p_by_cat_adj`, with categories |
| 5 | In which categories? | `category_table(result)` |

How to read a line of the table:

- **Effect, corrected.** For a row with one contrast, the effect in the units of the score: the first level minus the second, averaged over the other factors. The band is adjusted over all the rows, and so is the test next to it, so a band excludes zero exactly when its adjusted p-value is below 0.05.
- **Judge alone.** What the judge's scores would say without the audit.
- **Judge's bias.** Judge alone minus corrected, with an ordinary 95% interval. An interval that excludes zero is a warning. To claim a bias, use the adjusted p-value, `p_bias_adj`.
- **Shares.** The part of the differences between configurations that the row carries. They are shown only when the joint test rejects. Read the effects before the shares.
- **A row with several contrasts**, such as a factor with three levels, has a test and a share but no single effect. `pairwise` compares its levels.

`factor_table(result)` holds the same numbers unrounded, in the columns listed in `ft.FACTOR_TABLE_COLUMNS`.

### A comparison between two configurations

Any comparison is one weight per configuration, summing to zero. Fixed **before** the audit, read it with `planned`, which has an ordinary interval and needs a much smaller audit. Chosen **after** looking at the ratings, read it with `comparison(result, w, tests="any")`, whose wider interval covers every comparison you could have picked.

```python
w = np.zeros(grid.K)
w[grid.config_index(("large", "detailed"))] = 1  # the candidate
w[grid.config_index(("small", "short"))] = -1  # against the one in production
print(ft.planned(study, "judge", w).round(3))
```

```text
effect         0.081
low            0.058
high           0.105
p              0.000
p_adj          0.000
judge_alone    0.099
bias           0.017
bias_low      -0.005
bias_high      0.040
dtype: float64
```

## Planning a study

A plan needs two numbers per effect, which only ratings can give, measured on a pilot (a study where every task is rated) or a previous audit:

- `sd`, the standard deviation across tasks of the human contrast. It is a difference inside a task, so it is much smaller than the standard deviation of the scores.
- `rho`, the correlation of the judge's contrast with the human one, inside tasks.

```python
inputs = ft.plan_inputs(study, "judge")
print(inputs.round(3))
```

```text
                   sd    rho  sd_gap  residual  kurtosis
model           0.134  0.644   0.103     0.011     3.083
prompt          0.119  0.615   0.097     0.009     3.989
model x prompt  0.131  0.643   0.101     0.010     2.741
```

How many tasks to audit to detect a difference of 0.02 with 80% power, with 5,000 judged tasks? Read from the band over the three rows, as a planned comparison, and without a judge:

```python
row = inputs.loc["prompt"]
print("band       :", round(float(ft.audit_size(0.02, row["sd"], row["rho"], n_t=5000, tests=3))))
print("planned    :", round(float(ft.audit_size(0.02, row["sd"], row["rho"], n_t=5000))))
print("no judge   :", round(float(ft.audit_size(0.02, row["sd"], 0.0, tests=3))))
```

```text
band       : 238
planned    : 177
no judge   : 372
```

The cheapest study for the same target, when auditing a task costs 8.0 and running and judging it costs 0.08:

```python
print(ft.budget(0.02, row["sd"], row["rho"], cost_audit=8.0, cost_judge=0.08, tests=3).round(2))
```

```text
n_a               249.42
n_t              1945.86
cost             2151.02
n_a_no_judge      372.19
cost_no_judge    2977.52
factor              0.72
dtype: float64
```

`factor` is what the judge multiplies the cost of the study by. Below one, the judge pays for itself. `cost_factor(rho, cost_ratio)` gives it directly, to compare judges. `power`, `power_joint`, `variance` and `bias_variance` give the power of a design you already have.

A pilot of a few dozen tasks gives a noisy variance, and a plan that takes it at face value misses its power about half the time. Multiply the audit by `pilot_margin(n0, kurtosis=...)`, with the `kurtosis` column of `plan_inputs` measured on the pilot (Section 5.1 of the paper).

## Errors and guarantees

Malformed input fails fast with a typed error that names the problem. Every error is a `ft.FactorTableError`, which is also a `ValueError`.

| Error | Raised when |
| --- | --- |
| `GridError` | a factor has fewer than two levels, repeats a level, or two factors share a name |
| `ShapeError` | an array or a table has the wrong shape, or a column is missing |
| `NonFiniteScoreError` | a judge score is missing or infinite, an audited task is not fully rated, a score is off the declared `scale` |
| `AuditMaskError` | the audit mask is not boolean, a task outside the audit has a rating, or the audit is too small |
| `TaskIdError` | a task repeats a configuration, misses one, or is rated without being judged |
| `CategoryError` | a category label is missing, varies within a task, or has fewer than two audited tasks |
| `UnknownNameError` | a judge, factor or category the study does not have (also a `KeyError`) |
| `PlanningInputError` | a planning input is out of range, such as a correlation above one |

A test that cannot be computed is reported as `NaN`, as the paper prescribes, with a `DegenerateVarianceWarning` that names the rows. This happens with no more audited tasks than contrasts, or with a contrast that is zero on every audited task, as with pass/fail scores when nearly every output passes. The column `nonzero` counts the audited tasks on which a row's contrasts are not all zero. A joint test needs about ten of them per contrast (Section 7.1 of the paper).

Results do not depend on the units of the scores, and a `Study` keeps read-only copies of its arrays.

## How it works

1. **Contrasts.** Each task is reduced to its contrasts: differences between configurations inside the task, as in a classical factorial ANOVA. Whatever is common to a task (an easy task, a lenient rater) cancels out.
2. **The correction.** The mean of the human contrasts over the audit is unbiased but noisy. The judge has scored every task, so it can say how the audited tasks differ from the rest, and the estimator adds that correction, with a slope learned on the other audited tasks. This is the form of Prediction-Powered Inference (Angelopoulos et al., 2023) and of Cochran's (1977) double sampling with a regression estimator: the judge never replaces the ratings, it only removes part of their noise. A useless judge gets a slope near zero and costs almost nothing.
3. **Tests.** Rows are tested with Hotelling's T-squared, the multivariate form of the F test, and intervals and p-values share one Bonferroni rule, so a band excludes zero exactly when its adjusted p-value is below 0.05.

Every function points to the section of the paper it implements:

| Step | Functions | Paper |
| --- | --- | --- |
| Describe the study | `Factor`, `Grid`, `Study`, `Study.from_long`, `sample_audit` | Section 3.1 |
| Contrasts of the grid | `contrasts` | Section 3.2 |
| Estimate | `fit` | Sections 4.1 to 4.4 |
| The table | `joint_tests`, `factor_table`, `format_table` | Sections 4.3 and 4.5 |
| Inside each category | `category_table` | Sections 4.4 and 4.5 |
| Comparisons | `planned`, `pairwise`, `comparison` | Sections 4.5 and 4.6 |
| Plan a study | `plan_inputs`, `variance`, `bias_variance`, `power`, `power_joint`, `audit_size`, `budget`, `cost_factor`, `pilot_margin` | Section 5 |

## Project structure and development

```text
src/factor_table/
    design.py        factors, grid, contrasts
    study.py         Study, Study.from_long, sample_audit
    estimation.py    the corrected estimator (fit)
    inference.py     multipliers and F tests
    tables.py        factor_table, joint_tests, category_table
    comparisons.py   planned, comparison, pairwise
    planning.py      plan_inputs and the planning formulas
    report.py        format_table
    errors.py        errors and warnings
    _validation.py   input checks
    _numerics.py     tolerances and covariances
examples/quickstart.py
scripts/sim_checks.py   the simulation checks of Appendix B of the paper
tests/                  unit, invariant, edge-case, golden and smoke tests
```

The statistical modules (`design`, `estimation`, `inference`, `tables`, `comparisons`, `planning`) hold the mathematics. Input checks live in `_validation`, and presentation in `report`.

```bash
pytest                    # the test suite, under a minute
pytest -m slow            # Monte Carlo checks of bias, coverage and level
ruff check . && ruff format --check . && mypy
python scripts/sim_checks.py        # every check of Appendix B of the paper, several minutes
python scripts/sim_checks.py 0.1    # a tenth of the audits, for a quick look
```

`tests/test_golden.py` compares every public output with those of version 0.3.0, the code the preprint was written with, so a change to the arithmetic cannot go unnoticed. Contributions are welcome: open an issue or a pull request, and keep `pytest`, `ruff` and `mypy` green.

## Citation and credits

If you use this library, please cite the preprint (metadata in [`CITATION.cff`](CITATION.cff)):

```text
Yacine Bekka (2026). Which Factor of a Compound LLM System Matters? Deployment-Side Evals with a
Judge and a Human Audit. Preprint (not peer reviewed). Zenodo. https://doi.org/10.5281/zenodo.24869690
```

The method builds on three bodies of work, which deserve the credit for its foundations:

- **Prediction-Powered Inference** (Angelopoulos et al., 2023), for combining a model's predictions on many items with gold labels on a few, without bias.
- **Double sampling**, as presented by Cochran (1977), for a cheap measurement on a large sample corrected by an expensive one on a subsample.
- **Classical factorial ANOVA**, for the decomposition of a grid of configurations into main effects and interactions.

Released under the [MIT License](LICENSE.md).
