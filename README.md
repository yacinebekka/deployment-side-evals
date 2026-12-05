# Deployment-side evals

Which factor of a compound LLM system matters, from a judge and a human audit.

A study is a grid of configurations run on the same tasks, a judge's score on every output, and human ratings on an audited sample of the tasks. `factor_table.py` turns it into the Factor Table of the paper *Which Factor Matters? A Table of Effects for Compound LLM Systems from a Judge and a Human Audit*: one line per main effect and interaction, with the corrected effect and its band, the judge alone, the judge's bias, shares, and tests.

## Install

The library is one file. Copy `factor_table.py` next to your code, or install it from this folder:

```
pip install .
```

It needs Python 3.9 or later, with numpy, pandas and scipy.

## Example

```python
import numpy as np
import factor_table as ft

grid = ft.Grid((ft.Factor("model", ("large", "small")), ft.Factor("prompt", ("detailed", "short"))))

# Scores: one line per task, one column per configuration, in the order of grid.configs.
rng = np.random.default_rng(0)
n_tasks, n_audited = 1000, 100
quality = 0.6 + np.array([0.06, 0.03, 0.0, -0.03]) + rng.normal(0, 0.15, (n_tasks, 1)) + rng.normal(0, 0.15, (n_tasks, grid.K))
judge = 0.8 * quality + np.array([0.04, 0.0, 0.04, 0.0]) + rng.normal(0, 0.08, (n_tasks, grid.K))   # leans toward the detailed prompt
audited = np.isin(np.arange(n_tasks), rng.permutation(n_tasks)[:n_audited])
human = np.where(audited[:, None], quality + rng.normal(0, 0.1, (n_tasks, grid.K)), np.nan)        # ratings on the audit only

study = ft.Study(grid, {"judge": judge}, human, audited)
result = ft.fit(study, "judge")
print(ft.joint_tests(result))                       # do the configurations differ at all?
print(ft.format_table(ft.factor_table(result)))     # the table, as the paper prints it
print(ft.pairwise(result, "model"))                 # levels of a factor, two by two
```

With categories of tasks, pass `category=` to `Study` (one label per task, the audit drawn inside each category) and read `ft.category_table(result)`.

## Planning a study

The formulas of Section 5 of the paper. A plan needs two numbers per effect, measured on a pilot or on a previous audit: the standard deviation across tasks of the human contrast, and the correlation of the judge's contrast with it.

```python
inputs = ft.plan_inputs(study, "judge")                                  # sd, rho and sd_gap of each row with one contrast
rows = len(inputs)
# audited tasks to detect a difference of 0.03 with 80% power, when 5,000 tasks are judged
print(inputs.assign(read_off_the_band=ft.audit_size(0.03, inputs["sd"], inputs["rho"], n_t=5000, tests=rows),
                    planned_comparison=ft.audit_size(0.03, inputs["sd"], inputs["rho"], n_t=5000),
                    no_judge=ft.audit_size(0.03, inputs["sd"], 0, tests=rows)).round(2))
# the cheapest study when auditing a task costs 8 and judging it 0.08
print(ft.budget(0.03, inputs.loc["model", "sd"], inputs.loc["model", "rho"], cost_audit=8, cost_judge=0.08, tests=rows).round(2))
print(ft.pilot_margin(n0=30))                                            # allowance for a pilot of 30 tasks
```

`variance`, `bias_variance`, `power`, `power_joint` and `cost_factor` are displays (6) and (9) and the power of each test.

## Functions and the paper

| Step | Function | Paper |
| --- | --- | --- |
| Describe the study | `Factor`, `Grid`, `Study` | Section 3.1 |
| Contrasts of the grid | `contrasts` | Section 3.2 |
| Estimate | `fit` | Sections 4.1 to 4.4 |
| The table | `joint_tests`, `factor_table`, `format_table` | Sections 4.3 and 4.5 |
| Inside each category | `category_table` | Sections 4.4 and 4.5 |
| Comparisons | `comparison`, `pairwise` | Section 4.5 |
| Plan a study | `plan_inputs`, `variance`, `bias_variance`, `power`, `power_joint`, `audit_size`, `budget`, `cost_factor`, `pilot_margin` | Section 5 |

Every p-value has an adjusted twin, `p_adj`, over the family it is read in (Section 4.5). An interval excludes zero exactly when `p_adj` is below 0.05.

## Simulation checks

```
python simulation_checks.py          # every check of Appendix B of the paper, a few minutes
python simulation_checks.py 0.1      # a tenth of the audits, for a quick look
```

The checks draw studies from a population whose truth is known, run the library on them, and print the figures that the paper quotes: bias, coverage of the intervals and of the band, level and power of the tests, rows by category, the power formulas against the rejection rate of the estimator, plans made from a pilot, and the budget formula against a numerical search. A line starts with `ok` when the figure is where the theory puts it, within Monte Carlo error, and with `LOOK` when it is not.
