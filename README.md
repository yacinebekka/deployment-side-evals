# Deployment-side evals

Which factor of a compound LLM system matters, from a judge and a human audit.

A study is a grid of configurations run on the same tasks, a judge's score on every output, and human ratings on an audited sample of the tasks. `factor_table.py` turns it into the Factor Table of the paper *Which Factor of a Compound LLM System Matters? Deployment-Side Evals with a Judge and a Human Audit*: one line per main effect and interaction, with the corrected effect, the judge alone, the judge's bias, shares, and tests. It also holds the planning formulas of the paper: the audit needed for a power, and the split of a budget between judged and audited tasks.

https://zenodo.org/records/24869690

## Install

The library is one file. Copy `factor_table.py` next to your code, or install it from this folder:

```
pip install .
```

It needs Python 3.9 or later, with numpy, pandas and scipy.

## 1. Describe the study

Three objects describe a study.

- A `Factor` is a component that you vary, with its candidate versions (its levels).
- A `Grid` is the set of factors. A configuration is one level of each factor, and `grid.configs` lists them all, the first factor varying slowest.
- A `Study` holds the scores: one line per task, one column per configuration, in the order of `grid.configs`.

```python
import numpy as np
import pandas as pd
import factor_table as ft

grid = ft.Grid((ft.Factor("model", ("small", "medium", "large")),
                ft.Factor("prompt", ("detailed", "short")),
                ft.Factor("retriever", ("bm25", "dense"))))
print(grid.K, "configurations, starting with", grid.configs[:3])
```

```
12 configurations, starting with [('small', 'detailed', 'bm25'), ('small', 'detailed', 'dense'), ('small', 'short', 'bm25')]
```

The examples below use simulated scores, kept as an evaluation run would leave them: a long table with one line per task and configuration. The judge scores every output. The raters score the outputs of the audited tasks only.

```python
rng = np.random.default_rng(0)
n_tasks, n_audited = 2000, 200
lift = {"small": -0.05, "medium": 0.0, "large": 0.04, "detailed": 0.02, "short": -0.02, "bm25": 0.0, "dense": 0.0}
truth = np.array([0.6 + sum(lift[level] for level in config) for config in grid.configs])
quality = truth + rng.normal(0, 0.15, (n_tasks, 1)) + rng.normal(0, 0.15, (n_tasks, grid.K))
leaning = np.array([0.03 if config[1] == "detailed" else 0.0 for config in grid.configs])      # this judge prefers the detailed prompt
judge_scores = 0.8 * quality + leaning + rng.normal(0, 0.08, (n_tasks, grid.K))
ratings = quality + rng.normal(0, 0.10, (n_tasks, grid.K))
in_audit = np.isin(np.arange(n_tasks), rng.choice(n_tasks, n_audited, replace=False))            # the audit: tasks drawn at random
long = pd.DataFrame([{"task": t, "model": m, "prompt": p, "retriever": r, "judge": judge_scores[t, k],
                      "human": ratings[t, k] if in_audit[t] else np.nan}
                     for t in range(n_tasks) for k, (m, p, r) in enumerate(grid.configs)])
```

From the long table to a `Study`:

```python
wide = long.set_index(["task", "model", "prompt", "retriever"])[["judge", "human"]].unstack(["model", "prompt", "retriever"])
judge = wide["judge"][grid.configs].to_numpy()        # (tasks, configurations), columns in the order of grid.configs
human = wide["human"][grid.configs].to_numpy()        # missing outside the audit
audited = ~np.isnan(human).any(axis=1)                # True for the audited tasks

study = ft.Study(grid, {"judge": judge}, human, audited)
print(study)
```

```
Study(model(3) x prompt(2) x retriever(2); 2000 tasks, 200 audited; judges: judge)
```

What `Study` checks: the judge has a score on every task and configuration, an audited task is rated on the whole grid, and a task outside the audit has no rating. Several judges can share a study: `{"judge A": scores_a, "judge B": scores_b}`. With `scale=(0, 1)` it also checks that every score lies on the scale.

The audit must be a random sample of the tasks, and the judge must be the same on every task, fixed before the audit.

## 2. Read the table

`fit` computes everything. The functions below read it, in the reading order of the paper (Section 4.6).

```python
result = ft.fit(study, "judge")
```

### Step 1. Do the configurations differ at all?

`joint_tests` gives the joint F test over all the configurations, and the test of each factor as a whole, which takes its main effect and all its interactions together.

```python
print(ft.joint_tests(result).round(4))
```

```
                    contrasts        F       p  p_adj  nonzero
all configurations         11  20.6706  0.0000    0.0      200
factor: model               8  23.1782  0.0000    0.0      200
factor: prompt              6  11.6894  0.0000    0.0      200
factor: retriever           6   0.7593  0.6027    1.0      200
```

Read the first line first. If it does not reject, stop: the audit does not show that the configurations differ. The tests of the factors are adjusted over the factors (`p_adj`). Here the model and the prompt matter and the retriever does not.

### Step 2. Which rows have an effect?

`factor_table` has one line per main effect and interaction. `format_table` prints it as the paper does.

```python
table = ft.factor_table(result)
print(ft.format_table(table).to_string())
```

```
                             Effect, corrected (band) Test of the row Judge alone    Judge's bias (interval) Share, corrected Share, judge alone
model                                     2 contrasts       p < 0.001                              p < 0.001              74%                46%
prompt                      +0.046 (+0.031 to +0.062)       p < 0.001      +0.063  +0.017 (+0.006 to +0.028)              25%                54%
retriever                   -0.008 (-0.023 to +0.007)        p = 1.00      +0.003  +0.011 (+0.000 to +0.022)               0%                 0%
model x prompt                            2 contrasts        p = 1.00                               p = 0.38               0%                 0%
model x retriever                         2 contrasts        p = 1.00                               p = 0.67               0%                 0%
prompt x retriever          -0.002 (-0.017 to +0.012)        p = 1.00      +0.000  +0.002 (-0.008 to +0.012)               0%                 0%
model x prompt x retriever                2 contrasts        p = 1.00                               p = 0.76               0%                 0%
```

How to read a line:

- **Effect, corrected.** For a row with one contrast, the effect in the units of the score: the first level minus the second, averaged over the other factors. `prompt` is "detailed minus short". The interval is a band adjusted over all the rows, and the test next to it is adjusted the same way, so a band excludes zero exactly when its p-value is below 0.05.
- **Judge alone.** What you would read from the judge's scores without the audit.
- **Judge's bias.** Judge alone minus corrected, with an ordinary 95% interval. Here the judge overstates the prompt by 0.017, because it prefers the detailed prompt. An interval that excludes zero is a warning. To claim a bias, use the adjusted p-value, `p_bias_adj`. The retriever shows why: its interval just excludes zero, the simulation put no bias there, and its adjusted p-value is 0.31.
- **Shares.** The part of the differences between configurations that the row carries, corrected and under the judge alone. They are shown only when the joint test of step 1 rejects. Read the effects before the shares.
- **A row with several contrasts**, such as `model` with its three levels, has a test and a share and no single effect. Step 3 reads it.

`factor_table(result)` holds the same numbers unrounded, with these columns:

| Column | Meaning |
| --- | --- |
| `contrasts` | number of contrasts of the row |
| `effect`, `low`, `high` | corrected effect and its band over the rows, for a row with one contrast |
| `p`, `p_adj` | test of the row, raw and adjusted over the rows |
| `judge_alone` | the effect from the judge's scores alone |
| `bias`, `bias_low`, `bias_high` | judge alone minus corrected, with an ordinary interval |
| `p_bias`, `p_bias_adj` | test of the judge's bias, raw and adjusted over the rows |
| `share`, `share_judge` | share of the row, corrected and under the judge alone |
| `nonzero` | audited tasks on which the contrasts of the row are not all zero |

### Step 3. Which levels of a factor differ?

For a factor with three levels or more, `pairwise` compares its levels two by two, averaged over the other factors. The intervals and `p_adj` are adjusted over the pairs.

```python
print(ft.pairwise(result, "model").round(3))
```

```
                effect    low   high    p  p_adj  judge_alone
small - medium  -0.047 -0.064 -0.030  0.0    0.0       -0.042
small - large   -0.098 -0.115 -0.080  0.0    0.0       -0.071
medium - large  -0.051 -0.069 -0.032  0.0    0.0       -0.029
```

### A comparison between two configurations

Any comparison is one weight per configuration, summing to zero. How you chose it decides how it is read.

```python
w = np.zeros(grid.K)
w[grid.configs.index(("large", "detailed", "dense"))] = 1       # the candidate
w[grid.configs.index(("small", "short", "bm25"))] = -1          # against the one in production

print(ft.planned(study, "judge", w).round(3))                   # fixed before the audit
```

```
effect         0.152
low            0.122
high           0.181
p              0.000
p_adj          0.000
judge_alone    0.132
bias          -0.019
bias_low      -0.048
bias_high      0.009
dtype: float64
```

- **Fixed before the audit:** `planned`. It has an ordinary interval, and a weight of its own for the judge. With several planned comparisons, pass their number as `tests=`.
- **Chosen after looking at the ratings:** `comparison(result, w, tests="any")`. Its interval is wider, because it covers every comparison that you could have picked.

A planned comparison needs a much smaller audit than the same effect read from the band, so it is worth fixing the comparison that matters before the audit.

### With categories of tasks

If the tasks fall into known categories (topic, language, source), pass one label per task. The audit is then taken as drawn at random inside each category, and every category needs audited tasks.

```python
category = rng.choice(["finance", "legal", "support"], n_tasks, p=[0.5, 0.3, 0.2])
by_category = ft.fit(ft.Study(grid, {"judge": judge}, human, audited, category=category), "judge")

table = ft.factor_table(by_category)                             # the rows on average over the categories
print(table[["effect", "low", "high", "p_adj", "p_by_cat_adj"]].round(3))
```

```
                            effect    low   high  p_adj  p_by_cat_adj
model                          NaN    NaN    NaN    0.0         1.000
prompt                       0.046  0.030  0.061    0.0         0.396
retriever                   -0.008 -0.024  0.007    1.0         1.000
model x prompt                 NaN    NaN    NaN    1.0         1.000
model x retriever              NaN    NaN    NaN    1.0         1.000
prompt x retriever          -0.002 -0.017  0.013    1.0         1.000
model x prompt x retriever     NaN    NaN    NaN    1.0         1.000
```

`p_by_cat_adj` tests whether a row is the same in every category. When it rejects, read that row inside each category with `category_table`. Here no row rejects, and the call is shown for the prompt:

```python
print(ft.category_table(by_category).loc["prompt", ["effect", "low", "high", "p_adj"]].round(3))
```

```
          effect    low   high  p_adj
category                             
finance    0.046  0.027  0.065  0.000
legal      0.061  0.036  0.087  0.000
support    0.021 -0.011  0.053  0.337
```

`pairwise(by_category, "model", category="legal")` and `planned(..., category="legal")` read the levels of a factor and a planned comparison inside one category.

## 3. Plan a study

A plan answers three questions before the audit: how many tasks to audit, how many to judge, and whether a judge is worth its cost. The formulas are those of Section 5 of the paper.

### What a plan needs

Two numbers per effect, which only ratings can give. Measure them on a pilot, or on a previous audit.

- `sd`: the standard deviation across tasks of the human contrast. It is a difference inside a task, so it is not the standard deviation of the scores.
- `rho`: the correlation of the judge's contrast with the human one, inside tasks. It is usually well below the agreement of the judge with the raters across systems.

```python
inputs = ft.plan_inputs(study, "judge")       # one line per row with one contrast, in the units of the score
print(inputs.round(3))
```

```
                       sd    rho  sd_gap  residual  kurtosis
prompt              0.097  0.593   0.080     0.006     2.667
retriever           0.104  0.673   0.077     0.006     3.868
prompt x retriever  0.101  0.699   0.073     0.005     2.918
```

A pilot is a study in which every task is rated: build it as in section 1, with `audited` true everywhere. For a factor with three levels or more, plan on the pair of levels that matters, with `weights=`:

```python
level = np.array([config[0] for config in grid.configs])
large_minus_small = (level == "large") / (level == "large").sum() - (level == "small") / (level == "small").sum()
pair = ft.plan_inputs(study, "judge", weights=large_minus_small).loc["comparison"]
```

### The audit for a power

`audit_size` gives the audited tasks needed to detect a difference `delta` with a given power (80% unless you say otherwise), when `n_t` tasks are judged. `tests` says how the effect will be read: the number of rows of the table for a row read from its band, 1 for a planned comparison, the number of pairs for `pairwise`. `rho=0` is the audit without a judge.

```python
rows = len(result.rows)                       # 7 rows in this table
row = inputs.loc["prompt"]
print("read from the band :", round(float(ft.audit_size(0.02, row["sd"], row["rho"], n_t=5000, tests=rows))))
print("planned comparison :", round(float(ft.audit_size(0.02, row["sd"], row["rho"], n_t=5000))))
print("band, no judge     :", round(float(ft.audit_size(0.02, row["sd"], 0, tests=rows))))
print("large minus small  :", round(float(ft.audit_size(0.05, pair["sd"], pair["rho"], n_t=5000, tests=3))))
```

```
read from the band : 195
planned comparison : 122
band, no judge     : 295
large minus small  : 40
```

The result is infinite when `n_t` judged tasks cannot reach the target whatever the audit: judge more tasks.

### The power of a design

For given numbers of audited and judged tasks, `variance` is the variance of the estimate and `power` the chance to detect `delta`.

```python
v = ft.variance(row["sd"], row["rho"], n_a=150, n_t=5000)
print("power, read from the band:", round(float(ft.power(0.02, v, n_a=150, tests=rows)), 2))
print("power, planned comparison:", round(float(ft.power(0.02, v, n_a=150)), 2))

v_bias = ft.bias_variance(row["sd"], row["rho"], row["sd_gap"], n_a=150, n_t=5000)
print("power to detect a judge's bias of 0.02:", round(float(ft.power(0.02, v_bias, n_a=150)), 2))
```

```
power, read from the band: 0.65
power, planned comparison: 0.87
power to detect a judge's bias of 0.02: 0.87
```

`power_joint(ss, variance, d, n_a)` is the same for a test of `d` contrasts together: a row with several contrasts, a factor as a whole, or all the configurations. `ss` is the sum of squares to detect and `variance` the variance of the estimate of each contrast, on the same scale.

### A budget

`budget` gives the cheapest study that detects `delta` with a given power, from the cost of auditing a task and the cost of running and judging it.

```python
plan = ft.budget(0.02, row["sd"], row["rho"], cost_audit=8.0, cost_judge=0.08, tests=rows)
print(plan.round(2))
```

```
n_a               205.41
n_t              1511.83
cost             1764.20
n_a_no_judge      294.97
cost_no_judge    2359.76
factor              0.75
dtype: float64
```

`factor` is what the judge multiplies the cost of the study by. Below one, the judge pays for itself. `cost_factor(rho, cost_ratio)` gives it directly, to compare judges: a judge that costs 1% of an audited task pays for itself when its `rho` is above 0.20, and one that costs 10% when it is above 0.57.

For the most power from a fixed budget, keep the same ratio of judged to audited tasks:

```python
money = 1000.0
ratio = plan["n_t"] / plan["n_a"]
n_a = money / (8.0 + 0.08 * ratio)
n_t = ratio * n_a
power = ft.power(0.02, ft.variance(row["sd"], row["rho"], n_a, n_t), n_a, tests=rows)
print(round(n_a), "audited,", round(n_t), "judged, power", round(float(power), 2))
```

```
116 audited, 857 judged, power 0.47
```

### An allowance for the pilot

A pilot of a few dozen tasks gives a noisy variance, and a plan that takes it at face value misses its power about half of the time. Multiply the audit by `pilot_margin`, and by `(n0 - 1) / (n0 - 2)`, which turns the variance of the pilot into the residual mean square that the paper uses:

```python
n0 = 30                                                          # tasks in the pilot. Here, suppose the inputs above came from one
audit = float(ft.audit_size(0.02, row["sd"], row["rho"], n_t=5000, tests=rows))
print("allowance, scores close to normal:", round(ft.pilot_margin(n0), 2))
print("allowance, pass/fail scores      :", round(ft.pilot_margin(n0, 0.90, kurtosis=6.0), 2))
print("audit to plan:", round(audit * ft.pilot_margin(n0, kurtosis=row["kurtosis"]) * (n0 - 1) / (n0 - 2)), "where the pilot alone says", round(audit))
```

```
allowance, scores close to normal: 1.3
allowance, pass/fail scores      : 1.96
audit to plan: 262 where the pilot alone says 195
```

Pass the `kurtosis` column of `plan_inputs`, measured on the pilot. With pass/fail scores, ask for 0.90 as in the second line (Section 5.1 of the paper). A previous audit in the place of a pilot needs no allowance of this size.

## When a test is missing

A p-value is missing (`NaN`), and the shares are not shown, when a test cannot be computed: no more audited tasks than contrasts, a contrast that is zero on every audited task, or a contrast that repeats another. This happens with pass/fail scores when nearly every output passes, or nearly every output fails.

The column `nonzero` counts the audited tasks on which the contrasts of a test are not all zero. With pass/fail scores, a joint test needs about ten of them per contrast (Section 7.1 of the paper). The tests of single rows and the band do not need as many.

## Functions and the paper

| Step | Function | Paper |
| --- | --- | --- |
| Describe the study | `Factor`, `Grid`, `Study` | Section 3.1 |
| Contrasts of the grid | `contrasts` | Section 3.2 |
| Estimate | `fit` | Sections 4.1 to 4.4 |
| The table | `joint_tests`, `factor_table`, `format_table` | Sections 4.3 and 4.5 |
| Inside each category | `category_table` | Sections 4.4 and 4.5 |
| Comparisons | `planned`, `pairwise`, `comparison` | Sections 4.5 and 4.6 |
| Plan a study | `plan_inputs`, `variance`, `bias_variance`, `power`, `power_joint`, `audit_size`, `budget`, `cost_factor`, `pilot_margin` | Section 5 |

Every p-value has an adjusted twin, `p_adj`, over the family it is read in (Section 4.5). An interval excludes zero exactly when `p_adj` is below 0.05.

## Simulation checks

```
python sim_checks.py                 # every check of Appendix B of the paper, several minutes
python sim_checks.py 0.1             # a tenth of the audits, for a quick look
```

The checks draw studies from a population whose truth is known, run the library on them, and print the figures that the paper quotes: bias, coverage of the intervals and of the band, level and power of the tests, rows by category, the power formulas against the rejection rate of the estimator, plans made from a pilot, the budget formula against a numerical search, pass/fail scores, pilots drawn from tasks, and a comparison planned before the audit. A line starts with `ok` when the figure is where the theory puts it, within Monte Carlo error, and with `LOOK` when it is not. `sim_checks_output.txt` is the output of the full run that the paper quotes.
