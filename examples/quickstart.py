"""Quick start: from the long table of an evaluation run to the Factor Table.

A 2 x 2 study: two models and two prompts, run on 1,000 tasks. A judge scores every output. Humans rate the
outputs of 150 tasks drawn at random. The scores are simulated so the example runs anywhere, and the judge is
given a taste for the detailed prompt, which the human audit should catch.

    python examples/quickstart.py
"""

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
