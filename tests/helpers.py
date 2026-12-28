"""Shared builders for the tests: grids and simulated studies with a known structure."""

from __future__ import annotations

import numpy as np
import pandas as pd

import factor_table as ft

TWO_BY_TWO = ft.Grid((ft.Factor("model", ("large", "small")), ft.Factor("prompt", ("detailed", "short"))))
THREE_BY_TWO = ft.Grid((ft.Factor("model", ("small", "medium", "large")), ft.Factor("prompt", ("detailed", "short"))))
SINGLE_TWO = ft.Grid((ft.Factor("model", ("large", "small")),))
SINGLE_THREE = ft.Grid((ft.Factor("prompt", ("a", "b", "c")),))


def scores(
    grid: ft.Grid, n_tasks: int = 400, seed: int = 0, judge_noise: float = 0.08, effects: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Judge scores and human ratings on every task, ``(n_tasks, K)`` each.

    Quality is a configuration mean, plus a part common to the task, plus a part own to the output. The human
    rating is quality plus noise. The judge follows quality with slope 0.8, leans toward even configurations,
    and adds its own noise."""
    rng = np.random.default_rng(seed)
    K = grid.K
    truth = 0.6 + (np.linspace(-0.05, 0.05, K) if effects is None else effects)
    quality = truth + rng.normal(0, 0.15, (n_tasks, 1)) + rng.normal(0, 0.15, (n_tasks, K))
    judge = 0.8 * quality + np.where(np.arange(K) % 2 == 0, 0.02, 0.0) + rng.normal(0, judge_noise, (n_tasks, K))
    human = quality + rng.normal(0, 0.10, (n_tasks, K))
    return judge, human


def audit_mask(n_tasks: int, n_audited: int, seed: int = 1) -> np.ndarray:
    audited = np.zeros(n_tasks, dtype=bool)
    audited[np.random.default_rng(seed).choice(n_tasks, n_audited, replace=False)] = True
    return audited


def study(
    grid: ft.Grid = TWO_BY_TWO,
    n_tasks: int = 400,
    n_audited: int = 80,
    seed: int = 0,
    category: np.ndarray | None = None,
    **kwargs: object,
) -> ft.Study:
    """A simulated study with a random audit."""
    judge, human = scores(grid, n_tasks, seed, **kwargs)  # type: ignore[arg-type]
    audited = audit_mask(n_tasks, n_audited, seed + 1)
    return ft.Study(grid, {"judge": judge}, np.where(audited[:, None], human, np.nan), audited, category=category)


def to_long(study: ft.Study) -> pd.DataFrame:
    """The long table of a study: one line per task and configuration, tasks named t0, t1, ..."""
    lines = []
    names = study.grid.factor_names
    for t in range(study.n_tasks):
        for k, config in enumerate(study.grid.configs):
            line = {
                "task": f"t{t}",
                **dict(zip(names, config, strict=True)),
                "judge": study.judge["judge"][t, k],
                "human": study.human[t, k],
            }
            if study.category is not None:
                line["category"] = study.category[t]
            lines.append(line)
    return pd.DataFrame(lines)
