"""The data of a study (Section 3.1), how to build them from an evaluation run, and how to draw the audit.

A study is a grid of configurations run on the same tasks, a judge's score on every output, and human ratings on
an audited sample of the tasks. ``Study`` holds them as arrays with one line per task and one column per
configuration, in the order of ``grid.configs``. ``Study.from_long`` builds it from the long table that an
evaluation run usually leaves, with one line per task and configuration.

Two assumptions of the method are the user's to keep, because no check can see them in the data:

* the audit is a random sample of the tasks (inside each category, when there are categories). ``sample_audit``
  draws one.
* the judge is the same on every task, and is fixed before the audit.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from . import _validation as check
from .design import Grid
from .errors import AuditMaskError, CategoryError, NonFiniteScoreError, ShapeError, TaskIdError

__all__ = ["Study", "sample_audit"]


def _read_only(array: np.ndarray) -> np.ndarray:
    array.setflags(write=False)
    return array


@dataclass(frozen=True, eq=False)
class Study:
    """The scores of a study. Lines are tasks, columns are configurations in the order of ``grid.configs``.

    Parameters
    ----------
    grid
        The factors and their levels.
    judge
        Judge name to its ``(tasks, configurations)`` scores, finite on every task and configuration. Several
        judges can share a study: ``{"judge A": scores_a, "judge B": scores_b}``.
    human
        ``(tasks, configurations)`` human ratings, finite on the audited tasks and NaN on every other task.
    audited
        ``(tasks,)`` booleans: is the task in the audit. All tasks may be audited, as in a pilot.
    category
        Optional ``(tasks,)`` labels, such as the topic or the language of a task. The audit is then taken as
        drawn at random inside each category, and every category needs at least two audited tasks.
    scale
        Optional ``(lowest, highest)`` possible score. When given, every score and rating is checked against it.
    task_ids
        Optional ID of each task, one per line and without repeats. ``from_long`` fills it in, so results can be
        traced back to the tasks of the evaluation run.

    The study keeps read-only copies of the arrays, so changing the arrays you passed in does not change it.
    """

    grid: Grid
    judge: Mapping[str, np.ndarray]
    human: np.ndarray
    audited: np.ndarray
    category: np.ndarray | None = None
    scale: tuple[float, float] | None = None
    task_ids: pd.Index | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.grid, Grid):
            raise ShapeError("grid must be a Grid")
        human = check.as_score_matrix("human", self.human, self.grid.K)
        n_tasks = human.shape[0]
        if not isinstance(self.judge, Mapping):
            raise ShapeError("judge must map each judge's name to its scores, such as {'judge': scores}")
        judges = {
            name: check.as_score_matrix(f"judge {name!r}", scores, self.grid.K) for name, scores in self.judge.items()
        }
        check.check_judges(judges, human.shape)
        audited = check.as_audit_mask(self.audited, n_tasks)
        check.check_ratings(human, audited)
        category = None if self.category is None else check.as_categories(self.category, n_tasks, audited)
        if self.scale is not None:
            check.check_scale(self.scale, human, audited, judges)
        task_ids = None if self.task_ids is None else check.as_task_ids(self.task_ids, n_tasks)

        set_field = object.__setattr__  # the dataclass is frozen: fields are set once, here
        set_field(self, "human", _read_only(human))
        set_field(self, "judge", MappingProxyType({name: _read_only(s) for name, s in judges.items()}))
        set_field(self, "audited", _read_only(audited))
        set_field(self, "category", None if category is None else _read_only(category))
        set_field(self, "task_ids", task_ids)

    @property
    def n_tasks(self) -> int:
        """The number of sampled tasks, audited or not."""
        return int(self.human.shape[0])

    @property
    def n_audited(self) -> int:
        """The number of audited tasks."""
        return int(self.audited.sum())

    def __repr__(self) -> str:
        grid = " x ".join(f"{f.name}({len(f.levels)})" for f in self.grid.factors)
        return f"Study({grid} | {self.n_tasks} tasks, {self.n_audited} audited | judges: {', '.join(self.judge)})"

    @classmethod
    def from_long(
        cls,
        judged: pd.DataFrame,
        grid: Grid,
        *,
        ratings: pd.DataFrame | None = None,
        task: str = "task",
        judges: Sequence[str] = ("judge",),
        human: str = "human",
        category: str | None = None,
        scale: tuple[float, float] | None = None,
    ) -> Study:
        """Build a study from a long table: one line per task and configuration.

        Parameters
        ----------
        judged
            One line per task and configuration, with a column ``task``, one column per factor of the grid
            (named like the factor, holding its level), and one column per judge in ``judges``. If ``ratings``
            is not given, it also holds the human rating in column ``human``, missing outside the audit.
        grid
            The factors and the order of their levels. It is required because the order of the levels sets the
            sign of the effects ("first level minus second").
        ratings
            Optional separate table of human ratings, with ``task``, the factor columns and ``human``, holding
            the audited tasks only. Every task it names must appear in ``judged``.
        category
            Optional column of ``judged`` holding the category of each task. It must be constant within a task.
        scale
            Optional ``(lowest, highest)`` possible score, passed on to ``Study``.

        Tasks keep the order of their first appearance in ``judged``. The lines of ``study.human`` and of the
        score arrays follow it, and ``study.task_ids`` gives the task ID of each line.

        Raises
        ------
        ShapeError
            A column is missing.
        TaskIdError
            A task appears twice on a configuration, misses a configuration, or is rated without being judged.
        NonFiniteScoreError, AuditMaskError, CategoryError
            As for ``Study``.
        """
        factors = grid.factor_names
        judges = list(judges)
        needed = [task, *factors, *judges] + ([human] if ratings is None else []) + ([category] if category else [])
        _require_columns("judged", judged, needed)
        tasks, task_index, config_index = _locate(judged, grid, task, "judged")

        scores = {name: _to_matrix(judged[name], task_index, config_index, len(tasks), grid.K) for name in judges}
        for name, matrix in scores.items():
            if np.isnan(matrix).any():
                raise NonFiniteScoreError(f"judge column {name!r} has missing values")

        if ratings is None:
            rating_matrix = _to_matrix(judged[human], task_index, config_index, len(tasks), grid.K)
        else:
            _require_columns("ratings", ratings, [task, *factors, human])
            rated_tasks, rated_index, rated_config = _locate(ratings, grid, task, "ratings", complete=True)
            position = pd.Index(tasks)
            unknown = rated_tasks[position.get_indexer(rated_tasks) < 0]
            if len(unknown):
                raise TaskIdError(f"ratings name tasks that were not judged: {check._first(unknown.tolist())}")
            rows = position.get_indexer(rated_tasks)[rated_index]
            rating_matrix = _to_matrix(ratings[human], rows, rated_config, len(tasks), grid.K)
            if np.isnan(rating_matrix[np.unique(rows)]).any():
                raise NonFiniteScoreError(f"rating column {human!r} has missing values for rated tasks")

        rated_cells = ~np.isnan(rating_matrix)
        partial = rated_cells.any(axis=1) & ~rated_cells.all(axis=1)
        if partial.any():
            counts = rated_cells.sum(axis=1)[partial]
            examples = [
                f"{t!r} ({c} of {grid.K})"
                for t, c in zip(tasks[partial][:5].tolist(), counts[:5].tolist(), strict=True)
            ]
            raise AuditMaskError(
                "an audited task must be rated on every configuration. "
                f"Rated configurations per task: {', '.join(examples)}"
            )
        audited = rated_cells.all(axis=1)

        labels = None
        if category is not None:
            per_task = judged.groupby(task_index)[category].nunique(dropna=False)
            mixed = per_task.index[per_task > 1]
            if len(mixed):
                raise CategoryError(
                    f"the category must be constant within a task. It varies for {check._first(tasks[mixed].tolist())}"
                )
            labels = judged.groupby(task_index)[category].first().sort_index().to_numpy()

        return cls(
            grid, scores, rating_matrix, audited, category=labels, scale=scale, task_ids=pd.Index(tasks, name=task)
        )


def _require_columns(table: str, frame: pd.DataFrame, columns: Sequence[str]) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise ShapeError(f"{table} must be a pandas DataFrame")
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ShapeError(f"{table} lacks the column(s) {missing}. It has {list(frame.columns)}")


def _locate(
    frame: pd.DataFrame, grid: Grid, task: str, table: str, complete: bool = True
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The distinct tasks of a long table, and for each line its task position and configuration column.

    Checks that task IDs are present, that every level belongs to the grid, that no task repeats a
    configuration, and (with ``complete``) that every task covers every configuration."""
    if frame[task].isna().any():
        raise TaskIdError(f"{table} has lines without a task ID")
    tasks = pd.unique(frame[task])
    task_index = pd.Index(tasks).get_indexer(frame[task])

    config_index = np.zeros(len(frame), dtype=int)
    for j, factor in enumerate(grid.factors):
        position = {level: i for i, level in enumerate(factor.levels)}
        values = frame[factor.name]
        unknown = sorted({repr(v) for v in values if v not in position})
        if unknown:
            raise TaskIdError(
                f"{table}: column {factor.name!r} holds value(s) {', '.join(unknown[:5])} that are not "
                f"levels of the factor ({list(factor.levels)})"
            )
        stride = int(np.prod(grid.shape[j + 1 :]))  # the first factor varies slowest in grid.configs
        config_index += stride * values.map(position).to_numpy(dtype=int)

    cells = task_index * grid.K + config_index
    unique_cells, counts = np.unique(cells, return_counts=True)
    if (counts > 1).any():
        repeated = sorted({tasks[c // grid.K] for c in unique_cells[counts > 1]}, key=str)
        raise TaskIdError(
            f"{table} has several lines for the same task and configuration, for tasks {check._first(repeated)}"
        )
    if complete:
        per_task = np.bincount(task_index, minlength=len(tasks))
        incomplete = per_task < grid.K
        if incomplete.any():
            examples = [
                f"{t!r} ({n} of {grid.K})"
                for t, n in zip(tasks[incomplete][:5].tolist(), per_task[incomplete][:5].tolist(), strict=True)
            ]
            raise TaskIdError(
                f"{table}: every task must cover every configuration of the grid. "
                f"Configurations per task: {', '.join(examples)}"
            )
    return np.asarray(tasks, dtype=object), task_index, config_index


def _to_matrix(values: pd.Series, rows: np.ndarray, columns: np.ndarray, n_tasks: int, n_configs: int) -> np.ndarray:
    """Scatter a column of a long table into a ``(tasks, configurations)`` array, NaN where nothing is given."""
    try:
        numbers = pd.to_numeric(values).to_numpy(dtype=float)
    except (TypeError, ValueError):
        raise ShapeError(f"column {values.name!r} must hold numbers") from None
    matrix = np.full((n_tasks, n_configs), np.nan)
    matrix[rows, columns] = numbers
    return matrix


def sample_audit(
    task_ids: npt.ArrayLike,
    n: int | Mapping[Hashable, int],
    *,
    seed: int | np.random.Generator,
    category: npt.ArrayLike | None = None,
) -> np.ndarray:
    """Draw the tasks to audit, at random, so that the audit meets the assumption of the method.

    Parameters
    ----------
    task_ids
        One ID per task, without repeats.
    n
        Without categories, the number of tasks to audit. With categories, a mapping from each category to the
        number of its tasks to audit.
    seed
        A seed or a numpy random generator. Record it with the study, so that the audit can be traced.
    category
        Optional category of each task, aligned with ``task_ids``. The audit is then drawn inside each category.

    Returns
    -------
    The IDs of the tasks to audit, in the order of ``task_ids``.
    """
    ids = np.asarray(task_ids, dtype=object)
    if ids.ndim != 1:
        raise TaskIdError("task_ids must be a flat sequence of IDs")
    if len(pd.unique(ids)) != len(ids):
        raise TaskIdError("task_ids repeats some IDs. Pass one ID per task")
    rng = np.random.default_rng(seed)
    chosen = np.zeros(len(ids), dtype=bool)
    if category is None:
        if isinstance(n, Mapping):
            raise AuditMaskError("n is a mapping by category, but no category was given")
        _check_count(n, len(ids), "the tasks")
        chosen[rng.choice(len(ids), int(n), replace=False)] = True
        return ids[chosen]
    labels = np.asarray(category, dtype=object)
    if labels.shape != ids.shape:
        raise CategoryError(f"category needs one label per task ({len(ids)}), got shape {labels.shape}")
    if not isinstance(n, Mapping):
        raise AuditMaskError("with categories, n must map each category to the number of its tasks to audit")
    present = list(pd.unique(labels))
    missing = [label for label in present if label not in n]
    if missing:
        raise AuditMaskError(f"n gives no audit size for the categories {check._first(missing)}")
    unknown = [label for label in n if label not in present]
    if unknown:
        raise AuditMaskError(f"n names categories that no task has: {check._first(unknown)}")
    for label in present:
        members = np.flatnonzero(labels == label)
        _check_count(n[label], len(members), f"category {label!r}")
        chosen[rng.choice(members, int(n[label]), replace=False)] = True
    return ids[chosen]


def _check_count(count: Any, available: int, where: str) -> None:
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or not 2 <= count <= available:
        raise AuditMaskError(f"the audit of {where} must be a whole number between 2 and {available}, got {count!r}")
