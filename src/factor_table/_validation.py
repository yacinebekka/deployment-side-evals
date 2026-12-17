"""Input checks. Each function raises a typed error with a message that names the offending item.

These checks hold no statistics. They make sure that the data meet the assumptions of the method before any
number is computed, so that a mistake in an evaluation pipeline fails loudly instead of producing a wrong table.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from .errors import (
    AuditMaskError,
    CategoryError,
    NonFiniteScoreError,
    PlanningInputError,
    ShapeError,
    TaskIdError,
    UnknownNameError,
)


def _first(items: Iterable[Any], limit: int = 5) -> str:
    """A short list for an error message: the first few items, and how many there are."""
    items = list(items)
    shown = ", ".join(repr(i) for i in items[:limit])
    return shown + (f", ... ({len(items)} in all)" if len(items) > limit else "")


# ---------------------------------------------------------------------------------------------------------------
# Scores, ratings and audit
# ---------------------------------------------------------------------------------------------------------------
def as_score_matrix(name: str, values: npt.ArrayLike, n_configs: int) -> np.ndarray:
    """A float copy of a ``(tasks, configurations)`` array, checked for shape."""
    try:
        matrix = np.array(values, dtype=float)
    except (TypeError, ValueError) as error:
        raise ShapeError(f"{name} must be numeric: {error}") from None
    if matrix.ndim != 2:
        raise ShapeError(f"{name} needs one line per task and one column per configuration, got shape {matrix.shape}")
    if matrix.shape[1] != n_configs:
        raise ShapeError(f"{name} needs one column per configuration ({n_configs}), got {matrix.shape[1]}")
    return matrix


def check_judges(judges: Mapping[str, np.ndarray], shape: tuple[int, int]) -> None:
    """Every judge scores every task on every configuration with a finite number."""
    if not judges:
        raise ShapeError("a study needs the scores of at least one judge")
    for name, scores in judges.items():
        if not isinstance(name, str):
            raise ShapeError(f"judge names must be strings, got {name!r}")
        if scores.shape != shape:
            raise ShapeError(f"judge {name!r} has shape {scores.shape}, the ratings have {shape}")
        bad = ~np.isfinite(scores)
        if bad.any():
            task, config = np.argwhere(bad)[0]
            raise NonFiniteScoreError(
                f"judge {name!r} needs a finite score on every task and configuration. "
                f"{int(bad.sum())} are missing or infinite, the first on line {task}, column {config}"
            )


def as_audit_mask(audited: npt.ArrayLike, n_tasks: int) -> np.ndarray:
    """A boolean copy of the audit mask, checked for type and length."""
    mask = np.array(audited)
    if mask.dtype != bool:
        raise AuditMaskError(
            f"audited needs one boolean per task, got dtype {mask.dtype}. "
            "Pass a boolean array, for example ratings_present.astype(bool)"
        )
    if mask.shape != (n_tasks,):
        raise AuditMaskError(f"audited needs one boolean per task ({n_tasks}), got shape {mask.shape}")
    return mask


def check_ratings(human: np.ndarray, audited: np.ndarray) -> None:
    """Audited tasks are rated on the full grid with finite numbers, other tasks are not rated at all."""
    rated = human[audited]
    bad = ~np.isfinite(rated)
    if bad.any():
        lines = np.flatnonzero(audited)[bad.any(axis=1)]
        raise NonFiniteScoreError(
            f"an audited task must be rated on every configuration with a finite number. "
            f"Lines {_first(lines.tolist())} are not"
        )
    stray = ~np.isnan(human[~audited]).all(axis=1)
    if stray.any():
        lines = np.flatnonzero(~audited)[stray]
        raise AuditMaskError(
            f"a task outside the audit has a rating: lines {_first(lines.tolist())}. "
            "Either mark them as audited or remove their ratings"
        )
    if audited.sum() < 2:
        raise AuditMaskError(f"the audit needs at least two tasks, got {int(audited.sum())}")


def as_categories(category: npt.ArrayLike, n_tasks: int, audited: np.ndarray) -> np.ndarray:
    """A copy of the category labels: one per task, none missing, at least two audited tasks in each category."""
    labels = np.array(category)
    if labels.shape != (n_tasks,):
        raise CategoryError(f"category needs one label per task ({n_tasks}), got shape {labels.shape}")
    missing = pd.isna(labels)
    if missing.any():
        raise CategoryError(f"category labels are missing on lines {_first(np.flatnonzero(missing).tolist())}")
    try:
        names, counts = np.unique(labels[audited], return_counts=True)
        all_names = np.unique(labels)
    except TypeError:
        raise CategoryError("category labels must be of one comparable type, such as all strings") from None
    audited_in = dict(zip(names.tolist(), counts.tolist(), strict=True))
    short = [name for name in all_names.tolist() if audited_in.get(name, 0) < 2]
    if short:
        raise CategoryError(f"each category needs at least two audited tasks. Too few in {_first(short)}")
    return labels


def check_scale(
    scale: tuple[float, float], human: np.ndarray, audited: np.ndarray, judges: Mapping[str, np.ndarray]
) -> None:
    """Every score and every rating lies on the declared scale."""
    low, high = scale
    if not low < high:
        raise NonFiniteScoreError(f"scale must be (lowest, highest) with lowest < highest, got {scale}")

    def outside(values: np.ndarray) -> int:
        return int(((values < low) | (values > high)).sum())

    if outside(human[audited]):
        raise NonFiniteScoreError(f"{outside(human[audited])} rating(s) are outside the scale {scale}")
    for name, scores in judges.items():
        if outside(scores):
            raise NonFiniteScoreError(f"{outside(scores)} score(s) of judge {name!r} are outside the scale {scale}")


def as_task_ids(task_ids: Any, n_tasks: int) -> pd.Index:
    """The task IDs as an index: one per task, none missing, no repeats."""
    ids = pd.Index(task_ids)
    if len(ids) != n_tasks:
        raise TaskIdError(f"task_ids needs one ID per task ({n_tasks}), got {len(ids)}")
    if ids.hasnans:
        raise TaskIdError("task_ids has missing IDs")
    if not ids.is_unique:
        raise TaskIdError(f"task_ids repeats {_first(ids[ids.duplicated()].unique().tolist())}")
    return ids


def check_judge_name(judges: Mapping[str, Any], name: str) -> None:
    if name not in judges:
        raise UnknownNameError(f"no judge called {name!r}. The study has {list(judges)}")


def check_weights(weights: npt.ArrayLike, n_configs: int) -> np.ndarray:
    """A comparison: one weight per configuration, not all zero, summing to zero."""
    w = np.asarray(weights, dtype=float)
    if w.shape != (n_configs,):
        raise ShapeError(f"a comparison needs one weight per configuration ({n_configs}), got shape {w.shape}")
    if not np.isfinite(w).all():
        raise NonFiniteScoreError("the weights of a comparison must be finite")
    size = np.abs(w).sum()
    if size == 0:
        raise ShapeError("the weights of a comparison are all zero")
    if abs(w.sum()) > 1e-9 * size:
        raise ShapeError(f"the weights of a comparison must sum to zero, they sum to {w.sum():.3g}")
    return w


def find_category(by_category: Mapping[str, Any], category: Hashable) -> Any:
    """The estimate of a category, by its label or by the text of its label."""
    for key in (category, str(category)):
        if key in by_category:
            return by_category[key]
    raise UnknownNameError(f"no category {category!r}. The categories are {list(by_category)}")


# ---------------------------------------------------------------------------------------------------------------
# Planning inputs. They may be arrays, so every check looks at every entry.
# ---------------------------------------------------------------------------------------------------------------
def _fail_if(condition: Any, message: str) -> None:
    if np.any(condition):
        raise PlanningInputError(message)


def check_correlation(rho: npt.ArrayLike, *, below_one: bool = False) -> None:
    rho = np.asarray(rho, dtype=float)
    _fail_if(~np.isfinite(rho), "rho must be finite")
    if below_one:
        _fail_if(np.abs(rho) >= 1, f"rho must be strictly between -1 and 1 here, got {rho}")
    else:
        _fail_if(np.abs(rho) > 1, f"rho is a correlation and must lie between -1 and 1, got {rho}")


def check_non_negative(name: str, value: npt.ArrayLike) -> None:
    value = np.asarray(value, dtype=float)
    _fail_if(np.isnan(value) | (value < 0), f"{name} must be zero or positive, got {value}")


def check_positive(name: str, value: npt.ArrayLike) -> None:
    value = np.asarray(value, dtype=float)
    _fail_if(np.isnan(value) | (value <= 0), f"{name} must be positive, got {value}")


def check_probability(name: str, value: float) -> None:
    _fail_if(not 0 < value < 1, f"{name} must lie strictly between 0 and 1, got {value}")


def check_tests(tests: Any) -> None:
    _fail_if(
        isinstance(tests, bool) or not isinstance(tests, (int, np.integer)) or tests < 1,
        f"tests is the number of tests in the family and must be a positive integer, got {tests!r}",
    )
