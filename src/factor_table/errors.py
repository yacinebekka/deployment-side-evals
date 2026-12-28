"""Errors and warnings raised by the library.

Every error is a ``FactorTableError``, which is also a ``ValueError``, so code written for version 0.3.0 that
catches ``ValueError`` keeps working. Catch a narrower class to react to one kind of problem::

    try:
        study = ft.Study.from_long(runs, grid)
    except ft.TaskIdError as error:
        print("fix the run table:", error)

The hierarchy::

    FactorTableError
    ├── GridError                 the factors and their levels
    ├── StudyDataError            the scores, ratings, audit and categories of a study
    │   ├── ShapeError            an array or a table with the wrong shape or columns
    │   ├── NonFiniteScoreError   a missing, infinite or out-of-scale score or rating
    │   ├── AuditMaskError        the audit mask, or an audit too small for what is asked
    │   ├── TaskIdError           task IDs: duplicates, unknown tasks, configurations missing for a task
    │   └── CategoryError         the category labels of the tasks
    ├── UnknownNameError          a judge, factor or category that the study does not have
    └── PlanningInputError        an input of a planning formula outside its range

``DegenerateVarianceWarning`` is a warning, not an error: a test that cannot be computed is reported as NaN,
as the paper prescribes, and the warning names the rows concerned. Turn it into an error with
``warnings.simplefilter("error", ft.DegenerateVarianceWarning)``.
"""

from __future__ import annotations

__all__ = [
    "AuditMaskError",
    "CategoryError",
    "DegenerateVarianceWarning",
    "FactorTableError",
    "GridError",
    "NonFiniteScoreError",
    "PlanningInputError",
    "ShapeError",
    "StudyDataError",
    "TaskIdError",
    "UnknownNameError",
]


class FactorTableError(ValueError):
    """Base class of every error raised by the library."""


class GridError(FactorTableError):
    """A factor or a grid is malformed: duplicate names or levels, fewer than two levels, a reserved name."""


class StudyDataError(FactorTableError):
    """The data of a study break one of the assumptions of the method."""


class ShapeError(StudyDataError):
    """An array or a table does not have the shape or the columns that the study needs."""


class NonFiniteScoreError(StudyDataError):
    """A score or a rating is missing, infinite or outside the declared scale where a value is required."""


class AuditMaskError(StudyDataError):
    """The audit mask is malformed, or the audit is too small for the requested computation."""


class TaskIdError(StudyDataError):
    """Task IDs are duplicated, unknown, or a task does not cover every configuration of the grid."""


class CategoryError(StudyDataError):
    """Category labels are missing, of the wrong length, or not constant within a task."""


class UnknownNameError(FactorTableError, KeyError):
    """A judge, factor or category name that the study does not have. Also a ``KeyError``."""

    def __str__(self) -> str:
        # KeyError quotes its message. Show it as plain text like the other errors.
        return str(self.args[0]) if self.args else ""


class PlanningInputError(FactorTableError):
    """An input of a planning formula is outside its range, such as a correlation above one in absolute value."""


class DegenerateVarianceWarning(UserWarning):
    """A test could not be computed and is reported as NaN.

    This happens when there are no more audited tasks than contrasts, when a contrast is zero on every audited
    task, or when a contrast repeats another. With pass/fail scores it happens when nearly every output passes,
    or nearly every output fails."""
