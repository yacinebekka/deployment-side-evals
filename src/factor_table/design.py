"""The design of a study: factors, the grid of configurations, and the contrasts of the grid (Sections 3.1, 3.2).

A *factor* is a component of the system that you vary, such as the model or the prompt, with its candidate
versions, its *levels*. The *grid* is the set of factors. A *configuration* is one level of each factor, and the
grid holds every combination: ``model(3) x prompt(2)`` has six configurations.

A *row* of the Factor Table is a main effect (one factor) or an interaction (several factors). Each row is
described by *contrasts*: vectors with one weight per configuration that sum to zero. A row whose factors have
``L1, L2, ...`` levels has ``(L1 - 1) * (L2 - 1) * ...`` contrasts, and the rows together have ``K - 1``, where
``K`` is the number of configurations. This is the classical decomposition of a factorial design used in the
analysis of variance.

Example::

    grid = Grid((Factor("model", ("small", "large")), Factor("prompt", ("detailed", "short"))))
    grid.configs   # [('small', 'detailed'), ('small', 'short'), ('large', 'detailed'), ('large', 'short')]
    C, rows = contrasts(grid)
    rows           # {'model': [0], 'prompt': [1], 'model x prompt': [2]}
"""

from __future__ import annotations

import itertools
from collections.abc import Hashable, Sequence
from dataclasses import dataclass

import numpy as np

from ._numerics import FloatArray
from .errors import GridError, UnknownNameError

__all__ = ["ROW_SEPARATOR", "Factor", "Grid", "contrasts", "helmert_basis", "rows_of"]

ROW_SEPARATOR = " x "
"""Joins the factor names of an interaction row, as in ``"model x prompt"``. Factor names may not contain it."""


@dataclass(frozen=True)
class Factor:
    """One component of the system that is varied, with its candidate versions (its levels).

    The order of the levels matters: for a factor with two levels, effects are reported as
    "first level minus second level"."""

    name: str
    levels: tuple[str, ...]

    def __post_init__(self) -> None:
        # Accept any sequence of levels, store a tuple so the factor stays hashable and immutable.
        object.__setattr__(self, "levels", tuple(self.levels))
        if not isinstance(self.name, str) or not self.name.strip():
            raise GridError(f"a factor needs a non-empty name, got {self.name!r}")
        if ROW_SEPARATOR in self.name:
            raise GridError(f"factor name {self.name!r} contains {ROW_SEPARATOR!r}, which names interaction rows")
        if len(self.levels) < 2:
            raise GridError(f"factor {self.name!r} needs at least two levels to be compared, got {list(self.levels)}")
        duplicates = sorted({str(level) for level in self.levels if self.levels.count(level) > 1})
        if duplicates:
            raise GridError(f"factor {self.name!r} repeats the level(s) {duplicates}")


@dataclass(frozen=True)
class Grid:
    """The factors that vary. A configuration is one level of each factor."""

    factors: tuple[Factor, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "factors", tuple(self.factors))
        if not self.factors:
            raise GridError("a grid needs at least one factor")
        if not all(isinstance(f, Factor) for f in self.factors):
            raise GridError("the factors of a grid must be Factor objects")
        names = [f.name for f in self.factors]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise GridError(f"the grid repeats the factor name(s) {duplicates}")

    @property
    def shape(self) -> tuple[int, ...]:
        """The number of levels of each factor."""
        return tuple(len(f.levels) for f in self.factors)

    @property
    def configs(self) -> list[tuple[str, ...]]:
        """All configurations, the first factor varying slowest."""
        return list(itertools.product(*(f.levels for f in self.factors)))

    @property
    def K(self) -> int:  # noqa: N802  (the paper's notation)
        """The number of configurations."""
        return int(np.prod(self.shape))

    @property
    def factor_names(self) -> list[str]:
        """The names of the factors, in order."""
        return [f.name for f in self.factors]

    def factor_index(self, name: str) -> int:
        """The position of the factor called ``name``."""
        if name not in self.factor_names:
            raise UnknownNameError(f"no factor called {name!r}. The factors are {self.factor_names}")
        return self.factor_names.index(name)

    def level_of(self, factor: str) -> np.ndarray:
        """For each configuration, its level of ``factor``."""
        j = self.factor_index(factor)
        return np.array([config[j] for config in self.configs], dtype=object)

    def config_index(self, config: Sequence[Hashable]) -> int:
        """The column of a configuration in the score arrays."""
        try:
            return self.configs.index(tuple(config))
        except ValueError:
            raise UnknownNameError(f"{tuple(config)!r} is not a configuration of the grid") from None


def helmert_basis(n_levels: int) -> FloatArray:
    """Orthonormal contrasts between ``n_levels`` levels: an ``(n_levels, n_levels - 1)`` matrix.

    Each column sums to zero and has unit length, and the columns are orthogonal. Column ``i`` opposes level
    ``i + 1`` to the levels before it. For two levels the single column is ``(1, -1) / sqrt(2)``: first minus second.
    """
    basis = np.zeros((n_levels, n_levels - 1))
    for i in range(1, n_levels):
        column = i - 1
        basis[:i, column] = 1.0          # the first i levels ...
        basis[i, column] = -i            # ... against level i
        basis[:, column] /= np.sqrt(i * (i + 1))
    return basis


def rows_of(grid: Grid) -> dict[str, tuple[int, ...]]:
    """Every row of the table and the positions of its factors: main effects first, then interactions by size.

    For three factors a, b, c: a, b, c, a x b, a x c, b x c, a x b x c."""
    n_factors = len(grid.factors)
    rows = {}
    for size in range(1, n_factors + 1):
        for members in itertools.combinations(range(n_factors), size):
            rows[ROW_SEPARATOR.join(grid.factors[j].name for j in members)] = members
    return rows


def _row_contrasts(grid: Grid, members: tuple[int, ...]) -> FloatArray:
    """The contrasts of one row: ``(K, number of contrasts of the row)``.

    Built factor by factor with a Kronecker product, in the order of the configurations: a factor of the row
    contributes its Helmert contrasts (differences between its levels), any other factor contributes a uniform
    average over its levels. The result has orthonormal columns."""
    block = np.ones((1, 1))
    for j, n_levels in enumerate(grid.shape):
        if j in members:
            per_factor = helmert_basis(n_levels)
        else:
            per_factor = np.ones((n_levels, 1)) / np.sqrt(n_levels)
        block = np.kron(block, per_factor)
    return block


def contrasts(grid: Grid) -> tuple[FloatArray, dict[str, list[int]]]:
    """All the contrasts of the grid, one orthonormal column per contrast (Section 3.2).

    Returns
    -------
    C
        ``(K, K - 1)`` matrix. Multiplying scores (one line per task, one column per configuration) by ``C``
        gives each task's value on every contrast.
    rows
        For each row of the table, the columns of ``C`` that describe it.
    """
    blocks, rows, next_column = [], {}, 0
    for name, members in rows_of(grid).items():
        block = _row_contrasts(grid, members)
        rows[name] = list(range(next_column, next_column + block.shape[1]))
        next_column += block.shape[1]
        blocks.append(block)
    return np.hstack(blocks), rows
