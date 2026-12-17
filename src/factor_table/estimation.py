"""The estimator: corrected effects, the judge alone and the judge's bias (Sections 4.1, 4.2 and 4.4).

How it works, in four steps.

1. **Reduce every task to its contrasts.** Multiplying a task's scores by the contrast matrix ``C`` of the grid
   gives one number per contrast: the judge's contrasts ``x`` on every task, the human contrasts ``z`` on the
   audited tasks. All the comparisons happen inside a task, so whatever is common to the outputs of a task (an
   easy task, a lenient rater) cancels out.

2. **Correct the audit's mean with the judge** (display (2) of the paper). The mean of ``z`` over the audit is
   unbiased but noisy. The judge has seen every task, so it can say how the audited tasks differ from the rest::

       effect = mean over audited tasks of [ z + (1 - n / N) * lambda * (x_rest - x) ]

   where ``n`` is the number of audited tasks, ``N`` the number of sampled tasks, ``x_rest`` the judge's mean
   over the tasks outside the audit, and ``lambda`` the slope of ``z`` on ``x``. This is the form of
   prediction-powered inference (Angelopoulos et al., 2023) and of double sampling with a regression estimator
   (Cochran, 1977): the judge never replaces the ratings, it only removes part of their noise. When the judge is
   useless, ``lambda`` is near zero and the effect is the audit's mean. When it is good, the variance shrinks by
   about ``1 - rho**2`` on the audited part.

3. **Learn the slope without bias.** Each audited task gets a slope ``lambda`` computed on the *other* audited
   tasks (leave one out), so its own noise does not leak into its own correction. One slope is shared by all the
   contrasts of a row of the table.

4. **With categories, do it inside each category and average.** The audit is then taken as drawn at random
   inside each category. The average weights each category by its share of the sampled tasks (Section 4.4).

The variance of the effects follows Fact 1 of the paper: the variance of the human contrasts over all ``N``
tasks, plus the variance that the judge leaves unexplained, on the ``N - n`` tasks it had to stand in for.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from . import _validation as check
from ._numerics import RELATIVE_TOLERANCE, FloatArray, covariance, score_scale, snap_to_zero
from .design import Grid, contrasts
from .study import Study

__all__ = ["Estimate", "Fit", "fit"]

MIN_AUDIT_FOR_SLOPE = 5
"""Below this many audited tasks the slope is not learned and the effect is the plain mean of the audit."""


@dataclass
class Estimate:
    """Estimates of a set of contrasts over a set of tasks, on the unit-length scale of the contrasts.

    For the rows of the table, divide by ``2 / sqrt(K)`` to read an effect in score units, as ``factor_table``
    does. Covariances are those of the estimates, not of the scores."""

    effect: FloatArray          # corrected effects, display (2)
    V: FloatArray               # their covariance, Fact 1
    judge: FloatArray           # the judge alone: its mean contrasts over all sampled tasks
    V_bias: FloatArray          # covariance of the judge's bias
    n_a: int                    # audited tasks
    n_t: int                    # sampled tasks
    df: int                     # degrees of freedom of the t and F references
    nonzero: np.ndarray | None = None   # (audited tasks, contrasts): is the human contrast of the task non-zero

    @property
    def bias(self) -> FloatArray:
        """The judge's bias: judge alone minus corrected (Section 4.2)."""
        return self.judge - self.effect


@dataclass
class Fit:
    """What ``fit`` returns: the estimates over all the tasks and, with categories, inside each category."""

    grid: Grid
    C: FloatArray                       # (K, number of contrasts)
    rows: dict[str, list[int]]          # row of the table -> its columns in C
    average: Estimate                   # over all sampled tasks
    by_category: dict[str, Estimate]    # inside each category, keyed by the text of the label. Empty without categories


def fit(study: Study, judge: str) -> Fit:
    """Corrected effects, judge alone and judge's bias of every contrast of the grid (Sections 4.1, 4.2, 4.4).

    Parameters
    ----------
    study
        The scores, the ratings and the audit.
    judge
        The name of the judge to use, one of ``study.judge``.

    Without categories the audit is taken as a simple random sample of the tasks. With categories it is taken
    as drawn at random inside each category.
    """
    C, rows = contrasts(study.grid)
    return fit_contrasts(study, judge, C, rows)


def fit_contrasts(study: Study, judge: str, C: FloatArray, rows: Mapping[str, list[int]]) -> Fit:
    """The estimator on any set of contrasts: those of the grid for the table, one column for a planned comparison."""
    check.check_judge_name(study.judge, judge)
    audited = study.audited
    scale = score_scale(study.judge[judge], study.human[audited])

    # Step 1: one line per task, one column per contrast.
    judge_contrasts = snap_to_zero(study.judge[judge] @ C, scale)
    human_contrasts = np.full(judge_contrasts.shape, np.nan)
    human_contrasts[audited] = snap_to_zero(study.human[audited] @ C, scale)

    # The strata: the categories, or all the tasks as one stratum.
    if study.category is None:
        labels, members = [None], [np.ones(study.n_tasks, dtype=bool)]
    else:
        labels = list(np.unique(study.category))
        members = [study.category == label for label in labels]

    judged_in_audit = [judge_contrasts[m & audited] for m in members]
    rated_in_audit = [human_contrasts[m & audited] for m in members]
    slopes = _leave_one_out_slopes(judged_in_audit, rated_in_audit, rows)

    # Steps 2 and 3, inside each stratum.
    parts = []
    for in_stratum, x_audit, z_audit, slope in zip(members, judged_in_audit, rated_in_audit, slopes, strict=True):
        x_rest = judge_contrasts[in_stratum & ~audited]
        parts.append(_estimate_in_stratum(judge_contrasts[in_stratum], x_audit, z_audit, x_rest, slope, scale))

    # Step 4: the average over the strata. With one stratum it is the stratum itself.
    average = _pool(parts, judge_alone=judge_contrasts.mean(axis=0))
    by_category = {} if study.category is None else dict(zip(map(str, labels), parts, strict=True))
    return Fit(study.grid, C, dict(rows), average, by_category)


def _estimate_in_stratum(x_all: FloatArray, x_audit: FloatArray, z_audit: FloatArray, x_rest: FloatArray,
                         slope: FloatArray, scale: float) -> Estimate:
    """Display (2) and Fact 1 inside one stratum.

    ``x_all``: judge's contrasts on all the tasks of the stratum. ``x_audit``, ``z_audit``: judge's and human
    contrasts on its audited tasks. ``x_rest``: judge's contrasts on its other tasks. ``slope``: the
    leave-one-out slope of each audited task on each contrast."""
    n_audited, n_sampled = len(z_audit), len(x_all)
    unaudited_fraction = 1 - n_audited / n_sampled
    judge_mean_outside = x_rest.mean(axis=0) if len(x_rest) else x_audit.mean(axis=0)   # unused when all are audited

    # Display (2): each audited task's human contrast, corrected by what the judge says the audit missed.
    correction = unaudited_fraction * slope * (judge_mean_outside - x_audit)
    effect = (z_audit + correction).mean(axis=0)

    # Fact 1. "unexplained" is what the judge leaves of the human contrast, task by task.
    unexplained = (z_audit - z_audit.mean(axis=0)) - slope * (x_audit - x_audit.mean(axis=0))
    stand_in_variance = unaudited_fraction * covariance(unexplained, scale) / n_audited
    V = covariance(z_audit, scale) / n_sampled + stand_in_variance
    V_bias = covariance(x_audit - z_audit, scale) / n_sampled + stand_in_variance

    return Estimate(effect=effect, V=V, judge=x_all.mean(axis=0), V_bias=V_bias, n_a=n_audited, n_t=n_sampled,
                    df=n_audited - 1, nonzero=z_audit != 0)


def _pool(parts: list[Estimate], judge_alone: FloatArray) -> Estimate:
    """The average over the strata, each weighted by its share of the sampled tasks (Section 4.4).

    The covariance adds two parts: the covariance of each stratum's estimate, and the spread of the strata
    around the average, because the shares themselves come from a sample."""
    n_tasks = sum(part.n_t for part in parts)
    shares = np.array([part.n_t for part in parts]) / n_tasks

    def mean_and_covariance(values: list[FloatArray], covariances: list[FloatArray]) -> tuple[FloatArray, FloatArray]:
        values_ = np.array(values)
        mean = shares @ values_
        deviations = values_ - mean
        within = np.einsum("g,gij->ij", shares ** 2, np.array(covariances))
        between = (deviations.T * shares) @ deviations / n_tasks
        return mean, within + between

    effect, V = mean_and_covariance([p.effect for p in parts], [p.V for p in parts])
    _, V_bias = mean_and_covariance([p.bias for p in parts], [p.V_bias for p in parts])
    n_audited = sum(p.n_a for p in parts)
    return Estimate(effect=effect, V=V, judge=judge_alone, V_bias=V_bias, n_a=n_audited, n_t=n_tasks,
                    df=n_audited - len(parts), nonzero=np.vstack([p.nonzero for p in parts]))


def _leave_one_out_slopes(x: list[FloatArray], z: list[FloatArray], rows: Mapping[str, list[int]]) -> list[FloatArray]:
    """The slope of each audited task, one array ``(audited tasks, contrasts)`` per stratum.

    For an audited task, the slope is the least-squares slope of the human contrasts on the judge's contrasts,
    over the *other* audited tasks, centered inside each stratum and pooled over the strata and over the columns
    of a row. Every column of a row gets the same slope. The slope is zero when fewer than
    ``MIN_AUDIT_FOR_SLOPE`` tasks are audited, or when the judge's contrasts of the row do not vary.

    Leaving the task out is done with sums: the centered sums over a stratum, minus the task's own share, so the
    cost stays linear in the number of tasks."""
    slopes = [np.zeros(stratum.shape) for stratum in z]
    if sum(len(stratum) for stratum in z) < MIN_AUDIT_FOR_SLOPE:
        return slopes

    for columns in rows.values():
        with_all, without_task, raw_squares = [], [], 0.0
        for x_stratum, z_stratum in zip(x, z, strict=True):
            X, Z = x_stratum[:, columns], z_stratum[:, columns]
            n = len(X)
            sum_x, sum_z = X.sum(axis=0), Z.sum(axis=0)
            sum_xz, sum_xx = (X * Z).sum(), (X * X).sum()
            raw_squares += sum_xx
            # Centered cross-products and squares over the stratum ...
            with_all.append((sum_xz - sum_x @ sum_z / n,
                             sum_xx - sum_x @ sum_x / n))
            # ... and the same over the stratum without each task in turn (one value per task).
            without_task.append((sum_xz - (X * Z).sum(axis=1) - ((sum_x - X) * (sum_z - Z)).sum(axis=1) / (n - 1),
                                 sum_xx - (X * X).sum(axis=1) - ((sum_x - X) ** 2).sum(axis=1) / (n - 1)))

        for g in range(len(z)):
            # All strata, with the task left out of its own stratum.
            cross = sum(s[0] for s in with_all) - with_all[g][0] + without_task[g][0]
            squares = sum(s[1] for s in with_all) - with_all[g][1] + without_task[g][1]
            judge_varies = squares > RELATIVE_TOLERANCE * raw_squares
            slope = np.divide(cross, squares, out=np.zeros_like(cross), where=judge_varies)
            slopes[g][:, columns] = slope[:, None]
    return slopes
