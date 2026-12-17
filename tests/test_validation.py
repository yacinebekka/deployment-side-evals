"""Malformed inputs fail fast, with a typed error whose message names the problem."""

from __future__ import annotations

import numpy as np
import pytest

import factor_table as ft
from helpers import TWO_BY_TWO, audit_mask, scores, study


def _parts(n_tasks: int = 100, n_audited: int = 20) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    judge, human = scores(TWO_BY_TWO, n_tasks)
    audited = audit_mask(n_tasks, n_audited)
    return judge, np.where(audited[:, None], human, np.nan), audited


def test_every_error_is_a_value_error() -> None:
    for error in (ft.GridError, ft.ShapeError, ft.NonFiniteScoreError, ft.AuditMaskError, ft.TaskIdError,
                  ft.CategoryError, ft.UnknownNameError, ft.PlanningInputError):
        assert issubclass(error, ft.FactorTableError)
        assert issubclass(error, ValueError)
    assert issubclass(ft.UnknownNameError, KeyError)


# ---------------------------------------------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(("make", "message"), [
    (lambda: ft.Factor("model", ("only",)), "at least two levels"),
    (lambda: ft.Factor("model", ("a", "a", "b")), "repeats the level"),
    (lambda: ft.Factor("", ("a", "b")), "non-empty name"),
    (lambda: ft.Factor("model x prompt", ("a", "b")), "contains ' x '"),
    (lambda: ft.Grid(()), "at least one factor"),
    (lambda: ft.Grid((ft.Factor("a", ("x", "y")), ft.Factor("a", ("u", "v")))), "repeats the factor name"),
])
def test_malformed_grids(make: object, message: str) -> None:
    with pytest.raises(ft.GridError, match=message):
        make()  # type: ignore[operator]


def test_levels_may_be_given_as_a_list() -> None:
    assert ft.Factor("model", ["a", "b"]).levels == ("a", "b")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------------------------------------------
# Study
# ---------------------------------------------------------------------------------------------------------------
def test_shapes() -> None:
    judge, human, audited = _parts()
    with pytest.raises(ft.ShapeError, match="one line per task"):
        ft.Study(TWO_BY_TWO, {"judge": judge}, human[:, 0], audited)
    with pytest.raises(ft.ShapeError, match="one column per configuration"):
        ft.Study(TWO_BY_TWO, {"judge": judge}, human[:, :3], audited)
    with pytest.raises(ft.ShapeError, match="judge 'judge' has shape"):
        ft.Study(TWO_BY_TWO, {"judge": judge[:50]}, human, audited)
    with pytest.raises(ft.ShapeError, match="at least one judge"):
        ft.Study(TWO_BY_TWO, {}, human, audited)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_judge_scores_must_be_finite(bad: float) -> None:
    judge, human, audited = _parts()
    judge[7, 2] = bad
    with pytest.raises(ft.NonFiniteScoreError, match="line 7, column 2"):
        ft.Study(TWO_BY_TWO, {"judge": judge}, human, audited)


def test_audited_ratings_must_be_complete_and_finite() -> None:
    judge, human, audited = _parts()
    line = int(np.flatnonzero(audited)[0])
    for bad in (np.nan, np.inf):
        broken = human.copy()
        broken[line, 1] = bad
        with pytest.raises(ft.NonFiniteScoreError, match=f"Lines {line}"):
            ft.Study(TWO_BY_TWO, {"judge": judge}, broken, audited)


def test_tasks_outside_the_audit_have_no_rating() -> None:
    judge, human, audited = _parts()
    line = int(np.flatnonzero(~audited)[0])
    human[line, 0] = 0.5
    with pytest.raises(ft.AuditMaskError, match="outside the audit"):
        ft.Study(TWO_BY_TWO, {"judge": judge}, human, audited)


def test_audit_mask() -> None:
    judge, human, audited = _parts()
    with pytest.raises(ft.AuditMaskError, match="boolean"):
        ft.Study(TWO_BY_TWO, {"judge": judge}, human, audited.astype(int))
    with pytest.raises(ft.AuditMaskError, match="one boolean per task"):
        ft.Study(TWO_BY_TWO, {"judge": judge}, human, audited[:-1])
    judge, human, audited = _parts(n_audited=1)
    with pytest.raises(ft.AuditMaskError, match="at least two tasks"):
        ft.Study(TWO_BY_TWO, {"judge": judge}, human, audited)


def test_categories() -> None:
    judge, human, audited = _parts()
    with pytest.raises(ft.CategoryError, match="one label per task"):
        ft.Study(TWO_BY_TWO, {"judge": judge}, human, audited, category=np.array(["a"] * 99))
    labels = np.array(["a", "b"] * 50, dtype=object)
    labels[3] = None
    with pytest.raises(ft.CategoryError, match="missing on lines 3"):
        ft.Study(TWO_BY_TWO, {"judge": judge}, human, audited, category=labels)
    rare = np.array(["common"] * 100, dtype=object)
    rare[np.flatnonzero(~audited)[0]] = "rare"             # a category with no audited task
    with pytest.raises(ft.CategoryError, match="'rare'"):
        ft.Study(TWO_BY_TWO, {"judge": judge}, human, audited, category=rare)


def test_scale() -> None:
    judge, human, audited = _parts()
    with pytest.raises(ft.NonFiniteScoreError, match="outside the scale"):
        ft.Study(TWO_BY_TWO, {"judge": judge}, human, audited, scale=(0.0, 0.5))
    with pytest.raises(ft.NonFiniteScoreError, match="lowest < highest"):
        ft.Study(TWO_BY_TWO, {"judge": judge}, human, audited, scale=(1.0, 0.0))


def test_the_study_keeps_its_own_read_only_copies() -> None:
    judge, human, audited = _parts()
    s = ft.Study(TWO_BY_TWO, {"judge": judge}, human, audited)
    judge[:] = 0.0                                         # changing the caller's array ...
    assert s.judge["judge"].any()                          # ... does not change the study
    with pytest.raises(ValueError, match="read-only"):
        s.human[0, 0] = 1.0
    with pytest.raises(TypeError):
        s.judge["other"] = judge  # type: ignore[index]
    with pytest.raises(AttributeError):
        s.audited = audited  # type: ignore[misc]


def test_repr_has_no_semicolon() -> None:
    assert repr(study()) == "Study(model(2) x prompt(2) | 400 tasks, 80 audited | judges: judge)"


# ---------------------------------------------------------------------------------------------------------------
# Names
# ---------------------------------------------------------------------------------------------------------------
def test_unknown_names_list_the_valid_ones() -> None:
    s = study()
    with pytest.raises(ft.UnknownNameError, match=r"no judge called 'gpt'. The study has \['judge'\]"):
        ft.fit(s, "gpt")
    with pytest.raises(ft.UnknownNameError, match="no factor called 'temperature'"):
        ft.pairwise(ft.fit(s, "judge"), "temperature")
    with pytest.raises(KeyError):                          # still a KeyError, as in version 0.3.0
        ft.fit(s, "gpt")


def test_level_and_tests_arguments() -> None:
    e = ft.fit(study(), "judge").average
    with pytest.raises(ft.FactorTableError, match="level"):
        ft.multiplier(e, level=95)
    with pytest.raises(ft.FactorTableError, match="tests"):
        ft.multiplier(e, tests=0)
    with pytest.raises(ft.FactorTableError, match="at least one contrast"):
        ft.f_test(e, [])
