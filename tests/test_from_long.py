"""Building a study from the long table of an evaluation run, and drawing the audit."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import factor_table as ft
from helpers import THREE_BY_TWO, TWO_BY_TWO, study, to_long


def test_long_table_gives_the_same_study_as_arrays() -> None:
    s = study(THREE_BY_TWO, n_tasks=60, n_audited=20)
    rebuilt = ft.Study.from_long(to_long(s), THREE_BY_TWO)
    np.testing.assert_array_equal(rebuilt.judge["judge"], s.judge["judge"])
    np.testing.assert_array_equal(rebuilt.human, s.human)
    np.testing.assert_array_equal(rebuilt.audited, s.audited)
    assert list(rebuilt.task_ids[:3]) == ["t0", "t1", "t2"]


def test_the_order_of_the_lines_does_not_matter() -> None:
    s = study(TWO_BY_TWO, n_tasks=80, n_audited=30)
    long = to_long(s)
    shuffled = long.sample(frac=1.0, random_state=3)
    a = ft.factor_table(ft.fit(ft.Study.from_long(long, TWO_BY_TWO), "judge"))
    b = ft.factor_table(ft.fit(ft.Study.from_long(shuffled, TWO_BY_TWO), "judge"))
    pd.testing.assert_frame_equal(a, b, rtol=1e-10)


def test_ratings_in_a_separate_table() -> None:
    s = study(TWO_BY_TWO, n_tasks=50, n_audited=10)
    long = to_long(s)
    ratings = long.dropna(subset=["human"])[["task", "model", "prompt", "human"]]
    rebuilt = ft.Study.from_long(long.drop(columns="human"), TWO_BY_TWO, ratings=ratings)
    np.testing.assert_array_equal(rebuilt.human, s.human)


def test_categories_from_a_column() -> None:
    category = np.array(["a", "b"] * 30)
    s = study(TWO_BY_TWO, n_tasks=60, n_audited=20, category=category)
    rebuilt = ft.Study.from_long(to_long(s), TWO_BY_TWO, category="category")
    np.testing.assert_array_equal(rebuilt.category, category)


def _long() -> pd.DataFrame:
    return to_long(study(TWO_BY_TWO, n_tasks=20, n_audited=6))


def test_missing_column() -> None:
    with pytest.raises(ft.ShapeError, match=r"lacks the column\(s\) \['judge'\]"):
        ft.Study.from_long(_long().drop(columns="judge"), TWO_BY_TWO)


def test_duplicate_lines() -> None:
    long = _long()
    with pytest.raises(ft.TaskIdError, match=r"several lines for the same task and configuration.*'t0'"):
        ft.Study.from_long(pd.concat([long, long.iloc[[0]]]), TWO_BY_TWO)


def test_incomplete_grid() -> None:
    long = _long()
    with pytest.raises(ft.TaskIdError, match=r"every task must cover every configuration.*'t3' \(3 of 4\)"):
        ft.Study.from_long(long.drop(index=long.index[(long["task"] == "t3")][0]), TWO_BY_TWO)


def test_unknown_level() -> None:
    long = _long()
    long.loc[0, "model"] = "medium"
    with pytest.raises(ft.TaskIdError, match="'medium'"):
        ft.Study.from_long(long, TWO_BY_TWO)


def test_missing_task_id() -> None:
    long = _long()
    long.loc[0, "task"] = None
    with pytest.raises(ft.TaskIdError, match="without a task ID"):
        ft.Study.from_long(long, TWO_BY_TWO)


def test_missing_judge_score() -> None:
    long = _long()
    long.loc[5, "judge"] = np.nan
    with pytest.raises(ft.NonFiniteScoreError, match="judge column 'judge' has missing values"):
        ft.Study.from_long(long, TWO_BY_TWO)


def test_partly_rated_task() -> None:
    long = _long()
    rated = long.index[long["human"].notna()][0]
    long.loc[rated, "human"] = np.nan
    with pytest.raises(ft.AuditMaskError, match=r"\(3 of 4\)"):
        ft.Study.from_long(long, TWO_BY_TWO)


def test_ratings_for_unknown_tasks() -> None:
    long = _long()
    ratings = long.dropna(subset=["human"])[["task", "model", "prompt", "human"]].copy()
    ratings.loc[ratings["task"] == ratings["task"].iloc[0], "task"] = "ghost"
    with pytest.raises(ft.TaskIdError, match="not judged: 'ghost'"):
        ft.Study.from_long(long.drop(columns="human"), TWO_BY_TWO, ratings=ratings)


def test_category_must_be_constant_within_a_task() -> None:
    long = _long()
    long["category"] = "a"
    long.loc[1, "category"] = "b"
    with pytest.raises(ft.CategoryError, match="varies for 't0'"):
        ft.Study.from_long(long, TWO_BY_TWO, category="category")


def test_non_numeric_scores() -> None:
    long = _long()
    long["judge"] = long["judge"].astype(object)
    long.loc[2, "judge"] = "good"
    with pytest.raises(ft.ShapeError, match="must hold numbers"):
        ft.Study.from_long(long, TWO_BY_TWO)


# ---------------------------------------------------------------------------------------------------------------
# sample_audit
# ---------------------------------------------------------------------------------------------------------------
def test_sample_audit_is_reproducible_and_of_the_right_size() -> None:
    ids = [f"task-{i}" for i in range(100)]
    a, b = ft.sample_audit(ids, 12, seed=7), ft.sample_audit(ids, 12, seed=7)
    assert len(a) == 12 and len(set(a)) == 12
    np.testing.assert_array_equal(a, b)
    assert list(a) == [i for i in ids if i in set(a)]  # in the order of the IDs


def test_sample_audit_by_category() -> None:
    ids = np.arange(90)
    category = np.array(["x", "y", "z"] * 30)
    chosen = ft.sample_audit(ids, {"x": 5, "y": 3, "z": 2}, seed=1, category=category)
    counts = pd.Series(category[chosen.astype(int)]).value_counts().to_dict()
    assert counts == {"x": 5, "y": 3, "z": 2}


@pytest.mark.parametrize(
    ("ids", "n", "category", "message"),
    [
        ([1, 1, 2], 2, None, "repeats"),
        ([1, 2, 3], 4, None, "between 2 and 3"),
        ([1, 2, 3], 1, None, "between 2 and 3"),
        ([1, 2, 3], {"a": 2}, None, "no category was given"),
        ([1, 2, 3, 4], 2, ["a", "a", "b", "b"], "must map each category"),
        ([1, 2, 3, 4], {"a": 2}, ["a", "a", "b", "b"], "no audit size for the categories 'b'"),
    ],
)
def test_sample_audit_errors(ids: list[int], n: object, category: list[str] | None, message: str) -> None:
    with pytest.raises((ft.AuditMaskError, ft.TaskIdError), match=message):
        ft.sample_audit(ids, n, seed=0, category=category)  # type: ignore[arg-type]
