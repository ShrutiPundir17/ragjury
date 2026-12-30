"""Tests for ragjury.analysis.slices."""

from __future__ import annotations

import pytest

from ragjury.analysis.regressions import Outcome
from ragjury.analysis.slices import (
    Cell,
    group_order,
    metric_value,
    slice_changes,
    slice_scores,
    weakest,
)

OUTCOMES = {
    "f1": Outcome("f1", "factual", hit=1.0, recall=1.0, faithfulness=1.0, correctness="pass"),
    "f2": Outcome("f2", "factual", hit=0.0, recall=0.0, faithfulness=0.5, correctness="partial"),
    "m1": Outcome("m1", "multi_hop", hit=1.0, recall=0.5, faithfulness=None, correctness="fail"),
    "u1": Outcome("u1", "unanswerable", faithfulness=1.0, refusal_correct=True),
    "u2": Outcome("u2", "unanswerable", refusal_correct=False),
    "x1": Outcome("x1", "skip-me", recall=1.0),
}


def by_type(o: Outcome) -> str | None:
    return None if o.question_type == "skip-me" else o.question_type


def test_metric_value() -> None:
    assert metric_value(OUTCOMES["f2"], "correctness") == 0.0  # partial is not a pass
    assert metric_value(OUTCOMES["f1"], "correctness") == 1.0
    assert metric_value(OUTCOMES["u1"], "correctness") is None
    assert metric_value(OUTCOMES["u2"], "refusal") == 0.0
    assert metric_value(OUTCOMES["m1"], "recall") == 0.5
    with pytest.raises(ValueError, match="unknown slice metric"):
        metric_value(OUTCOMES["f1"], "latency")


def test_slice_scores_average_each_metric_per_slice() -> None:
    cells = {(c.group, c.metric): (c.mean, c.n) for c in slice_scores(OUTCOMES, by_type)}
    assert cells[("factual", "recall")] == (0.5, 2)
    assert cells[("factual", "faithfulness")] == (0.75, 2)
    assert cells[("factual", "correctness")] == (0.5, 2)
    assert cells[("factual", "refusal")] == (None, 0)
    assert cells[("multi_hop", "faithfulness")] == (None, 0)
    assert cells[("unanswerable", "refusal")] == (0.5, 2)
    assert "skip-me" not in {group for group, _ in cells}


def test_slices_follow_the_preferred_order() -> None:
    cells = slice_scores(OUTCOMES, by_type, order=["unanswerable", "factual"])
    assert list(dict.fromkeys(c.group for c in cells)) == ["unanswerable", "factual", "multi_hop"]
    assert [c.metric for c in cells[:4]] == ["recall", "faithfulness", "correctness", "refusal"]
    assert group_order({"b", "a", "z"}, ["z"]) == ["z", "a", "b"]


def test_slice_changes_pair_cells_of_two_runs() -> None:
    before = [Cell("factual", "recall", 0.5, 2), Cell("gone", "recall", 1.0, 1)]
    after = [Cell("factual", "recall", 0.75, 4), Cell("new", "recall", 0.0, 1)]
    changes = slice_changes(before, after)
    assert [(c.group, c.change) for c in changes] == [
        ("factual", 0.25),
        ("new", None),
        ("gone", None),
    ]
    assert (changes[0].n_before, changes[0].n_after) == (2, 4)
    assert (changes[2].before, changes[2].after) == (1.0, None)


def test_weakest_needs_enough_questions() -> None:
    cells = [
        Cell("a", "recall", 0.1, 2),
        Cell("b", "recall", 0.4, 3),
        Cell("c", "faithfulness", 0.4, 5),
        Cell("d", "recall", None, 0),
    ]
    low = weakest(cells)
    assert low is not None
    # a has too few questions; b and c tie at 0.4 and c, with more questions, wins.
    assert (low.group, low.metric) == ("c", "faithfulness")
    assert weakest(cells, min_n=10) is None


def test_weakest_ties_go_to_the_larger_slice() -> None:
    # 0.4 averaged over 4 and over 6 questions can differ in the last bit.
    cells = [Cell("hard", "recall", 0.4, 4), Cell("easy", "recall", 2.4 / 6, 6)]
    low = weakest(cells)
    assert low is not None
    assert low.group == "easy"
    assert weakest(list(reversed(cells))) == low
