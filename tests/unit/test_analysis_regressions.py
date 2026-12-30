"""Tests for ragjury.analysis.regressions."""

from __future__ import annotations

import pytest

from ragjury.analysis.regressions import (
    Outcome,
    outcome_from_result,
    question_changes,
    readings,
)
from ragjury.store.models import Result


def outcome(qid: str = "q1", **fields: object) -> Outcome:
    return Outcome(qid, "factual", **fields)  # type: ignore[arg-type]


def changes(before: Outcome, after: Outcome) -> list[tuple[str, str, str, float, str]]:
    found = question_changes({before.question_id: before}, {after.question_id: after})
    return [(c.metric, c.before, c.after, c.drop, c.kind) for c in found]


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        ("pass", "fail", ("pass", "fail", 1.0, "pass → fail")),
        ("pass", "partial", ("pass", "partial", 0.5, "pass → fail")),
        ("partial", "fail", ("partial", "fail", 0.5, "lower")),
        ("fail", "pass", ("fail", "pass", -1.0, "fail → pass")),
        ("fail", "partial", ("fail", "partial", -0.5, "higher")),
    ],
)
def test_correctness_verdicts(before: str, after: str, expected: tuple[object, ...]) -> None:
    assert changes(outcome(correctness=before), outcome(correctness=after)) == [
        ("correctness", *expected)
    ]


def test_faithfulness_passes_at_the_cutoff() -> None:
    [(metric, before, after, drop, kind)] = changes(
        outcome(faithfulness=0.8), outcome(faithfulness=0.5)
    )
    assert (metric, before, after, kind) == ("faithfulness", "0.80", "0.50", "pass → fail")
    assert drop == pytest.approx(0.3)
    assert changes(outcome(faithfulness=1.0), outcome(faithfulness=0.9))[0][4] == "lower"
    assert changes(outcome(faithfulness=0.5), outcome(faithfulness=0.9))[0][4] == "fail → pass"


def test_recall_passes_on_a_hit() -> None:
    assert changes(outcome(hit=1.0, recall=1.0), outcome(hit=0.0, recall=0.0)) == [
        ("recall", "1.00", "0.00", 1.0, "pass → fail")
    ]
    assert changes(outcome(hit=1.0, recall=1.0), outcome(hit=1.0, recall=0.5))[0][4] == "lower"


def test_refusal() -> None:
    assert changes(outcome(refusal_correct=True), outcome(refusal_correct=False)) == [
        ("refusal", "correct", "wrong", 1.0, "pass → fail")
    ]


def test_unchanged_or_unscored_metrics_are_skipped() -> None:
    assert changes(outcome(faithfulness=0.9), outcome(faithfulness=0.9)) == []
    assert changes(outcome(faithfulness=0.9), outcome(faithfulness=None)) == []
    assert changes(outcome(correctness="unknown"), outcome(correctness="pass")) == []


def test_only_shared_questions_count_and_worst_comes_first() -> None:
    a = {
        "q1": outcome("q1", correctness="pass", faithfulness=1.0),
        "q2": outcome("q2", correctness="pass"),
        "q3": outcome("q3", correctness="fail"),
        "only-a": outcome("only-a", correctness="pass"),
    }
    b = {
        "q1": outcome("q1", correctness="partial", faithfulness=0.0),
        "q2": outcome("q2", correctness="fail"),
        "q3": outcome("q3", correctness="pass"),
        "only-b": outcome("only-b", correctness="fail"),
    }
    found = [(c.question_id, c.metric, c.drop) for c in question_changes(a, b)]
    assert found == [
        ("q1", "faithfulness", 1.0),
        ("q2", "correctness", 1.0),
        ("q1", "correctness", 0.5),
        ("q3", "correctness", -1.0),
    ]


def test_outcome_from_result_separates_answerable_and_declined_questions() -> None:
    answerable = outcome_from_result(
        Result(
            run_id="r",
            question_id="q1",
            question_type="factual",
            hit=1.0,
            recall=0.5,
            correctness="pass",
        )
    )
    assert (answerable.recall, answerable.correctness, answerable.refusal_correct) == (
        0.5,
        "pass",
        None,
    )
    declined = outcome_from_result(
        Result(
            run_id="r",
            question_id="u1",
            question_type="unanswerable",
            recall=0.0,
            correctness="fail",
            refusal_correct=True,
        )
    )
    # No gold spans means no recall, and correctness does not apply to a question to decline.
    assert (declined.recall, declined.correctness, declined.refusal_correct) == (None, None, True)


def test_readings_show_each_metric_that_applies() -> None:
    answered = Outcome(
        "q1", "factual", hit=0.0, recall=0.0, faithfulness=0.9, correctness="partial"
    )
    assert readings(answered) == {
        "recall": ("0.00", False),
        "faithfulness": ("0.90", True),
        "correctness": ("partial", False),
    }
    declined = Outcome("u1", "unanswerable", refusal_correct=True)
    assert readings(declined) == {"refusal": ("correct", True)}
