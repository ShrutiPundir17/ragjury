"""Tests for ragjury.analysis.compare."""

from __future__ import annotations

import json

import pytest

from ragjury.analysis.compare import (
    compare_latency,
    compare_metric,
    compare_runs,
    comparison_notes,
    config_diff,
    config_rows,
)
from ragjury.gate.snapshot import QuestionScores, RunSnapshot


def snap(
    scores: dict[str, QuestionScores],
    *,
    run_id: str = "r",
    judge: str | None = "judge",
    dataset: str = "d",
    corpus: str = "c",
    k: int = 5,
) -> RunSnapshot:
    return RunSnapshot(run_id, "cfg", "h", dataset, corpus, k, judge, scores)


def recall_run(values: list[float | None]) -> RunSnapshot:
    return snap({f"q{i:02d}": QuestionScores(recall=v) for i, v in enumerate(values)})


def test_a_consistent_drop_is_worse() -> None:
    delta = compare_metric("recall", recall_run([1.0] * 12), recall_run([0.5] * 12))
    assert delta.verdict == "worse"
    assert delta.paired == 12
    assert delta.change is not None
    assert delta.change.mean == pytest.approx(-0.5)
    assert delta.p_value is not None
    assert delta.p_value < 0.05
    assert delta.a is not None and delta.b is not None
    assert (delta.a.mean, delta.b.mean) == (1.0, 0.5)


def test_a_consistent_rise_is_better() -> None:
    delta = compare_metric("recall", recall_run([0.2] * 12), recall_run([0.9] * 12))
    assert delta.verdict == "better"


def test_a_mixed_change_is_not_significant() -> None:
    a = recall_run([1.0, 0.0] * 6)
    b = recall_run([0.0, 1.0] * 6)
    delta = compare_metric("recall", a, b)
    assert delta.verdict == "no significant change"
    assert delta.change is not None
    assert delta.change.mean == 0.0


def test_identical_runs_never_change() -> None:
    delta = compare_metric("recall", recall_run([0.5] * 20), recall_run([0.5] * 20))
    assert delta.verdict == "no significant change"
    assert delta.p_value == 1.0


def test_only_questions_scored_in_both_are_paired() -> None:
    a = recall_run([1.0, 1.0, None, 1.0])
    b = recall_run([0.0, None, 0.0])
    delta = compare_metric("recall", a, b)
    assert delta.paired == 1
    assert delta.a is not None and delta.a.n == 3
    assert delta.b is not None and delta.b.n == 2


def test_nothing_in_common_is_not_comparable() -> None:
    unjudged = snap({"q1": QuestionScores(recall=1.0)})
    judged = snap({"q1": QuestionScores(recall=1.0, faithfulness=0.9)})
    delta = compare_metric("faithfulness", unjudged, judged)
    assert delta.verdict == "not comparable"
    assert delta.change is None and delta.p_value is None and delta.a is None
    assert delta.b is not None and delta.b.mean == pytest.approx(0.9)


def test_the_alpha_decides_significance() -> None:
    a, b = recall_run([1.0] * 4), recall_run([0.0] * 4)  # exact p = 2 / 16
    assert compare_metric("recall", a, b, alpha=0.05).verdict == "no significant change"
    assert compare_metric("recall", a, b, alpha=0.2).verdict == "worse"


def test_compare_runs_covers_the_gated_metrics_in_order() -> None:
    deltas = compare_runs(recall_run([1.0]), recall_run([1.0]))
    assert [d.metric for d in deltas] == ["recall", "faithfulness", "correctness", "refusal"]


def latency_run(ms: float, cached: bool = False, n: int = 10) -> RunSnapshot:
    return snap({f"q{i}": QuestionScores(latency_ms=ms, cached=cached) for i in range(n)})


def test_latency_compares_generated_answers() -> None:
    delta = compare_latency(latency_run(1000.0), latency_run(1500.0))
    assert (delta.a, delta.b) == (1000.0, 1500.0)
    assert delta.change == pytest.approx(0.5)


def test_latency_of_cached_runs_is_not_compared() -> None:
    delta = compare_latency(latency_run(1000.0), latency_run(0.0, cached=True))
    assert delta.a == 1000.0
    assert delta.b is None and delta.change is None


def test_notes_name_what_differs() -> None:
    a = snap({"q1": QuestionScores(), "q2": QuestionScores()}, judge=None, dataset="d1", k=5)
    b = snap({"q2": QuestionScores()}, judge="phi4", dataset="d2", corpus="other", k=1)
    notes = comparison_notes(a, b)
    assert notes == [
        "Run A was judged by nobody and run B by phi4, so judge scores may not be comparable.",
        "Different golden-set files: compared on the 1 questions they share.",
        "The runs used different corpora.",
        "Recall is at k = 5 in run A and k = 1 in run B.",
    ]
    assert comparison_notes(a, a) == []


A = json.dumps({"name": "base", "top_k": 5, "reranker": None, "extra": {"x": 1, "y": 2}})
B = json.dumps(
    {"name": "other", "top_k": 1, "reranker": None, "extra": {"x": 1, "y": 3}, "new": True}
)


def test_config_rows_flatten_nested_settings() -> None:
    assert config_rows(A, B) == [
        ("name", "base", "other"),
        ("top_k", 5, 1),
        ("reranker", None, None),
        ("extra.x", 1, 1),
        ("extra.y", 2, 3),
        ("new", None, True),
    ]


def test_config_diff_keeps_real_differences() -> None:
    assert config_diff(A, B) == [("top_k", 5, 1), ("extra.y", 2, 3), ("new", None, True)]
    assert config_diff(A, A) == []
