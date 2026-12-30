"""Score a run per slice of the golden set, e.g. per question type or difficulty.

Each cell is the mean of one gated metric over the questions of one slice that it applies
to: recall@k over questions with gold spans, faithfulness over judged answers, the
correctness pass rate over questions the docs answer, and refusal accuracy over questions
that should be declined. A cell with no such question has no mean. Everything here is pure.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from ragjury.analysis.regressions import Outcome

SLICE_METRICS = ("recall", "faithfulness", "correctness", "refusal")
"""Metrics a slice is scored on, in display order."""


@dataclass(frozen=True, slots=True)
class Cell:
    """One metric over one slice: its mean (``None`` without data) and how many questions."""

    group: str
    metric: str
    mean: float | None
    n: int


@dataclass(frozen=True, slots=True)
class CellChange:
    """How one cell moved from run A to run B; ``change`` needs both means."""

    group: str
    metric: str
    before: float | None
    after: float | None
    change: float | None
    n_before: int
    n_after: int


def metric_value(outcome: Outcome, metric: str) -> float | None:
    """One question's score on a slice metric, or ``None`` where it does not apply."""
    if metric == "recall":
        return outcome.recall
    if metric == "faithfulness":
        return outcome.faithfulness
    if metric == "correctness":
        if outcome.correctness in ("pass", "partial", "fail"):
            return float(outcome.correctness == "pass")
        return None
    if metric == "refusal":
        return None if outcome.refusal_correct is None else float(outcome.refusal_correct)
    raise ValueError(f"unknown slice metric {metric!r}")


def group_order(groups: set[str], preferred: Sequence[str]) -> list[str]:
    """``groups`` in ``preferred`` order, then any others alphabetically."""
    known = [g for g in preferred if g in groups]
    return known + sorted(groups - set(known))


def slice_scores(
    outcomes: Mapping[str, Outcome],
    group_of: Callable[[Outcome], str | None],
    order: Sequence[str] = (),
    metrics: Sequence[str] = SLICE_METRICS,
) -> list[Cell]:
    """A cell per slice and metric, slices in ``order``; questions without a slice are left out.

    Args:
        outcomes: A run's per-question results.
        group_of: The slice of a question, e.g. its type; ``None`` leaves it out.
        order: Preferred slice order; slices not in it follow alphabetically.
        metrics: Metrics to score, in order.
    """
    values: dict[tuple[str, str], list[float]] = {}
    groups: set[str] = set()
    for outcome in outcomes.values():
        group = group_of(outcome)
        if group is None:
            continue
        groups.add(group)
        for metric in metrics:
            value = metric_value(outcome, metric)
            if value is not None:
                values.setdefault((group, metric), []).append(value)
    cells = []
    for group in group_order(groups, order):
        for metric in metrics:
            scores = values.get((group, metric), [])
            # fsum is exact, so a mean is the same on every Python version (3.12 changed sum).
            mean = math.fsum(scores) / len(scores) if scores else None
            cells.append(Cell(group, metric, mean, len(scores)))
    return cells


def slice_changes(before: Sequence[Cell], after: Sequence[Cell]) -> list[CellChange]:
    """Pair the cells of two runs by slice and metric, in ``after``'s order then ``before``'s."""
    old = {(c.group, c.metric): c for c in before}
    new = {(c.group, c.metric): c for c in after}
    keys = list(new) + [key for key in old if key not in new]
    changes = []
    for key in keys:
        a, b = old.get(key), new.get(key)
        a_mean = a.mean if a else None
        b_mean = b.mean if b else None
        change = None if a_mean is None or b_mean is None else b_mean - a_mean
        changes.append(
            CellChange(key[0], key[1], a_mean, b_mean, change, a.n if a else 0, b.n if b else 0)
        )
    return changes


def weakest(cells: Sequence[Cell], min_n: int = 3) -> Cell | None:
    """The cell with the lowest mean among those with at least ``min_n`` questions.

    Means equal to 9 decimals tie; a tie goes to the cell with more questions, the
    better-supported weakness, then to the first slice and metric by name.
    """
    scored = [(c, c.mean) for c in cells if c.mean is not None and c.n >= min_n]
    if not scored:
        return None
    return min(
        scored, key=lambda pair: (round(pair[1], 9), -pair[0].n, pair[0].group, pair[0].metric)
    )[0]
