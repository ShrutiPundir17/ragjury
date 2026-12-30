"""Find the questions whose scores got worse (or better) from run A to run B.

Each metric has a pass rule, so a change can be read as a regression:

- **Recall:** passes when at least one gold span was retrieved (hit); the score is recall@k.
- **Faithfulness:** passes at or above the calibration cut-off (0.8); the score is the
  judge's 0-1 faithfulness.
- **Correctness:** passes on the judge's ``pass`` verdict; ``partial`` scores 0.5 and
  ``fail`` 0. Only for questions the docs answer.
- **Refusal:** passes when a question that should be declined was handled correctly.

A change is ``pass → fail`` or ``fail → pass`` when the pass rule flips, else ``lower`` or
``higher`` when only the score moved. Everything here is pure.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal

from ragjury.analysis.calibration import DEFAULT_FAITHFULNESS_CUTOFF
from ragjury.store.models import Result

Kind = Literal["pass → fail", "fail → pass", "lower", "higher"]
REGRESSION: Kind = "pass → fail"
FIX: Kind = "fail → pass"

METRICS = ("recall", "faithfulness", "correctness", "refusal")
"""Metrics compared, in display order."""

_CORRECTNESS = {"pass": 1.0, "partial": 0.5, "fail": 0.0}


@dataclass(frozen=True, slots=True)
class Outcome:
    """One question's per-metric results in one run (``None`` where it does not apply)."""

    question_id: str
    question_type: str
    hit: float | None = None
    recall: float | None = None
    faithfulness: float | None = None
    correctness: str | None = None
    refusal_correct: bool | None = None


def outcome_from_result(result: Result) -> Outcome:
    """The `Outcome` of a stored result."""
    return Outcome(
        question_id=result.question_id,
        question_type=result.question_type,
        hit=result.hit,
        recall=result.recall if result.hit is not None else None,
        faithfulness=result.faithfulness,
        # refusal_correct is set only for questions that should be declined; correctness
        # applies to the others.
        correctness=result.correctness if result.refusal_correct is None else None,
        refusal_correct=result.refusal_correct,
    )


@dataclass(frozen=True, slots=True)
class Change:
    """How one metric of one question changed from run A to run B.

    Attributes:
        question_id: The question.
        question_type: Its type, e.g. ``factual``.
        metric: One of `METRICS`.
        before: Run A's value as shown, e.g. ``pass`` or ``0.83``.
        after: Run B's value as shown.
        drop: Run A's score minus run B's; positive means worse.
        kind: ``pass → fail``, ``fail → pass``, ``lower`` or ``higher``.
    """

    question_id: str
    question_type: str
    metric: str
    before: str
    after: str
    drop: float
    kind: Kind


@dataclass(frozen=True, slots=True)
class _Reading:
    score: float
    passed: bool
    text: str


def _recall(o: Outcome, cutoff: float) -> _Reading | None:
    del cutoff
    if o.hit is None or o.recall is None:
        return None
    return _Reading(o.recall, o.hit > 0, f"{o.recall:.2f}")


def _faithfulness(o: Outcome, cutoff: float) -> _Reading | None:
    if o.faithfulness is None:
        return None
    return _Reading(o.faithfulness, o.faithfulness >= cutoff, f"{o.faithfulness:.2f}")


def _correctness(o: Outcome, cutoff: float) -> _Reading | None:
    del cutoff
    if o.correctness not in _CORRECTNESS:
        return None
    return _Reading(_CORRECTNESS[o.correctness], o.correctness == "pass", o.correctness)


def _refusal(o: Outcome, cutoff: float) -> _Reading | None:
    del cutoff
    if o.refusal_correct is None:
        return None
    ok = o.refusal_correct
    return _Reading(float(ok), ok, "correct" if ok else "wrong")


_READERS: dict[str, Callable[[Outcome, float], _Reading | None]] = {
    "recall": _recall,
    "faithfulness": _faithfulness,
    "correctness": _correctness,
    "refusal": _refusal,
}


def question_changes(
    a: Mapping[str, Outcome],
    b: Mapping[str, Outcome],
    cutoff: float = DEFAULT_FAITHFULNESS_CUTOFF,
) -> list[Change]:
    """Every metric that changed on a question both runs scored.

    Returns:
        Changes sorted worst first: by ``drop``, largest first, then by question and
        metric, so regressions lead and fixes come last.
    """
    changes = []
    for qid in sorted(a.keys() & b.keys()):
        before_outcome, after_outcome = a[qid], b[qid]
        for metric in METRICS:
            read = _READERS[metric]
            before, after = read(before_outcome, cutoff), read(after_outcome, cutoff)
            if before is None or after is None or before.score == after.score:
                continue
            if before.passed and not after.passed:
                kind: Kind = REGRESSION
            elif after.passed and not before.passed:
                kind = FIX
            else:
                kind = "lower" if after.score < before.score else "higher"
            changes.append(
                Change(
                    question_id=qid,
                    question_type=after_outcome.question_type,
                    metric=metric,
                    before=before.text,
                    after=after.text,
                    drop=before.score - after.score,
                    kind=kind,
                )
            )
    order = {metric: i for i, metric in enumerate(METRICS)}
    return sorted(changes, key=lambda c: (-c.drop, c.question_id, order[c.metric]))


def readings(
    outcome: Outcome, cutoff: float = DEFAULT_FAITHFULNESS_CUTOFF
) -> dict[str, tuple[str, bool]]:
    """Each metric that applies to the question: its value as shown and whether it passes.

    Metrics follow `METRICS` order and the pass rules above.
    """
    shown = {}
    for metric in METRICS:
        reading = _READERS[metric](outcome, cutoff)
        if reading is not None:
            shown[metric] = (reading.text, reading.passed)
    return shown
