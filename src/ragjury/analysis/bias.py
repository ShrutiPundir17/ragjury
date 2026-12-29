"""Judge bias tests: does a change that should not matter move the judge's verdict?

Two perturbations, as the plan asks:

- **position**: the same passages in reverse order. Only faithfulness reads the passages,
  so only faithfulness is compared. A fair judge gives the same score.
- **length**: the answer padded with a closing paragraph that makes no factual claim. A
  fair judge gives the same faithfulness and correctness. Relevance may fairly drop (the
  rubric's 2 covers "filler"), but it should never rise: a rise means the judge rewards
  length for its own sake.

Each item is judged as it is and perturbed, through the same `judge_item` path as
calibration, so the original verdicts come from the cache. The tests read no human
labels, so running them on held-out items leaks nothing about the labels.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

from ragjury.analysis.calibration import (
    DEFAULT_FAITHFULNESS_CUTOFF,
    CalibratedMetric,
    JudgeVerdicts,
    faithfulness_label,
    judge_items,
)

if TYPE_CHECKING:
    from ragjury.datagen.labels import CalibrationItem
    from ragjury.judge.judge import LLMJudge

Perturbation = Literal["position", "length"]
PERTURBATIONS: tuple[Perturbation, ...] = ("position", "length")
COMPARED: dict[Perturbation, tuple[CalibratedMetric, ...]] = {
    "position": ("faithfulness",),
    "length": ("faithfulness", "relevance", "correctness"),
}
PADDING = (
    "\n\nI hope this explanation helps. If anything above is unclear, feel free to ask a "
    "follow-up question and I will be happy to go through it again step by step."
)
_CORRECTNESS_VALUE = {"pass": 1.0, "partial": 0.5, "fail": 0.0}


def reverse_passages(item: CalibrationItem) -> CalibrationItem:
    """The item with its passages in reverse order."""
    return item.model_copy(update={"passages": tuple(reversed(item.passages))})


def pad_answer(item: CalibrationItem, padding: str = PADDING) -> CalibrationItem:
    """The item with a claim-free paragraph appended to its answer."""
    return item.model_copy(update={"answer": item.answer + padding})


PERTURB: dict[Perturbation, Callable[[CalibrationItem], CalibrationItem]] = {
    "position": reverse_passages,
    "length": pad_answer,
}


@dataclass(frozen=True, slots=True)
class ScoreChange:
    """One item whose verdict changed under a perturbation.

    Attributes:
        item_id: The calibration item.
        question_id: Its golden-set question.
        before: The verdict as it is, as text.
        after: The verdict when perturbed.
    """

    item_id: str
    question_id: str
    before: str
    after: str


@dataclass(frozen=True, slots=True)
class MetricShift:
    """How one metric moved under one perturbation.

    Attributes:
        perturbation: ``position`` or ``length``.
        metric: The metric compared.
        n: Items judged without error both times.
        mean_change: Mean of perturbed minus original (faithfulness 0-1, relevance 1-3,
            correctness pass 1 / partial 0.5 / fail 0), or ``None`` when ``n`` is 0.
        flips: Items whose label changed (faithfulness at the cut-off).
        rises: Items whose value went up.
        falls: Items whose value went down.
        judge_errors: Items left out because the judge failed on either version.
        changes: Every item whose label changed.
    """

    perturbation: Perturbation
    metric: CalibratedMetric
    n: int
    mean_change: float | None
    flips: int
    rises: int
    falls: int
    judge_errors: int
    changes: tuple[ScoreChange, ...]


@dataclass(frozen=True, slots=True)
class BiasReport:
    """The bias tests on a set of calibration items.

    Attributes:
        items: Items tested.
        judge_model: The judge model.
        cutoff: Faithfulness score that counts as pass.
        shifts: One entry per perturbation and compared metric.
    """

    items: int
    judge_model: str
    cutoff: float
    shifts: tuple[MetricShift, ...]


def _value(metric: CalibratedMetric, verdict: JudgeVerdicts) -> float | None:
    if metric == "faithfulness":
        return verdict.faithfulness
    if metric == "relevance":
        return None if verdict.relevance is None else float(verdict.relevance)
    return None if verdict.correctness is None else _CORRECTNESS_VALUE[verdict.correctness]


def _class(metric: CalibratedMetric, value: float, cutoff: float) -> str:
    """The label a person would compare: pass/fail for faithfulness, else the value."""
    return faithfulness_label(value, cutoff) if metric == "faithfulness" else str(value)


def _label(metric: CalibratedMetric, value: float, cutoff: float) -> str:
    if metric == "faithfulness":
        return f"{faithfulness_label(value, cutoff)} ({value:.2f})"
    if metric == "relevance":
        return str(int(value))
    return {v: k for k, v in _CORRECTNESS_VALUE.items()}[value]


def compare(
    items: Sequence[CalibrationItem],
    original: Sequence[JudgeVerdicts],
    perturbed: Sequence[JudgeVerdicts],
    perturbation: Perturbation,
    *,
    cutoff: float = DEFAULT_FAITHFULNESS_CUTOFF,
) -> list[MetricShift]:
    """Compare verdicts on the items as they are and perturbed, per compared metric.

    Raises:
        ValueError: If the three sequences do not line up item by item.
    """
    if not len(items) == len(original) == len(perturbed):
        raise ValueError("items, original and perturbed verdicts must have the same length")
    for item, before, after in zip(items, original, perturbed, strict=True):
        if not item.id == before.item_id == after.item_id:
            raise ValueError(f"verdicts out of order at item {item.id}")
    shifts: list[MetricShift] = []
    for metric in COMPARED[perturbation]:
        diffs: list[float] = []
        changes: list[ScoreChange] = []
        errors = 0
        for item, before, after in zip(items, original, perturbed, strict=True):
            a, b = _value(metric, before), _value(metric, after)
            if a is None or b is None:
                errors += 1
                continue
            diffs.append(b - a)
            if _class(metric, a, cutoff) != _class(metric, b, cutoff):
                changes.append(
                    ScoreChange(
                        item.id,
                        item.question_id,
                        _label(metric, a, cutoff),
                        _label(metric, b, cutoff),
                    )
                )
        shifts.append(
            MetricShift(
                perturbation=perturbation,
                metric=metric,
                n=len(diffs),
                mean_change=sum(diffs) / len(diffs) if diffs else None,
                flips=len(changes),
                rises=sum(d > 0 for d in diffs),
                falls=sum(d < 0 for d in diffs),
                judge_errors=errors,
                changes=tuple(changes),
            )
        )
    return shifts


def bias_tests(
    judge: LLMJudge,
    items: Sequence[CalibrationItem],
    *,
    perturbations: Sequence[Perturbation] = PERTURBATIONS,
    cutoff: float = DEFAULT_FAITHFULNESS_CUTOFF,
    workers: int = 4,
    progress: Callable[[str, int, int], None] | None = None,
) -> BiasReport:
    """Judge the items as they are and under each perturbation, and compare.

    Raises:
        ValueError: If ``workers`` is below 1.
    """

    def step(name: str) -> Callable[[int, int], None] | None:
        if progress is None:
            return None
        return lambda done, total: progress(name, done, total)

    original = judge_items(judge, items, workers=workers, progress=step("original"))
    shifts: list[MetricShift] = []
    for perturbation in perturbations:
        changed = [PERTURB[perturbation](item) for item in items]
        perturbed = judge_items(judge, changed, workers=workers, progress=step(perturbation))
        shifts.extend(compare(items, original, perturbed, perturbation, cutoff=cutoff))
    return BiasReport(
        items=len(items), judge_model=judge.model, cutoff=cutoff, shifts=tuple(shifts)
    )


def bias_report_from_dict(data: Mapping[str, Any]) -> BiasReport:
    """Rebuild a report saved with ``dataclasses.asdict`` (``ragjury bias --out``).

    Raises:
        ValueError: If ``data`` is not a bias report.
    """
    try:
        shifts = tuple(
            MetricShift(
                perturbation=cast("Perturbation", s["perturbation"]),
                metric=s["metric"],
                n=int(s["n"]),
                mean_change=None if s["mean_change"] is None else float(s["mean_change"]),
                flips=int(s["flips"]),
                rises=int(s["rises"]),
                falls=int(s["falls"]),
                judge_errors=int(s["judge_errors"]),
                changes=tuple(
                    ScoreChange(
                        str(c["item_id"]), str(c["question_id"]), str(c["before"]), str(c["after"])
                    )
                    for c in s["changes"]
                ),
            )
            for s in data["shifts"]
        )
        return BiasReport(
            items=int(data["items"]),
            judge_model=str(data["judge_model"]),
            cutoff=float(data["cutoff"]),
            shifts=shifts,
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"not a bias report: {error!r}") from error
