"""Judge calibration: how well the LLM judge agrees with human labels.

For each metric it reports Cohen's kappa, percent agreement, a confusion matrix (rows are
the human's labels, columns the judge's) and the items where the two disagree, with the
judge's reasoning. Faithfulness is a 0-1 score for the judge but pass/fail for people, so
it is turned into pass/fail at a cut-off (0.8 by default) before comparing; the cut-off
is part of the report.

The judge scores each calibration item directly, through `judge_answer`, the same code
path as a normal run, so a change to the judge prompt is measured exactly as it will
behave. Items are self-contained snapshots, so no stored run is needed.

The plan's rule is enforced by the caller's choice of split: tune the prompt on
``tuning`` only, and report the final kappa on ``heldout`` only.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeVar, cast

from ragjury.judge.judge import judge_answer

if TYPE_CHECKING:
    from ragjury.datagen.labels import CalibrationItem, HumanLabel
    from ragjury.datagen.schema import QuestionType
    from ragjury.judge.judge import LLMJudge

DEFAULT_FAITHFULNESS_CUTOFF = 0.8
DEFAULT_REPORTS_DIR = Path("docs/calibration")
CalibratedMetric = Literal["faithfulness", "relevance", "correctness"]
CALIBRATED_METRICS: tuple[CalibratedMetric, ...] = ("faithfulness", "relevance", "correctness")
LABELS: dict[CalibratedMetric, tuple[str, ...]] = {
    "faithfulness": ("pass", "fail"),
    "relevance": ("3", "2", "1"),
    "correctness": ("pass", "partial", "fail"),
}
SplitChoice = Literal["tuning", "heldout", "all"]

_L = TypeVar("_L")


# --- agreement statistics ------------------------------------------------------------------


def percent_agreement(human: Sequence[_L], judge: Sequence[_L]) -> float:
    """Return the share of items where both give the same label.

    Raises:
        ValueError: If the sequences are empty or differ in length.
    """
    _check(human, judge)
    return sum(h == j for h, j in zip(human, judge, strict=True)) / len(human)


def cohen_kappa(human: Sequence[_L], judge: Sequence[_L]) -> float | None:
    """Return Cohen's kappa: agreement corrected for what chance alone would give.

    ``None`` when chance agreement is already 1 (both always give the same single
    label), where kappa is undefined.

    Raises:
        ValueError: If the sequences are empty or differ in length.
    """
    _check(human, judge)
    n = len(human)
    observed = percent_agreement(human, judge)
    human_counts = Counter(human)
    judge_counts = Counter(judge)
    expected = sum(human_counts[label] * judge_counts[label] for label in human_counts) / n**2
    if expected == 1:
        return None
    return (observed - expected) / (1 - expected)


def confusion_matrix(
    human: Sequence[_L], judge: Sequence[_L], labels: Sequence[_L]
) -> tuple[tuple[int, ...], ...]:
    """Count items by (human label, judge label); rows follow ``labels`` for the human.

    Raises:
        ValueError: If the sequences differ in length or hold a label not in ``labels``.
    """
    if len(human) != len(judge):
        msg = f"label sequences differ in length: {len(human)} and {len(judge)}"
        raise ValueError(msg)
    index = {label: i for i, label in enumerate(labels)}
    unknown = sorted({str(v) for v in (*human, *judge) if v not in index})
    if unknown:
        msg = f"labels not in {list(labels)}: {', '.join(unknown)}"
        raise ValueError(msg)
    counts = [[0] * len(labels) for _ in labels]
    for h, j in zip(human, judge, strict=True):
        counts[index[h]][index[j]] += 1
    return tuple(tuple(row) for row in counts)


def faithfulness_label(score: float, cutoff: float = DEFAULT_FAITHFULNESS_CUTOFF) -> str:
    """Turn a 0-1 faithfulness score into ``pass`` (at or above ``cutoff``) or ``fail``."""
    return "pass" if score >= cutoff else "fail"


def _check(human: Sequence[object], judge: Sequence[object]) -> None:
    if len(human) != len(judge):
        msg = f"label sequences differ in length: {len(human)} and {len(judge)}"
        raise ValueError(msg)
    if not human:
        raise ValueError("no labelled items to compare")


# --- judging the calibration items ---------------------------------------------------------


@dataclass(frozen=True, slots=True)
class JudgeVerdicts:
    """The judge's verdicts on one calibration item.

    Attributes:
        item_id: The calibration item.
        faithfulness: Supported-claim share, or ``None`` if the judge failed.
        relevance: 1-3, or ``None``.
        correctness: ``pass``, ``partial`` or ``fail``, or ``None``.
        reasoning: The judge's reasoning per metric.
        errors: Judge errors per metric.
    """

    item_id: str
    faithfulness: float | None
    relevance: int | None
    correctness: str | None
    reasoning: Mapping[str, str]
    errors: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class _ItemQuestion:
    question: str
    expected_answer: str
    answerable: bool
    type: QuestionType


def judge_item(judge: LLMJudge, item: CalibrationItem) -> JudgeVerdicts:
    """Judge one item exactly as a run's answer is judged."""
    judged = judge_answer(
        judge,
        _ItemQuestion(item.question, item.reference, item.answerable, item.question_type),
        item.answer,
        False,  # refused answers are never in the calibration set
        [f"[{p.chunk_id}]\n{p.text}" for p in item.passages],
    )
    return JudgeVerdicts(
        item_id=item.id,
        faithfulness=judged.faithfulness,
        relevance=judged.relevance,
        correctness=judged.correctness,
        reasoning={j.metric: j.reasoning for j in judged.judgments if j.reasoning},
        errors={j.metric: j.error for j in judged.judgments if j.error},
    )


def judge_items(
    judge: LLMJudge,
    items: Sequence[CalibrationItem],
    *,
    workers: int = 4,
    progress: Callable[[int, int], None] | None = None,
) -> list[JudgeVerdicts]:
    """Judge items in parallel; the result follows the order of ``items``.

    Raises:
        ValueError: If ``workers`` is below 1.
    """
    if workers < 1:
        raise ValueError("workers must be at least 1")
    verdicts: dict[str, JudgeVerdicts] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(judge_item, judge, item) for item in items]
        for done, future in enumerate(as_completed(futures), 1):
            result = future.result()
            verdicts[result.item_id] = result
            if progress is not None:
                progress(done, len(items))
    return [verdicts[item.id] for item in items]


# --- the report ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Disagreement:
    """One item where the human and the judge differ.

    Attributes:
        item_id: The calibration item.
        question_id: Its golden-set question.
        human: The human's label.
        judge: The judge's label.
        judge_score: For faithfulness, the judge's 0-1 score before the cut-off.
        reasoning: The judge's reasoning.
    """

    item_id: str
    question_id: str
    human: str
    judge: str
    judge_score: float | None
    reasoning: str


@dataclass(frozen=True, slots=True)
class MetricAgreement:
    """Agreement on one metric.

    Attributes:
        metric: ``faithfulness``, ``relevance`` or ``correctness``.
        labels: The label order of the confusion matrix.
        n: Items labelled by the human and judged without error.
        kappa: Cohen's kappa; ``None`` if undefined or ``n`` is 0.
        agreement: Percent agreement; ``None`` if ``n`` is 0.
        matrix: Counts by (human label, judge label).
        disagreements: The items where they differ.
        judge_errors: Labelled items the judge could not score; left out of ``n``.
    """

    metric: CalibratedMetric
    labels: tuple[str, ...]
    n: int
    kappa: float | None
    agreement: float | None
    matrix: tuple[tuple[int, ...], ...]
    disagreements: tuple[Disagreement, ...]
    judge_errors: int


@dataclass(frozen=True, slots=True)
class CalibrationReport:
    """Judge-human agreement on one split.

    Attributes:
        split: ``tuning``, ``heldout`` or ``all``.
        items: Items in the split.
        labelled: Of those, items with a human label in the chosen round.
        unlabelled: Ids of items still without a label.
        labellers: Who labelled them.
        judge_model: The judge model.
        prompt_versions: The judge prompt per metric.
        cutoff: The faithfulness cut-off used.
        metrics: One per metric.
    """

    split: SplitChoice
    items: int
    labelled: int
    unlabelled: tuple[str, ...]
    labellers: tuple[str, ...]
    judge_model: str
    prompt_versions: Mapping[CalibratedMetric, str]
    cutoff: float
    metrics: tuple[MetricAgreement, ...]


def in_split(items: Sequence[CalibrationItem], split: SplitChoice) -> list[CalibrationItem]:
    """Return the items of ``split`` (``all`` keeps every item)."""
    return [item for item in items if split == "all" or item.split == split]


def calibrate(
    items: Sequence[CalibrationItem],
    labels: Mapping[str, HumanLabel],
    verdicts: Sequence[JudgeVerdicts],
    *,
    split: SplitChoice,
    judge_model: str,
    prompt_versions: Mapping[CalibratedMetric, str],
    cutoff: float = DEFAULT_FAITHFULNESS_CUTOFF,
) -> CalibrationReport:
    """Compare human labels with judge verdicts on the items of ``split``.

    Raises:
        ValueError: If ``cutoff`` is outside 0-1.
    """
    if not 0 <= cutoff <= 1:
        raise ValueError("the faithfulness cut-off must be between 0 and 1")
    chosen = in_split(items, split)
    by_id = {v.item_id: v for v in verdicts}
    labelled = [item for item in chosen if item.id in labels]
    metrics = tuple(
        _agreement(metric, labelled, labels, by_id, cutoff) for metric in CALIBRATED_METRICS
    )
    return CalibrationReport(
        split=split,
        items=len(chosen),
        labelled=len(labelled),
        unlabelled=tuple(item.id for item in chosen if item.id not in labels),
        labellers=tuple(sorted({labels[item.id].labeller for item in labelled})),
        judge_model=judge_model,
        prompt_versions=dict(prompt_versions),
        cutoff=cutoff,
        metrics=metrics,
    )


def _agreement(
    metric: CalibratedMetric,
    labelled: Sequence[CalibrationItem],
    labels: Mapping[str, HumanLabel],
    verdicts: Mapping[str, JudgeVerdicts],
    cutoff: float,
) -> MetricAgreement:
    pairs: list[tuple[CalibrationItem, str, str, float | None, str]] = []
    errors = 0
    for item in labelled:
        verdict = verdicts.get(item.id)
        judged = _judge_label(metric, verdict, cutoff) if verdict else None
        if verdict is None or judged is None:
            errors += 1
            continue
        human = str(getattr(labels[item.id], metric))
        score = verdict.faithfulness if metric == "faithfulness" else None
        pairs.append((item, human, judged, score, verdict.reasoning.get(metric, "")))
    human_labels = [p[1] for p in pairs]
    judge_labels = [p[2] for p in pairs]
    return MetricAgreement(
        metric=metric,
        labels=LABELS[metric],
        n=len(pairs),
        kappa=cohen_kappa(human_labels, judge_labels) if pairs else None,
        agreement=percent_agreement(human_labels, judge_labels) if pairs else None,
        matrix=confusion_matrix(human_labels, judge_labels, LABELS[metric]),
        disagreements=tuple(
            Disagreement(item.id, item.question_id, human, judged, score, reasoning)
            for item, human, judged, score, reasoning in pairs
            if human != judged
        ),
        judge_errors=errors,
    )


def _judge_label(metric: CalibratedMetric, verdict: JudgeVerdicts, cutoff: float) -> str | None:
    if metric == "faithfulness":
        return (
            None
            if verdict.faithfulness is None
            else faithfulness_label(verdict.faithfulness, cutoff)
        )
    if metric == "relevance":
        return None if verdict.relevance is None else str(verdict.relevance)
    return verdict.correctness


def report_from_dict(data: Mapping[str, Any]) -> CalibrationReport:
    """Rebuild a report saved with ``dataclasses.asdict`` (``ragjury calibrate --out``).

    Raises:
        ValueError: If ``data`` is not a calibration report.
    """
    try:
        metrics = tuple(
            MetricAgreement(
                metric=m["metric"],
                labels=tuple(str(label) for label in m["labels"]),
                n=int(m["n"]),
                kappa=None if m["kappa"] is None else float(m["kappa"]),
                agreement=None if m["agreement"] is None else float(m["agreement"]),
                matrix=tuple(tuple(int(c) for c in row) for row in m["matrix"]),
                disagreements=tuple(
                    Disagreement(
                        item_id=str(d["item_id"]),
                        question_id=str(d["question_id"]),
                        human=str(d["human"]),
                        judge=str(d["judge"]),
                        judge_score=None if d["judge_score"] is None else float(d["judge_score"]),
                        reasoning=str(d["reasoning"]),
                    )
                    for d in m["disagreements"]
                ),
                judge_errors=int(m["judge_errors"]),
            )
            for m in data["metrics"]
        )
        return CalibrationReport(
            split=cast("SplitChoice", data["split"]),
            items=int(data["items"]),
            labelled=int(data["labelled"]),
            unlabelled=tuple(str(i) for i in data["unlabelled"]),
            labellers=tuple(str(n) for n in data["labellers"]),
            judge_model=str(data["judge_model"]),
            prompt_versions=dict(data["prompt_versions"]),
            cutoff=float(data["cutoff"]),
            metrics=metrics,
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"not a calibration report: {error!r}") from error
