"""Human labels for judge calibration: the calibration set and the label log.

The calibration set is a self-contained snapshot of 50 answers to label: each item holds
the question, the reference answer, the pipeline's answer and the exact passages it was
given. Labels therefore never depend on ``runs.db``, which is local and git-ignored, and
the set and its labels can be committed and reproduced.

Items are drawn from two stored runs, stratified by question type with `smoke_quotas`:
most from the baseline, and some from a deliberately weak config (e.g. ``top_k: 1``), so
that enough answers are likely to be bad. Refused answers are left out: the judge scores
those by rule, so there is nothing to calibrate. Each item is assigned to the **tuning**
split (used to improve the judge prompt) or the **held-out** split (used only to report
the final agreement), stratified by source.

Labels are appended to a log, never edited: a later label for the same item and round
replaces the earlier one, and the history stays. Rounds support the plan's consistency
check: label everything in round 1, then re-label some items in round 2 a week later.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ragjury.datagen.schema import QUESTION_TYPES, QuestionType
from ragjury.datagen.smoke import smoke_quotas
from ragjury.exceptions import DatasetError

if TYPE_CHECKING:
    from ragjury.datagen.schema import GoldenQuestion
    from ragjury.store.db import RunStore

Split = Literal["tuning", "heldout"]
ItemSource = Literal["baseline", "weak"]
FaithfulnessLabel = Literal["pass", "fail"]
RelevanceLabel = Literal[1, 2, 3]
CorrectnessLabel = Literal["pass", "partial", "fail"]

DEFAULT_LABELS_DIR = Path("data/labels")
DEFAULT_SET_SIZE = 50
DEFAULT_WEAK_COUNT = 15
DEFAULT_TUNING_COUNT = 20
DEFAULT_SEED = 42

_ModelT = TypeVar("_ModelT", bound=BaseModel)


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Passage(_Frozen):
    """One retrieved passage as the pipeline saw it."""

    chunk_id: str = Field(min_length=1)
    text: str


class CalibrationItem(_Frozen):
    """One answer to label.

    Attributes:
        id: ``c01`` to ``c50``, in a shuffled order that hides the source.
        question_id: Golden-set id.
        question_type: Golden-set type.
        question: The question.
        reference: The golden set's reference answer.
        answerable: Whether the corpus answers the question.
        answer: The pipeline's answer.
        passages: The passages the answer was generated from, best first.
        run_id: The stored run the answer comes from.
        config_name: That run's pipeline config.
        source: ``baseline`` or ``weak``; never shown while labelling.
        split: ``tuning`` or ``heldout``.
    """

    id: str = Field(pattern=r"^c\d{2,}$")
    question_id: str = Field(min_length=1)
    question_type: QuestionType
    question: str = Field(min_length=1)
    reference: str = Field(min_length=1)
    answerable: bool
    answer: str = Field(min_length=1)
    passages: tuple[Passage, ...]
    run_id: str = Field(min_length=1)
    config_name: str = Field(min_length=1)
    source: ItemSource
    split: Split


class HumanLabel(_Frozen):
    """One person's verdicts on one item.

    Attributes:
        item_id: The calibration item.
        question_id: Its golden-set question, for joining with runs.
        run_id: The run its answer comes from.
        faithfulness: ``pass`` if every claim is supported by the passages.
        relevance: 1-3, as in the judge's rubric.
        correctness: ``pass``, ``partial`` or ``fail`` against the reference.
        labeller: Who labelled it.
        round: 1 for the first pass; 2 or more for re-labelling.
        note: Optional reasoning.
        created_at: When it was labelled (UTC).
    """

    item_id: str = Field(min_length=1)
    question_id: str = Field(min_length=1)
    run_id: str = Field(min_length=1)
    faithfulness: FaithfulnessLabel
    relevance: RelevanceLabel
    correctness: CorrectnessLabel
    labeller: str = Field(min_length=1)
    round: int = Field(default=1, ge=1)
    note: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


@dataclass(frozen=True, slots=True)
class LabelPaths:
    """Where the calibration set and labels live."""

    calibration_set: Path
    labels: Path

    @classmethod
    def in_dir(cls, labels_dir: Path = DEFAULT_LABELS_DIR) -> LabelPaths:
        """Use the standard file names inside ``labels_dir``."""
        return cls(labels_dir / "calibration_set.jsonl", labels_dir / "human_labels.jsonl")


def read_items(path: Path) -> list[CalibrationItem]:
    """Read a calibration set.

    Raises:
        DatasetError: If the file is missing, a line is invalid, or ids repeat.
    """
    items = _parse(path, CalibrationItem)
    repeated = sorted(k for k, n in Counter(i.id for i in items).items() if n > 1)
    if repeated:
        msg = f"{path}: repeated item ids: {', '.join(repeated[:3])}"
        raise DatasetError(msg)
    return items


def write_items(path: Path, items: Iterable[CalibrationItem]) -> None:
    """Write a calibration set, one JSON object per line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(item.model_dump_json() + "\n" for item in items), "utf-8")


@dataclass(slots=True)
class LabelLog:
    """Every label given, oldest first.

    Args:
        history: Labels in the order they were given.
    """

    history: list[HumanLabel] = field(default_factory=list)

    @classmethod
    def read(cls, path: Path) -> LabelLog:
        """Read a label log; a missing file is an empty log.

        Raises:
            DatasetError: If a line is not a valid label.
        """
        if not path.exists():
            return cls()
        return cls(_parse(path, HumanLabel))

    def append(self, path: Path, label: HumanLabel) -> None:
        """Add a label to the file and to this log."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(label.model_dump_json(exclude_none=True) + "\n")
        self.history.append(label)

    def current(self, round_: int = 1) -> dict[str, HumanLabel]:
        """Return each item's latest label in ``round_``."""
        latest: dict[str, HumanLabel] = {}
        for label in self.history:
            if label.round == round_:
                latest[label.item_id] = label
        return latest


def _parse(path: Path, model: type[_ModelT]) -> list[_ModelT]:
    """Read one model per non-blank line, naming the line of any invalid record."""
    if not path.is_file():
        msg = f"{path} not found"
        raise DatasetError(msg)
    records: list[_ModelT] = []
    for number, line in enumerate(path.read_text("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            records.append(model.model_validate_json(line))
        except ValidationError as error:
            msg = f"{path}:{number}: invalid {model.__name__}: {error.errors()[0]['msg']}"
            raise DatasetError(msg) from error
    return records


@dataclass(frozen=True, slots=True)
class Candidate:
    """A stored answer that could be labelled; `sample_calibration_set` picks from these."""

    question_id: str
    question_type: QuestionType
    question: str
    reference: str
    answerable: bool
    answer: str
    passages: tuple[Passage, ...]
    run_id: str
    config_name: str


def sample_calibration_set(
    baseline: Sequence[Candidate],
    weak: Sequence[Candidate],
    *,
    size: int = DEFAULT_SET_SIZE,
    weak_count: int = DEFAULT_WEAK_COUNT,
    tuning_count: int = DEFAULT_TUNING_COUNT,
    seed: int = DEFAULT_SEED,
) -> list[CalibrationItem]:
    """Draw the calibration set: ``weak_count`` weak answers and the rest from the baseline.

    Both draws are stratified by question type. A question drawn from the weak run is not
    drawn again from the baseline, so no question is labelled twice. Item ids are assigned
    in a shuffled order, and ``tuning_count`` items go to the tuning split, stratified by
    source. The same inputs and seed always give the same set.

    Raises:
        DatasetError: If the counts are inconsistent or a run has too few answers.
    """
    if not 0 <= weak_count <= size or not 0 < tuning_count < size:
        msg = f"need 0 <= weak ({weak_count}) <= size ({size}) and 0 < tuning < size"
        raise DatasetError(msg)
    rng = random.Random(seed)
    weak_picked = _stratified(weak, weak_count, rng, "weak run")
    taken = {c.question_id for c in weak_picked}
    base_picked = _stratified(
        [c for c in baseline if c.question_id not in taken], size - weak_count, rng, "baseline"
    )
    drawn: list[tuple[Candidate, ItemSource]] = [(c, "weak") for c in weak_picked]
    drawn += [(c, "baseline") for c in base_picked]
    rng.shuffle(drawn)
    tuning = _tuning_positions(drawn, tuning_count, rng)
    width = max(2, len(str(size)))
    return [
        CalibrationItem(
            id=f"c{number:0{width}d}",
            question_id=c.question_id,
            question_type=c.question_type,
            question=c.question,
            reference=c.reference,
            answerable=c.answerable,
            answer=c.answer,
            passages=c.passages,
            run_id=c.run_id,
            config_name=c.config_name,
            source=source,
            split="tuning" if position in tuning else "heldout",
        )
        for position, (number, (c, source)) in enumerate(enumerate(drawn, 1))
    ]


def _stratified(
    pool: Sequence[Candidate], count: int, rng: random.Random, name: str
) -> list[Candidate]:
    if count == 0:
        return []
    if len(pool) < count:
        msg = f"the {name} has {len(pool)} usable answers; {count} are needed"
        raise DatasetError(msg)
    counts: Mapping[QuestionType, int] = Counter(c.question_type for c in pool)
    present = [kind for kind in QUESTION_TYPES if counts.get(kind, 0) > 0]
    # With fewer seats than types, a quota of one per type is impossible: draw plainly.
    if count < len(present):
        return rng.sample(list(pool), count)
    quotas = smoke_quotas(counts, count)
    picked: list[Candidate] = []
    for kind in QUESTION_TYPES:
        of_kind = [c for c in pool if c.question_type == kind]
        picked += rng.sample(of_kind, quotas.get(kind, 0))
    return picked


def _tuning_positions(
    drawn: Sequence[tuple[Candidate, ItemSource]], tuning_count: int, rng: random.Random
) -> set[int]:
    """Pick tuning items so each source has its proportional share of them."""
    by_source: dict[ItemSource, list[int]] = {"weak": [], "baseline": []}
    for position, (_, source) in enumerate(drawn):
        by_source[source].append(position)
    weak_share = round(tuning_count * len(by_source["weak"]) / len(drawn))
    weak_share = min(weak_share, len(by_source["weak"]))
    base_share = min(tuning_count - weak_share, len(by_source["baseline"]))
    return set(rng.sample(by_source["weak"], weak_share)) | set(
        rng.sample(by_source["baseline"], base_share)
    )


def candidates_from_run(
    store: RunStore,
    run_id: str,
    questions: Sequence[GoldenQuestion],
    chunk_texts: Mapping[str, str],
) -> list[Candidate]:
    """Return a stored run's labellable answers: answered, without error, not refused.

    Raises:
        KeyError: If the run does not exist.
        DatasetError: If a result's question or a retrieved chunk is missing.
    """
    run = store.get_run(run_id)
    if run is None:
        raise KeyError(run_id)
    config_name = json.loads(run.config_json).get("name", "unnamed")
    by_id = {q.id: q for q in questions}
    candidates = []
    for result in store.results(run_id):
        if result.error is not None or result.refused or not result.answer:
            continue
        question = by_id.get(result.question_id)
        if question is None:
            msg = f"run {run_id} has a result for {result.question_id}, not in the golden set"
            raise DatasetError(msg)
        ids: list[str] = json.loads(result.retrieved_ids)
        missing = [i for i in ids if i not in chunk_texts]
        if missing:
            msg = f"run {run_id}: retrieved chunks not in the corpus: {', '.join(missing[:3])}"
            raise DatasetError(msg)
        candidates.append(
            Candidate(
                question_id=question.id,
                question_type=question.type,
                question=question.question,
                reference=question.expected_answer,
                answerable=question.answerable,
                answer=result.answer,
                passages=tuple(Passage(chunk_id=i, text=chunk_texts[i]) for i in ids),
                run_id=run_id,
                config_name=config_name,
            )
        )
    return candidates
