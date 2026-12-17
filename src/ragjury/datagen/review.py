"""Human review of golden-set candidates: accept, edit or reject each one.

Every decision is appended to a JSONL log (``review_decisions.jsonl``); the latest decision
for a candidate wins, so a decision can be changed later and the full history stays on
disk. The golden set (``golden_set.jsonl``) is rebuilt from that log after every decision:
the accepted candidates, with the reviewer's edits applied, plus any questions written by
hand (``handwritten.jsonl``).

Accepted questions get stable ids ``q001``, ``q002``, … in the order they were first
accepted. An id is never reused: a candidate that is accepted, rejected and accepted
again keeps its first id, and the ids of rejected questions are not handed out again.

This module holds no UI code, so the Streamlit Review page stays thin and everything here
is tested directly.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from ragjury.datagen.schema import (
    QUESTION_TYPES,
    Difficulty,
    GoldenQuestion,
    GoldSpan,
    QuestionType,
    read_questions,
)
from ragjury.exceptions import DatasetError

ReviewStatus = Literal["pending", "accepted", "rejected"]
RejectReason = Literal["vague", "keyword_matched", "wrong_answer", "duplicate", "other"]

REJECT_REASONS: tuple[RejectReason, ...] = (
    "vague",
    "keyword_matched",
    "wrong_answer",
    "duplicate",
    "other",
)
"""Why a candidate was rejected; the first three are the plan's rejection criteria."""

GOLDEN_TARGETS: Mapping[QuestionType, int] = {
    "factual": 30,
    "multi_hop": 20,
    "comparison": 12,
    "procedural": 15,
    "numeric": 8,
    "unanswerable": 10,
    "adversarial": 5,
}
"""How many questions of each type the final golden set holds (100 in all)."""

DEFAULT_DATA_DIR = Path("data/golden")
DEFAULT_CORPUS_DIR = Path("data/corpus/fastapi")

_GOLDEN_ID = re.compile(r"^q(\d+)$")


@dataclass(frozen=True)
class ReviewPaths:
    """Where the review reads and writes its files.

    Attributes:
        candidates: Generated candidates to review.
        decisions: Append-only log of review decisions.
        golden: The golden set rebuilt from the accepted decisions.
        handwritten: Questions written by hand, added to the golden set if present.
        corpus: Corpus folder, used to show each gold span in its context.
    """

    candidates: Path
    decisions: Path
    golden: Path
    handwritten: Path
    corpus: Path

    @classmethod
    def in_dir(cls, data_dir: Path, corpus: Path = DEFAULT_CORPUS_DIR) -> ReviewPaths:
        """Use the standard file names inside ``data_dir``."""
        return cls(
            candidates=data_dir / "candidates.jsonl",
            decisions=data_dir / "review_decisions.jsonl",
            golden=data_dir / "golden_set.jsonl",
            handwritten=data_dir / "handwritten.jsonl",
            corpus=corpus,
        )

    @classmethod
    def from_env(cls) -> ReviewPaths:
        """Read ``RAGJURY_GOLDEN_DIR`` and ``RAGJURY_CORPUS_DIR``, else use the defaults."""
        data_dir = Path(os.environ.get("RAGJURY_GOLDEN_DIR") or DEFAULT_DATA_DIR)
        corpus = Path(os.environ.get("RAGJURY_CORPUS_DIR") or DEFAULT_CORPUS_DIR)
        return cls.in_dir(data_dir, corpus)


class Decision(BaseModel):
    """One review decision about one candidate.

    Edits are stored only when they differ from the candidate, so the log shows exactly
    what the reviewer changed.

    Attributes:
        candidate_id: The candidate's ``cand-…`` id.
        status: ``accepted`` or ``rejected``.
        reviewer: Who decided.
        decided_at: When, in UTC.
        golden_id: The ``qNNN`` id of an accepted question.
        question: Edited question text, if changed.
        expected_answer: Edited reference answer, if changed.
        difficulty: Edited difficulty, if changed.
        reject_reason: Why it was rejected.
        note: Optional free-text comment.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    candidate_id: str = Field(min_length=1)
    status: Literal["accepted", "rejected"]
    reviewer: str = Field(min_length=1)
    decided_at: datetime
    golden_id: str | None = None
    question: str | None = None
    expected_answer: str | None = None
    difficulty: Difficulty | None = None
    reject_reason: RejectReason | None = None
    note: str | None = None

    @model_validator(mode="after")
    def _check_status_fields(self) -> Decision:
        if self.status == "accepted":
            if self.golden_id is None or not _GOLDEN_ID.match(self.golden_id):
                msg = "an accepted decision needs a golden_id like q001"
                raise ValueError(msg)
            if self.reject_reason is not None:
                msg = "an accepted decision cannot have a reject_reason"
                raise ValueError(msg)
        else:
            if self.reject_reason is None:
                msg = "a rejected decision needs a reject_reason"
                raise ValueError(msg)
            if self.golden_id is not None:
                msg = "a rejected decision cannot have a golden_id"
                raise ValueError(msg)
        return self


class DecisionLog:
    """The full history of review decisions, oldest first.

    Args:
        decisions: Decisions in the order they were made.
    """

    def __init__(self, decisions: Iterable[Decision] = ()) -> None:
        self.history: list[Decision] = list(decisions)

    @classmethod
    def read(cls, path: Path) -> DecisionLog:
        """Read the log; a missing file is an empty log.

        Raises:
            DatasetError: If the file cannot be read or a line is not a valid decision.
        """
        if not path.exists():
            return cls()
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            msg = f"cannot read {path}: {exc}"
            raise DatasetError(msg) from exc
        decisions = []
        for number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                decisions.append(Decision.model_validate(json.loads(line)))
            except (json.JSONDecodeError, ValidationError) as exc:
                msg = f"{path}:{number}: invalid decision: {exc}"
                raise DatasetError(msg) from exc
        return cls(decisions)

    def current(self) -> dict[str, Decision]:
        """The latest decision for each candidate."""
        return {decision.candidate_id: decision for decision in self.history}

    def status(self, candidate_id: str) -> ReviewStatus:
        """``pending`` until a candidate has a decision, then that decision's status."""
        decision = self.current().get(candidate_id)
        return "pending" if decision is None else decision.status

    def golden_id_for(self, candidate_id: str) -> str:
        """The candidate's earlier golden id, or the next unused one."""
        for decision in self.history:
            if decision.candidate_id == candidate_id and decision.golden_id is not None:
                return decision.golden_id
        used = [
            int(match.group(1))
            for decision in self.history
            if decision.golden_id is not None
            and (match := _GOLDEN_ID.match(decision.golden_id)) is not None
        ]
        return f"q{max(used, default=0) + 1:03d}"

    def append(self, path: Path, decision: Decision) -> None:
        """Record a decision in memory and append it to the log file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(decision.model_dump_json(exclude_none=True) + "\n")
        self.history.append(decision)


def _edit(new: str | None, old: str) -> str | None:
    """Return the stripped new text if it changes ``old``; ``None`` if unchanged.

    Raises:
        DatasetError: If the new text is empty.
    """
    if new is None:
        return None
    cleaned = new.strip()
    if not cleaned:
        msg = "the edited text cannot be empty"
        raise DatasetError(msg)
    return None if cleaned == old else cleaned


def accept(
    candidate: GoldenQuestion,
    log: DecisionLog,
    reviewer: str,
    *,
    question: str | None = None,
    expected_answer: str | None = None,
    difficulty: Difficulty | None = None,
    now: datetime | None = None,
) -> Decision:
    """Build an accept decision, keeping only the edits that change the candidate.

    Raises:
        DatasetError: If the reviewer is blank or an edit is empty.
    """
    decision = Decision(
        candidate_id=candidate.id,
        status="accepted",
        reviewer=_reviewer(reviewer),
        decided_at=now or datetime.now(UTC),
        golden_id=log.golden_id_for(candidate.id),
        question=_edit(question, candidate.question),
        expected_answer=_edit(expected_answer, candidate.expected_answer),
        difficulty=None if difficulty == candidate.difficulty else difficulty,
    )
    apply_decision(candidate, decision)  # fail now, not when the golden set is rebuilt
    return decision


def reject(
    candidate: GoldenQuestion,
    reviewer: str,
    reason: RejectReason,
    *,
    note: str | None = None,
    now: datetime | None = None,
) -> Decision:
    """Build a reject decision.

    Raises:
        DatasetError: If the reviewer is blank.
    """
    return Decision(
        candidate_id=candidate.id,
        status="rejected",
        reviewer=_reviewer(reviewer),
        decided_at=now or datetime.now(UTC),
        reject_reason=reason,
        note=(note or "").strip() or None,
    )


def _reviewer(name: str) -> str:
    cleaned = name.strip()
    if not cleaned:
        msg = "enter a reviewer name before deciding"
        raise DatasetError(msg)
    return cleaned


def apply_decision(candidate: GoldenQuestion, decision: Decision) -> GoldenQuestion:
    """Turn an accepted candidate into a golden question with the reviewer's edits.

    Raises:
        DatasetError: If the decision is not an accept decision for this candidate, or
            the edited question is no longer valid.
    """
    if decision.candidate_id != candidate.id or decision.status != "accepted":
        msg = f"decision for {decision.candidate_id} cannot accept {candidate.id}"
        raise DatasetError(msg)
    data = candidate.model_dump()
    data.update(id=decision.golden_id, reviewed_by=decision.reviewer)
    if decision.question is not None:
        data["question"] = decision.question
    if decision.expected_answer is not None:
        data["expected_answer"] = decision.expected_answer
    if decision.difficulty is not None:
        data["difficulty"] = decision.difficulty
    try:
        return GoldenQuestion.model_validate(data)
    except ValidationError as exc:
        msg = f"{candidate.id}: the edited question is invalid: {exc}"
        raise DatasetError(msg) from exc


def build_golden_set(
    candidates: Sequence[GoldenQuestion],
    log: DecisionLog,
    handwritten: Sequence[GoldenQuestion] = (),
) -> list[GoldenQuestion]:
    """Accepted candidates in golden-id order, then the handwritten questions.

    Raises:
        DatasetError: If a decision names a candidate that no longer exists, or two
            questions share an id.
    """
    by_id = {candidate.id: candidate for candidate in candidates}
    accepted = []
    for candidate_id, decision in log.current().items():
        if candidate_id not in by_id:
            msg = f"a review decision names {candidate_id}, which is not in the candidates"
            raise DatasetError(msg)
        if decision.status == "accepted":
            accepted.append(apply_decision(by_id[candidate_id], decision))
    accepted.sort(key=lambda question: int(question.id[1:]))
    questions = [*accepted, *handwritten]
    duplicates = [qid for qid, n in Counter(q.id for q in questions).items() if n > 1]
    if duplicates:
        msg = f"duplicate golden-set ids: {', '.join(sorted(duplicates))}"
        raise DatasetError(msg)
    return questions


def rebuild_golden_set(paths: ReviewPaths, candidates: Sequence[GoldenQuestion]) -> int:
    """Rewrite ``golden_set.jsonl`` from the decision log; return how many it holds.

    The file is replaced atomically, so a crash never leaves it half written.
    """
    log = DecisionLog.read(paths.decisions)
    handwritten = read_questions(paths.handwritten) if paths.handwritten.exists() else []
    questions = build_golden_set(candidates, log, handwritten)
    paths.golden.parent.mkdir(parents=True, exist_ok=True)
    temporary = paths.golden.with_suffix(paths.golden.suffix + ".tmp")
    lines = [question.model_dump_json(exclude_none=True) + "\n" for question in questions]
    temporary.write_text("".join(lines), encoding="utf-8")
    temporary.replace(paths.golden)
    return len(questions)


@dataclass(frozen=True)
class ReviewSummary:
    """Review progress.

    Attributes:
        total: Number of candidates.
        by_status: Candidates per review status.
        accepted_by_type: Accepted candidates per question type.
        reject_reasons: Rejected candidates per reason.
    """

    total: int
    by_status: Mapping[ReviewStatus, int]
    accepted_by_type: Mapping[QuestionType, int]
    reject_reasons: Mapping[RejectReason, int]


def summarize(candidates: Sequence[GoldenQuestion], log: DecisionLog) -> ReviewSummary:
    """Count review progress over the current candidates."""
    current = log.current()
    by_status: Counter[ReviewStatus] = Counter()
    accepted: Counter[QuestionType] = Counter()
    reasons: Counter[RejectReason] = Counter()
    for candidate in candidates:
        decision = current.get(candidate.id)
        if decision is None:
            by_status["pending"] += 1
            continue
        by_status[decision.status] += 1
        if decision.status == "accepted":
            accepted[candidate.type] += 1
        elif decision.reject_reason is not None:
            reasons[decision.reject_reason] += 1
    return ReviewSummary(
        total=len(candidates),
        by_status={status: by_status[status] for status in ("pending", "accepted", "rejected")},
        accepted_by_type={kind: accepted[kind] for kind in QUESTION_TYPES},
        reject_reasons={reason: reasons[reason] for reason in REJECT_REASONS},
    )


def filter_candidates(
    candidates: Sequence[GoldenQuestion],
    log: DecisionLog,
    *,
    statuses: Iterable[ReviewStatus] = ("pending",),
    types: Iterable[QuestionType] = QUESTION_TYPES,
    flagged_only: bool = False,
) -> list[GoldenQuestion]:
    """Candidates matching every filter, in their original order."""
    wanted_status, wanted_types = set(statuses), set(types)
    return [
        candidate
        for candidate in candidates
        if log.status(candidate.id) in wanted_status
        and candidate.type in wanted_types
        and (not flagged_only or bool(candidate.generation and candidate.generation.flags))
    ]


@dataclass(frozen=True)
class SpanContext:
    """A gold span with the text around it, for display.

    Attributes:
        before: Text just before the span.
        span: The span itself.
        after: Text just after the span.
    """

    before: str
    span: str
    after: str


def span_context(document_text: str, span: GoldSpan, window: int = 300) -> SpanContext:
    """Cut the span and up to ``window`` characters on each side out of its document.

    Raises:
        DatasetError: If the document's text at the span's offsets is not the span, e.g.
            because the corpus changed since the candidate was generated.
    """
    if document_text[span.start : span.end] != span.text:
        msg = f"{span.doc_id}:{span.start}-{span.end} no longer matches the corpus"
        raise DatasetError(msg)
    return SpanContext(
        before=document_text[max(0, span.start - window) : span.start],
        span=span.text,
        after=document_text[span.end : span.end + window],
    )


def default_reviewer() -> str:
    """``RAGJURY_REVIEWER``, else git's ``user.name``, else an empty string."""
    name = os.environ.get("RAGJURY_REVIEWER", "").strip()
    if name:
        return name
    try:
        result = subprocess.run(
            ["git", "config", "user.name"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return result.stdout.strip()
