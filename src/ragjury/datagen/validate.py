"""Validate the golden set before it is frozen or used for a run.

Checks, each reported per question so problems can be fixed one by one:

- **Schema**: every line is a valid `GoldenQuestion`; ids are unique; every question has
  been reviewed; questions that cannot be answered carry no gold evidence.
- **Evidence**: each gold span's document exists in the corpus and its text sits at the
  stored offsets; each gold chunk id belongs to one of the question's gold documents.
- **Duplicates**: no two questions are the same after normalising case and spacing, or
  closer than `DUPLICATE_SIMILARITY` in embedding space.
- **Counts**: the number of questions of each type matches `GOLDEN_TARGETS` (100 in all).

Errors make the set unusable; warnings are worth a look but do not fail validation.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

from ragjury.datagen.review import GOLDEN_TARGETS
from ragjury.datagen.schema import QUESTION_TYPES, GoldenQuestion, QuestionType, read_questions
from ragjury.exceptions import DatasetError
from ragjury.pipeline.embedders import Embedder

DUPLICATE_SIMILARITY = 0.92
"""Cosine similarity above which two questions count as duplicates (the plan's 0.92)."""

Severity = Literal["error", "warning"]


@dataclass(frozen=True)
class Issue:
    """One problem found in the golden set.

    Attributes:
        severity: ``error`` fails validation; ``warning`` does not.
        check: Which check found it: ``schema``, ``evidence``, ``duplicate`` or ``counts``.
        question_id: The question it is about, or ``None`` for the whole set.
        message: What is wrong, in plain words.
    """

    severity: Severity
    check: str
    question_id: str | None
    message: str


@dataclass
class ValidationReport:
    """The outcome of validating a golden set.

    Attributes:
        questions: Number of questions read.
        type_counts: Questions per type.
        dataset_sha256: SHA-256 of the file's bytes, for recording with runs.
        issues: Every problem found, errors first.
    """

    questions: int
    type_counts: Mapping[QuestionType, int]
    dataset_sha256: str
    issues: list[Issue] = field(default_factory=list)

    @property
    def errors(self) -> list[Issue]:
        """Issues that make the set invalid."""
        return [issue for issue in self.issues if issue.severity == "error"]

    @property
    def warnings(self) -> list[Issue]:
        """Issues worth a look that do not fail validation."""
        return [issue for issue in self.issues if issue.severity == "warning"]

    @property
    def ok(self) -> bool:
        """Whether the set passed: no errors."""
        return not self.errors


def file_sha256(path: Path) -> str:
    """SHA-256 of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_schema(questions: Sequence[GoldenQuestion]) -> list[Issue]:
    """Unique ids, reviewed questions, and no evidence on unanswerable questions.

    Line-level schema errors are raised earlier, by `read_questions`.
    """
    issues = []
    for qid, count in Counter(question.id for question in questions).items():
        if count > 1:
            issues.append(Issue("error", "schema", qid, f"id used by {count} questions"))
    for question in questions:
        if not question.reviewed_by:
            issues.append(Issue("error", "schema", question.id, "not reviewed (no reviewed_by)"))
        if not question.answerable and (question.gold_spans or question.gold_chunk_ids):
            issues.append(
                Issue("error", "schema", question.id, f"{question.type} question has gold evidence")
            )
    return issues


def check_evidence(
    questions: Sequence[GoldenQuestion], documents: Mapping[str, str]
) -> list[Issue]:
    """Each gold span is found at its offsets; each gold chunk id names a gold document."""
    issues = []
    for question in questions:
        for span in question.gold_spans:
            text = documents.get(span.doc_id)
            if text is None:
                message = f"gold document {span.doc_id} is not in the corpus"
                issues.append(Issue("error", "evidence", question.id, message))
            elif text[span.start : span.end] != span.text:
                message = (
                    f"gold span {span.doc_id}:{span.start}-{span.end} does not match the corpus"
                )
                issues.append(Issue("error", "evidence", question.id, message))
        for chunk_id in question.gold_chunk_ids:
            doc_id, _, number = chunk_id.partition("#chunk_")
            if not number.isdigit() or doc_id not in question.gold_doc_ids:
                message = f"gold chunk id {chunk_id} does not name one of its gold documents"
                issues.append(Issue("error", "evidence", question.id, message))
        if question.answerable and not question.gold_chunk_ids:
            issues.append(Issue("warning", "evidence", question.id, "no gold chunk ids"))
    return issues


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def check_duplicates(
    questions: Sequence[GoldenQuestion],
    embedder: Embedder | None,
    threshold: float = DUPLICATE_SIMILARITY,
) -> list[Issue]:
    """Exact duplicates after normalising, and near duplicates by embedding similarity.

    Each pair is reported once, on the later question. Without an embedder, only exact
    duplicates are checked.
    """
    issues = []
    first_seen: dict[str, str] = {}
    exact: set[tuple[str, str]] = set()
    for question in questions:
        key = _normalise(question.question)
        if key in first_seen:
            exact.add((first_seen[key], question.id))
            message = f"same question as {first_seen[key]}"
            issues.append(Issue("error", "duplicate", question.id, message))
        else:
            first_seen[key] = question.id
    if embedder is None or len(questions) < 2:
        return issues
    vectors = np.asarray(embedder.embed_documents([q.question for q in questions]), dtype=float)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = vectors / np.where(norms == 0, 1.0, norms)
    similarity = vectors @ vectors.T
    for later in range(len(questions)):
        for earlier in range(later):
            pair = (questions[earlier].id, questions[later].id)
            if similarity[earlier, later] > threshold and pair not in exact:
                message = (
                    f"near duplicate of {pair[0]} "
                    f"(similarity {similarity[earlier, later]:.3f} > {threshold})"
                )
                issues.append(Issue("error", "duplicate", pair[1], message))
    return issues


def check_counts(
    questions: Sequence[GoldenQuestion], targets: Mapping[QuestionType, int] = GOLDEN_TARGETS
) -> list[Issue]:
    """The number of questions of each type matches the targets."""
    counts = Counter(question.type for question in questions)
    issues = []
    for kind in QUESTION_TYPES:
        have, want = counts[kind], targets.get(kind, 0)
        if have != want:
            message = f"{kind}: {have} questions, the plan asks for {want}"
            issues.append(Issue("error", "counts", None, message))
    return issues


def validate_golden_set(
    path: Path,
    documents: Mapping[str, str],
    embedder: Embedder | None,
    *,
    check_targets: bool = True,
) -> ValidationReport:
    """Run every check on a golden-set file.

    Args:
        path: The JSONL file to validate.
        documents: Corpus text by document id.
        embedder: Embedder for the near-duplicate check; ``None`` skips it.
        check_targets: Whether wrong type counts are errors; turn off while the set is
            still being reviewed.

    Raises:
        DatasetError: If the file is missing or a line is not a valid question.
    """
    questions = read_questions(path)
    if not questions:
        msg = f"{path} holds no questions"
        raise DatasetError(msg)
    issues = [
        *check_schema(questions),
        *check_evidence(questions, documents),
        *check_duplicates(questions, embedder),
    ]
    if check_targets:
        issues.extend(check_counts(questions))
    issues.sort(key=lambda issue: issue.severity != "error")
    counts = Counter(question.type for question in questions)
    return ValidationReport(
        questions=len(questions),
        type_counts={kind: counts[kind] for kind in QUESTION_TYPES},
        dataset_sha256=file_sha256(path),
        issues=issues,
    )
