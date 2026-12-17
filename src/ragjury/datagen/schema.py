"""The golden-set record: one question, its reference answer and where the answer is.

Gold evidence is stored as exact text spans in the source documents (`GoldSpan`), not only
as chunk ids, so a retrieved chunk of any size counts as a hit when it overlaps a span. That
lets runs with different chunk sizes be compared fairly. ``gold_chunk_ids`` names the
chunks of the reference chunker (fixed, 512 tokens, 64 overlap) that overlap the spans.

Generated candidates and reviewed questions share this one schema: a candidate is a
`GoldenQuestion` whose ``reviewed_by`` is still ``None``.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from ragjury.exceptions import DatasetError

QuestionType = Literal[
    "factual",
    "multi_hop",
    "comparison",
    "procedural",
    "numeric",
    "unanswerable",
    "adversarial",
]
"""The seven question types of the golden set."""

QUESTION_TYPES: tuple[QuestionType, ...] = (
    "factual",
    "multi_hop",
    "comparison",
    "procedural",
    "numeric",
    "unanswerable",
    "adversarial",
)

GENERATED_TYPES: tuple[QuestionType, ...] = (
    "factual",
    "multi_hop",
    "comparison",
    "procedural",
    "numeric",
)
"""Types an LLM drafts from chunks; unanswerable and adversarial ones are written by hand."""

Difficulty = Literal["easy", "medium", "hard"]
Source = Literal["synthetic", "human"]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class GoldSpan(_Frozen):
    """An exact passage of a document that supports the answer.

    Attributes:
        doc_id: Document id, e.g. ``tutorial/cors.md``.
        start: Character offset where the passage starts in the document text.
        end: Character offset just past the passage.
        text: The passage itself, ``document.text[start:end]``.
    """

    doc_id: str = Field(min_length=1)
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    text: str = Field(min_length=1)

    @model_validator(mode="after")
    def _check_bounds(self) -> GoldSpan:
        if self.end - self.start != len(self.text):
            msg = f"span {self.start}:{self.end} does not match its text length {len(self.text)}"
            raise ValueError(msg)
        return self


class GenerationInfo(_Frozen):
    """How a synthetic question was drafted, so it can be traced and reproduced.

    Attributes:
        model: The LLM that drafted it, e.g. ``qwen2.5:7b-instruct``.
        prompt_id: The generation prompt, e.g. ``factual_v1``.
        prompt_sha256: Hash of that prompt's text.
        source_chunk_ids: Reference chunks shown to the model.
        flags: Warnings for the reviewer, e.g. ``copied_wording``.
    """

    model: str
    prompt_id: str
    prompt_sha256: str
    source_chunk_ids: tuple[str, ...]
    flags: tuple[str, ...] = ()


class GoldenQuestion(_Frozen):
    """One golden-set question, or a candidate awaiting review.

    Attributes:
        id: Stable id.
        question: The question text.
        expected_answer: Reference answer; for unanswerable questions, why it cannot be
            answered.
        type: One of `QUESTION_TYPES`.
        difficulty: ``easy``, ``medium`` or ``hard``.
        answerable: Whether the corpus answers it. Unanswerable and adversarial questions
            are not answerable: the right response is a refusal or a correction.
        gold_doc_ids: Documents holding the evidence.
        gold_chunk_ids: Reference chunks overlapping the evidence.
        gold_spans: Exact evidence passages.
        source: ``synthetic`` (LLM-drafted) or ``human`` (written by hand).
        reviewed_by: Who accepted it; ``None`` while it is a candidate.
        generation: Drafting details for synthetic questions.
    """

    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    expected_answer: str = Field(min_length=1)
    type: QuestionType
    difficulty: Difficulty
    answerable: bool
    gold_doc_ids: tuple[str, ...] = ()
    gold_chunk_ids: tuple[str, ...] = ()
    gold_spans: tuple[GoldSpan, ...] = ()
    source: Source
    reviewed_by: str | None = None
    generation: GenerationInfo | None = None

    @model_validator(mode="after")
    def _check_consistency(self) -> GoldenQuestion:
        if self.answerable != (self.type not in ("unanswerable", "adversarial")):
            msg = f"type {self.type} must have answerable={not self.answerable}"
            raise ValueError(msg)
        if self.answerable and not self.gold_spans:
            msg = "an answerable question needs at least one gold span"
            raise ValueError(msg)
        if {span.doc_id for span in self.gold_spans} != set(self.gold_doc_ids):
            msg = "gold_doc_ids must be exactly the documents of gold_spans"
            raise ValueError(msg)
        if self.source == "synthetic" and self.generation is None:
            msg = "a synthetic question needs its generation info"
            raise ValueError(msg)
        return self


def read_questions(path: Path) -> list[GoldenQuestion]:
    """Read a JSONL file of questions.

    Raises:
        DatasetError: If the file is missing or a line is not a valid question; the
            message names the line.
    """
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        msg = f"cannot read {path}: {exc}"
        raise DatasetError(msg) from exc
    questions = []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            questions.append(GoldenQuestion.model_validate(json.loads(line)))
        except (json.JSONDecodeError, ValidationError) as exc:
            msg = f"{path}:{number}: invalid question: {exc}"
            raise DatasetError(msg) from exc
    return questions


def write_questions(path: Path, questions: Iterable[GoldenQuestion]) -> None:
    """Write questions as JSONL, one compact object per line, creating parent folders."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [question.model_dump_json(exclude_none=True) for question in questions]
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
