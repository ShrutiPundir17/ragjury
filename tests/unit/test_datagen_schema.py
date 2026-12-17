"""Tests for ragjury.datagen.schema: the golden-set record and its JSONL files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from ragjury.datagen.schema import (
    GENERATED_TYPES,
    QUESTION_TYPES,
    GenerationInfo,
    GoldenQuestion,
    GoldSpan,
    read_questions,
    write_questions,
)
from ragjury.exceptions import DatasetError

SPAN = GoldSpan(doc_id="tutorial/cors.md", start=10, end=24, text="CORSMiddleware")
INFO = GenerationInfo(
    model="qwen2.5:7b-instruct",
    prompt_id="factual_v1",
    prompt_sha256="0" * 64,
    source_chunk_ids=("tutorial/cors.md#chunk_0",),
)


def question(**changes: Any) -> GoldenQuestion:
    fields: dict[str, Any] = {
        "id": "cand-1",
        "question": "Which middleware enables CORS?",
        "expected_answer": "CORSMiddleware.",
        "type": "factual",
        "difficulty": "easy",
        "answerable": True,
        "gold_doc_ids": ("tutorial/cors.md",),
        "gold_chunk_ids": ("tutorial/cors.md#chunk_0",),
        "gold_spans": (SPAN,),
        "source": "synthetic",
        "generation": INFO,
    }
    fields.update(changes)
    return GoldenQuestion(**fields)


def test_types() -> None:
    assert len(QUESTION_TYPES) == 7
    assert set(GENERATED_TYPES) == set(QUESTION_TYPES) - {"unanswerable", "adversarial"}


class TestGoldSpan:
    def test_span_must_match_text_length(self) -> None:
        with pytest.raises(ValidationError, match="does not match its text length"):
            GoldSpan(doc_id="d.md", start=0, end=5, text="abc")

    @pytest.mark.parametrize("change", [{"start": -1, "end": 2}, {"doc_id": ""}, {"text": ""}])
    def test_rejects_bad_fields(self, change: dict[str, Any]) -> None:
        fields: dict[str, Any] = {"doc_id": "d.md", "start": 0, "end": 3, "text": "abc"}
        with pytest.raises(ValidationError):
            GoldSpan(**{**fields, **change})


class TestGoldenQuestion:
    def test_valid_candidate(self) -> None:
        candidate = question()
        assert candidate.reviewed_by is None
        assert candidate.gold_spans[0].text == "CORSMiddleware"

    @pytest.mark.parametrize("question_type", ["unanswerable", "adversarial"])
    def test_unanswerable_types_have_no_answer_in_the_corpus(self, question_type: str) -> None:
        with pytest.raises(ValidationError, match="answerable=False"):
            question(type=question_type)
        human = question(
            type=question_type,
            answerable=False,
            gold_spans=(),
            gold_doc_ids=(),
            gold_chunk_ids=(),
            source="human",
            generation=None,
        )
        assert not human.answerable

    def test_answerable_needs_a_span(self) -> None:
        with pytest.raises(ValidationError, match="at least one gold span"):
            question(gold_spans=(), gold_doc_ids=())

    def test_doc_ids_must_match_the_spans(self) -> None:
        with pytest.raises(ValidationError, match="gold_doc_ids"):
            question(gold_doc_ids=("other.md",))

    def test_synthetic_needs_generation_info(self) -> None:
        with pytest.raises(ValidationError, match="generation info"):
            question(generation=None)

    def test_unknown_fields_and_values_are_rejected(self) -> None:
        with pytest.raises(ValidationError):
            question(type="opinion")
        with pytest.raises(ValidationError):
            question(difficulty="trivial")
        with pytest.raises(ValidationError):
            GoldenQuestion.model_validate({**question().model_dump(), "extra": 1})

    def test_frozen(self) -> None:
        with pytest.raises(ValidationError):
            question().question = "changed?"


class TestJsonl:
    def test_round_trip(self, tmp_path: Path) -> None:
        path = tmp_path / "nested" / "golden.jsonl"
        items = [question(), question(id="cand-2", question="Another question?")]
        write_questions(path, items)
        assert read_questions(path) == items
        lines = path.read_text().splitlines()
        assert len(lines) == 2
        assert "reviewed_by" not in json.loads(lines[0])

    def test_blank_lines_are_skipped(self, tmp_path: Path) -> None:
        path = tmp_path / "g.jsonl"
        path.write_text("\n" + question().model_dump_json() + "\n\n")
        assert len(read_questions(path)) == 1

    def test_bad_line_names_its_number(self, tmp_path: Path) -> None:
        path = tmp_path / "g.jsonl"
        path.write_text(question().model_dump_json() + "\n{not json\n")
        with pytest.raises(DatasetError, match=r"g\.jsonl:2: invalid question"):
            read_questions(path)

    def test_invalid_record(self, tmp_path: Path) -> None:
        path = tmp_path / "g.jsonl"
        path.write_text(json.dumps({"id": "x"}) + "\n")
        with pytest.raises(DatasetError, match=":1: invalid question"):
            read_questions(path)

    def test_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(DatasetError, match="cannot read"):
            read_questions(tmp_path / "nope.jsonl")
