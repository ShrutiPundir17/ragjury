"""Tests for the smoke subset: quotas, determinism, order and the CLI command."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st
from typer.testing import CliRunner

from ragjury.cli import app
from ragjury.datagen.review import GOLDEN_TARGETS
from ragjury.datagen.schema import (
    QUESTION_TYPES,
    GoldenQuestion,
    QuestionType,
    read_questions,
    write_questions,
)
from ragjury.datagen.smoke import smoke_quotas, smoke_subset
from ragjury.exceptions import DatasetError


def question(qid: str, kind: QuestionType) -> GoldenQuestion:
    answerable = kind not in ("unanswerable", "adversarial")
    spans = [{"doc_id": "doc.md", "start": 0, "end": 4, "text": "text"}] if answerable else []
    return GoldenQuestion.model_validate(
        {
            "id": qid,
            "question": f"Question {qid}?",
            "expected_answer": "An answer.",
            "type": kind,
            "difficulty": "easy",
            "answerable": answerable,
            "gold_doc_ids": ["doc.md"] if answerable else [],
            "gold_spans": spans,
            "source": "human",
            "reviewed_by": "Tester",
        }
    )


def planned_set() -> list[GoldenQuestion]:
    """A set with exactly the planned 100-question mix, ids in golden-set order."""
    questions = []
    for kind, count in GOLDEN_TARGETS.items():
        questions += [question(f"{kind}-{i:02d}", kind) for i in range(count)]
    return questions


def test_quotas_for_the_planned_mix() -> None:
    assert smoke_quotas(GOLDEN_TARGETS, 25) == {
        "factual": 8,
        "multi_hop": 5,
        "comparison": 3,
        "procedural": 4,
        "numeric": 2,
        "unanswerable": 2,
        "adversarial": 1,
    }


def test_every_present_type_gets_at_least_one() -> None:
    quotas = smoke_quotas({"factual": 96, "numeric": 2, "adversarial": 2}, 5)
    assert quotas["numeric"] >= 1
    assert quotas["adversarial"] >= 1
    assert sum(quotas.values()) == 5


@given(
    counts=st.dictionaries(st.sampled_from(QUESTION_TYPES), st.integers(1, 60), min_size=1),
    data=st.data(),
)
def test_quotas_sum_to_size_and_fit_each_type(
    counts: dict[QuestionType, int], data: st.DataObject
) -> None:
    size = data.draw(st.integers(len(counts), sum(counts.values())))
    quotas = smoke_quotas(counts, size)
    assert sum(quotas.values()) == size
    assert set(quotas) == set(counts)
    assert all(1 <= quotas[kind] <= counts[kind] for kind in counts)


@pytest.mark.parametrize("size", [0, 6, 101])
def test_rejects_sizes_that_cannot_be_met(size: int) -> None:
    with pytest.raises(DatasetError, match="smoke size must be between 7 and 100"):
        smoke_quotas(GOLDEN_TARGETS, size)


def test_rejects_an_empty_set() -> None:
    with pytest.raises(DatasetError, match="holds no questions"):
        smoke_subset([])


def test_subset_is_stratified_deterministic_and_in_order() -> None:
    questions = planned_set()
    subset = smoke_subset(questions, size=25, seed=7)
    assert Counter(q.type for q in subset) == Counter(smoke_quotas(GOLDEN_TARGETS, 25))
    assert subset == smoke_subset(questions, size=25, seed=7)
    order = [q.id for q in questions]
    assert [q.id for q in subset] == sorted((q.id for q in subset), key=order.index)


def test_a_different_seed_draws_different_questions() -> None:
    questions = planned_set()
    first = {q.id for q in smoke_subset(questions, seed=1)}
    assert first != {q.id for q in smoke_subset(questions, seed=2)}


def test_cli_writes_the_subset(tmp_path: Path) -> None:
    golden = tmp_path / "golden_set.jsonl"
    out = tmp_path / "golden_smoke.jsonl"
    write_questions(golden, planned_set())
    result = CliRunner().invoke(
        app, ["golden", "smoke", "--path", str(golden), "--out", str(out), "--seed", "3"]
    )
    assert result.exit_code == 0, result.output
    assert "25 of 100 questions (seed 3)" in result.output
    assert "factual" in result.output
    assert read_questions(out) == smoke_subset(planned_set(), seed=3)


def test_cli_reports_a_bad_size(tmp_path: Path) -> None:
    golden = tmp_path / "golden_set.jsonl"
    write_questions(golden, planned_set())
    result = CliRunner().invoke(
        app,
        [
            "golden",
            "smoke",
            "--path",
            str(golden),
            "--out",
            str(tmp_path / "s.jsonl"),
            "--size",
            "3",
        ],
    )
    assert result.exit_code == 1
    assert "smoke size must be between 7 and 100" in result.output
