"""Tests for golden-set validation."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from ragjury.cli import app
from ragjury.datagen.review import GOLDEN_TARGETS
from ragjury.datagen.schema import (
    GenerationInfo,
    GoldenQuestion,
    GoldSpan,
    QuestionType,
    write_questions,
)
from ragjury.datagen.validate import (
    DUPLICATE_SIMILARITY,
    check_counts,
    check_duplicates,
    check_evidence,
    check_schema,
    validate_golden_set,
)
from ragjury.exceptions import DatasetError

DOC_ID = "tutorial/cors.md"
DOC = "# CORS\n\nUse CORSMiddleware to allow requests from other origins.\n"
SPAN = "Use CORSMiddleware to allow requests from other origins."
DOCUMENTS = {DOC_ID: DOC}


def _span(doc: str = DOC, doc_id: str = DOC_ID, text: str = SPAN) -> GoldSpan:
    start = doc.index(text)
    return GoldSpan(doc_id=doc_id, start=start, end=start + len(text), text=text)


def make_question(
    qid: str,
    kind: QuestionType = "factual",
    question: str | None = None,
    *,
    reviewed: bool = True,
    spans: Sequence[GoldSpan] | None = None,
    chunk_ids: Sequence[str] = (f"{DOC_ID}#chunk_0",),
) -> GoldenQuestion:
    answerable = kind not in ("unanswerable", "adversarial")
    spans = (_span(),) if spans is None and answerable else tuple(spans or ())
    return GoldenQuestion(
        id=qid,
        question=question or f"Distinct question number {qid}?",
        expected_answer="An answer.",
        type=kind,
        difficulty="easy",
        answerable=answerable,
        gold_doc_ids=tuple(sorted({s.doc_id for s in spans})),
        gold_chunk_ids=tuple(chunk_ids) if answerable else (),
        gold_spans=spans,
        source="synthetic" if answerable else "human",
        reviewed_by="Tester" if reviewed else None,
        generation=GenerationInfo(
            model="m", prompt_id="p", prompt_sha256="0" * 64, source_chunk_ids=()
        )
        if answerable
        else None,
    )


def full_set() -> list[GoldenQuestion]:
    """A set with exactly the planned type counts."""
    questions = []
    for kind, count in GOLDEN_TARGETS.items():
        questions += [make_question(f"{kind}-{n}", kind) for n in range(count)]
    return questions


class VectorEmbedder:
    """Embeds each question as a given vector, or a unique axis by default."""

    def __init__(self, vectors: dict[str, list[float]] | None = None) -> None:
        self.vectors = vectors or {}
        self.calls = 0

    @property
    def model_name(self) -> str:
        return "vector-fake"

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        self.calls += 1
        size = (
            max(len(texts), *(len(v) for v in self.vectors.values()))
            if self.vectors
            else len(texts)
        )
        rows = []
        for index, text in enumerate(texts):
            row = np.zeros(size)
            if text in self.vectors:
                row[: len(self.vectors[text])] = self.vectors[text]
            else:
                row[index] = 1.0
            rows.append(row)
        return np.array(rows)

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self.embed_documents(texts)


# ----------------------------------------------------------------------- schema


def test_schema_accepts_a_clean_set() -> None:
    assert check_schema(full_set()) == []


def test_duplicate_ids_are_errors() -> None:
    issues = check_schema([make_question("q1"), make_question("q1", question="Other?")])
    assert [(i.severity, i.question_id, i.message) for i in issues] == [
        ("error", "q1", "id used by 2 questions")
    ]


def test_unreviewed_questions_are_errors() -> None:
    issues = check_schema([make_question("q1", reviewed=False)])
    assert issues[0].message == "not reviewed (no reviewed_by)"


def test_unanswerable_question_with_evidence_is_an_error() -> None:
    question = make_question("u1", "unanswerable").model_copy(
        update={"gold_chunk_ids": (f"{DOC_ID}#chunk_0",)}
    )
    issues = check_schema([question])
    assert issues[0].message == "unanswerable question has gold evidence"


# ----------------------------------------------------------------------- evidence


def test_evidence_found_at_its_offsets() -> None:
    assert check_evidence([make_question("q1")], DOCUMENTS) == []


def test_missing_document_is_an_error() -> None:
    issues = check_evidence([make_question("q1")], {})
    assert issues[0].message == f"gold document {DOC_ID} is not in the corpus"


def test_changed_document_is_an_error() -> None:
    issues = check_evidence([make_question("q1")], {DOC_ID: DOC.replace("CORS", "Cors")})
    assert "does not match the corpus" in issues[0].message


@pytest.mark.parametrize("chunk_id", ["other/doc.md#chunk_0", f"{DOC_ID}#chunk_x", DOC_ID])
def test_chunk_id_must_name_a_gold_document(chunk_id: str) -> None:
    issues = check_evidence([make_question("q1", chunk_ids=(chunk_id,))], DOCUMENTS)
    assert issues[0].message == f"gold chunk id {chunk_id} does not name one of its gold documents"


def test_missing_chunk_ids_are_a_warning() -> None:
    issues = check_evidence([make_question("q1", chunk_ids=())], DOCUMENTS)
    assert [(i.severity, i.message) for i in issues] == [("warning", "no gold chunk ids")]


def test_unanswerable_questions_need_no_evidence() -> None:
    assert check_evidence([make_question("u1", "unanswerable")], DOCUMENTS) == []


# ----------------------------------------------------------------------- duplicates


def test_exact_duplicates_ignore_case_and_spacing() -> None:
    questions = [
        make_question("q1", question="How do I add CORS?"),
        make_question("q2", question="  how do I   add cors? "),
    ]
    issues = check_duplicates(questions, None)
    assert [(i.question_id, i.message) for i in issues] == [("q2", "same question as q1")]


def test_near_duplicates_above_the_threshold() -> None:
    a, b, c = "How do I add CORS?", "How can I enable CORS?", "What is a path parameter?"
    # cos(a, b) = 0.95 > 0.92; c is orthogonal to both
    embedder = VectorEmbedder(
        {a: [1.0, 0.0, 0.0], b: [0.95, np.sqrt(1 - 0.95**2), 0.0], c: [0, 0, 1.0]}
    )
    questions = [
        make_question("q1", question=a),
        make_question("q2", question=b),
        make_question("q3", question=c),
    ]
    issues = check_duplicates(questions, embedder)
    assert [(i.question_id, i.message) for i in issues] == [
        ("q2", f"near duplicate of q1 (similarity 0.950 > {DUPLICATE_SIMILARITY})")
    ]


def test_similarity_at_the_threshold_is_not_a_duplicate() -> None:
    a, b = "A?", "B?"
    embedder = VectorEmbedder({a: [1.0, 0.0], b: [0.92, np.sqrt(1 - 0.92**2)]})
    assert (
        check_duplicates(
            [make_question("q1", question=a), make_question("q2", question=b)], embedder
        )
        == []
    )


def test_exact_duplicate_is_reported_once() -> None:
    questions = [make_question("q1", question="Same?"), make_question("q2", question="Same?")]
    issues = check_duplicates(questions, VectorEmbedder({"Same?": [1.0]}))
    assert len(issues) == 1


def test_unnormalised_vectors_are_normalised() -> None:
    a, b = "A?", "B?"
    embedder = VectorEmbedder({a: [10.0, 0.0], b: [0.0, 3.0]})
    assert (
        check_duplicates(
            [make_question("q1", question=a), make_question("q2", question=b)], embedder
        )
        == []
    )


def test_single_question_needs_no_embedding() -> None:
    embedder = VectorEmbedder()
    assert check_duplicates([make_question("q1")], embedder) == []
    assert embedder.calls == 0


# ----------------------------------------------------------------------- counts


def test_planned_counts_pass() -> None:
    assert check_counts(full_set()) == []


def test_wrong_counts_name_each_type() -> None:
    issues = check_counts([*full_set()[1:], make_question("extra", "numeric")])
    assert sorted(i.message for i in issues) == [
        "factual: 29 questions, the plan asks for 30",
        "numeric: 9 questions, the plan asks for 8",
    ]
    assert all(i.question_id is None and i.severity == "error" for i in issues)


# ----------------------------------------------------------------------- whole file


def test_valid_full_set(tmp_path: Path) -> None:
    path = tmp_path / "golden_set.jsonl"
    write_questions(path, full_set())
    report = validate_golden_set(path, DOCUMENTS, VectorEmbedder())
    assert report.ok
    assert report.questions == 100
    assert report.type_counts["factual"] == 30
    assert len(report.dataset_sha256) == 64


def test_partial_set_skips_the_counts(tmp_path: Path) -> None:
    path = tmp_path / "golden_set.jsonl"
    write_questions(path, [make_question("q1")])
    assert not validate_golden_set(path, DOCUMENTS, None).ok
    assert validate_golden_set(path, DOCUMENTS, None, check_targets=False).ok


def test_errors_come_before_warnings(tmp_path: Path) -> None:
    path = tmp_path / "golden_set.jsonl"
    write_questions(path, [make_question("q1", chunk_ids=()), make_question("q1", question="X?")])
    report = validate_golden_set(path, DOCUMENTS, None, check_targets=False)
    assert [i.severity for i in report.issues] == ["error", "warning"]
    assert (len(report.errors), len(report.warnings)) == (1, 1)


def test_empty_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "golden_set.jsonl"
    path.write_text("")
    with pytest.raises(DatasetError, match="holds no questions"):
        validate_golden_set(path, DOCUMENTS, None)


def test_invalid_line_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "golden_set.jsonl"
    path.write_text(json.dumps({"id": "q1"}) + "\n")
    with pytest.raises(DatasetError, match=r"golden_set\.jsonl:1: invalid question"):
        validate_golden_set(path, DOCUMENTS, None)


# ----------------------------------------------------------------------- command


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    folder = tmp_path / "corpus"
    (folder / "tutorial").mkdir(parents=True)
    (folder / "tutorial" / "cors.md").write_text(DOC)
    return folder


def _invoke(*args: str) -> tuple[int, str]:
    result = CliRunner().invoke(app, ["golden", "validate", "--no-embeddings", *args])
    return result.exit_code, result.output


def test_cli_valid_set(tmp_path: Path, corpus: Path) -> None:
    path = tmp_path / "golden_set.jsonl"
    write_questions(path, full_set())
    code, output = _invoke("--path", str(path), "--corpus", str(corpus))
    assert code == 0, output
    assert "100 questions" in output
    assert "factual        30 / 30" in output
    assert "Valid, with 0 warning(s)." in output


def test_cli_reports_errors_and_fails(tmp_path: Path, corpus: Path) -> None:
    path = tmp_path / "golden_set.jsonl"
    write_questions(path, [make_question("q1"), make_question("q2", reviewed=False)])
    code, output = _invoke("--path", str(path), "--corpus", str(corpus), "--partial")
    assert code == 1
    assert "error [schema] q2: not reviewed (no reviewed_by)" in output
    assert "Invalid: 1 error(s), 0 warning(s)." in output


def test_cli_partial_mid_review(tmp_path: Path, corpus: Path) -> None:
    path = tmp_path / "golden_set.jsonl"
    write_questions(path, [make_question("q1")])
    assert _invoke("--path", str(path), "--corpus", str(corpus))[0] == 1
    assert _invoke("--path", str(path), "--corpus", str(corpus), "--partial")[0] == 0


def test_cli_missing_corpus_and_file(tmp_path: Path, corpus: Path) -> None:
    code, output = _invoke("--path", str(tmp_path / "x.jsonl"), "--corpus", str(tmp_path / "none"))
    assert code == 1 and "run `make corpus` first" in output
    code, output = _invoke("--path", str(tmp_path / "x.jsonl"), "--corpus", str(corpus))
    assert code == 1 and "cannot read" in output
