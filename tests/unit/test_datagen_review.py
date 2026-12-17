"""Tests for the golden-set review logic."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from ragjury.datagen.review import (
    GOLDEN_TARGETS,
    Decision,
    DecisionLog,
    ReviewPaths,
    accept,
    apply_decision,
    build_golden_set,
    default_reviewer,
    filter_candidates,
    rebuild_golden_set,
    reject,
    span_context,
    summarize,
)
from ragjury.datagen.schema import (
    GenerationInfo,
    GoldenQuestion,
    GoldSpan,
    QuestionType,
    read_questions,
    write_questions,
)
from ragjury.exceptions import DatasetError

NOW = datetime(2026, 12, 17, 12, 0, tzinfo=UTC)
DOC = "# CORS\n\nUse CORSMiddleware to allow requests from other origins.\n"
SPAN_TEXT = "Use CORSMiddleware to allow requests from other origins."


def _span() -> GoldSpan:
    start = DOC.index(SPAN_TEXT)
    return GoldSpan(
        doc_id="tutorial/cors.md", start=start, end=start + len(SPAN_TEXT), text=SPAN_TEXT
    )


def make_candidate(
    cid: str = "cand-1", kind: QuestionType = "factual", flags: tuple[str, ...] = ()
) -> GoldenQuestion:
    return GoldenQuestion(
        id=cid,
        question="How do I allow other origins?",
        expected_answer="Add CORSMiddleware.",
        type=kind,
        difficulty="easy",
        answerable=True,
        gold_doc_ids=("tutorial/cors.md",),
        gold_chunk_ids=("tutorial/cors.md#chunk_0",),
        gold_spans=(_span(),),
        source="synthetic",
        generation=GenerationInfo(
            model="qwen2.5:7b-instruct",
            prompt_id=f"{kind}_v2",
            prompt_sha256="0" * 64,
            source_chunk_ids=("tutorial/cors.md#chunk_0",),
            flags=flags,
        ),
    )


def handwritten(qid: str = "h001") -> GoldenQuestion:
    return GoldenQuestion(
        id=qid,
        question="Why does FastAPI require Django ORM?",
        expected_answer="It does not: FastAPI works with any ORM or none.",
        type="adversarial",
        difficulty="medium",
        answerable=False,
        source="human",
        reviewed_by="Tester",
    )


# ----------------------------------------------------------------------- decisions


def test_accept_without_edits_stores_no_edits() -> None:
    decision = accept(
        make_candidate(),
        DecisionLog(),
        " Tester ",
        question="How do I allow other origins?",
        expected_answer="Add CORSMiddleware.",
        difficulty="easy",
        now=NOW,
    )
    assert decision.status == "accepted"
    assert decision.golden_id == "q001"
    assert decision.reviewer == "Tester"
    assert (decision.question, decision.expected_answer, decision.difficulty) == (None, None, None)
    assert decision.decided_at == NOW


def test_accept_keeps_only_changed_fields_and_strips_them() -> None:
    decision = accept(
        make_candidate(),
        DecisionLog(),
        "Tester",
        question="  How do I enable CORS?  ",
        expected_answer="Add CORSMiddleware.",
        difficulty="medium",
    )
    assert decision.question == "How do I enable CORS?"
    assert decision.expected_answer is None
    assert decision.difficulty == "medium"


@pytest.mark.parametrize("field", ["question", "expected_answer"])
def test_accept_rejects_an_empty_edit(field: str) -> None:
    with pytest.raises(DatasetError, match="cannot be empty"):
        accept(make_candidate(), DecisionLog(), "Tester", **{field: "   "})  # type: ignore[arg-type]


@pytest.mark.parametrize("reviewer", ["", "   "])
def test_a_reviewer_name_is_required(reviewer: str) -> None:
    with pytest.raises(DatasetError, match="reviewer name"):
        accept(make_candidate(), DecisionLog(), reviewer)
    with pytest.raises(DatasetError, match="reviewer name"):
        reject(make_candidate(), reviewer, "vague")


def test_reject_records_reason_and_trimmed_note() -> None:
    decision = reject(make_candidate(), "Tester", "wrong_answer", note="  answer is off  ")
    assert decision.status == "rejected"
    assert decision.reject_reason == "wrong_answer"
    assert decision.note == "answer is off"
    assert decision.golden_id is None
    assert reject(make_candidate(), "Tester", "vague", note="  ").note is None


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"status": "accepted"}, "needs a golden_id"),
        ({"status": "accepted", "golden_id": "x1"}, "needs a golden_id"),
        ({"status": "accepted", "golden_id": "q001", "reject_reason": "vague"}, "cannot have"),
        ({"status": "rejected"}, "needs a reject_reason"),
        ({"status": "rejected", "reject_reason": "vague", "golden_id": "q001"}, "cannot have"),
    ],
)
def test_decision_fields_must_match_status(fields: dict[str, str], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Decision(candidate_id="cand-1", reviewer="Tester", decided_at=NOW, **fields)  # type: ignore[arg-type]


# ----------------------------------------------------------------------- golden ids


def test_golden_ids_count_up_and_are_never_reused(tmp_path: Path) -> None:
    path = tmp_path / "decisions.jsonl"
    log = DecisionLog()
    first, second = make_candidate("cand-1"), make_candidate("cand-2")
    log.append(path, accept(first, log, "Tester"))
    log.append(path, accept(second, log, "Tester"))
    assert [d.golden_id for d in log.history] == ["q001", "q002"]

    log.append(path, reject(second, "Tester", "vague"))
    third = make_candidate("cand-3")
    assert log.golden_id_for(third.id) == "q003"  # q002 is not handed out again
    log.append(path, accept(second, log, "Tester"))
    assert log.current()["cand-2"].golden_id == "q002"  # re-accepted keeps its first id


def test_log_round_trips_through_the_file(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "decisions.jsonl"
    log = DecisionLog()
    log.append(path, accept(make_candidate(), log, "Tester", now=NOW))
    log.append(path, reject(make_candidate(), "Tester", "duplicate", now=NOW))
    again = DecisionLog.read(path)
    assert again.history == log.history
    assert again.status("cand-1") == "rejected"
    assert again.status("cand-9") == "pending"
    assert len(path.read_text().splitlines()) == 2


def test_missing_log_is_empty(tmp_path: Path) -> None:
    assert DecisionLog.read(tmp_path / "none.jsonl").history == []


def test_invalid_log_line_names_the_line(tmp_path: Path) -> None:
    path = tmp_path / "decisions.jsonl"
    path.write_text('\n{"candidate_id": "c"}\n')
    with pytest.raises(DatasetError, match=r"decisions.jsonl:2: invalid decision"):
        DecisionLog.read(path)


def test_unreadable_log_raises(tmp_path: Path) -> None:
    folder = tmp_path / "decisions.jsonl"
    folder.mkdir()
    with pytest.raises(DatasetError, match="cannot read"):
        DecisionLog.read(folder)


# ----------------------------------------------------------------------- golden set


def test_apply_decision_applies_edits_and_reviewer() -> None:
    candidate = make_candidate()
    decision = accept(
        candidate,
        DecisionLog(),
        "Tester",
        question="New?",
        expected_answer="New.",
        difficulty="hard",
    )
    question = apply_decision(candidate, decision)
    assert (question.id, question.question, question.expected_answer) == ("q001", "New?", "New.")
    assert question.difficulty == "hard"
    assert question.reviewed_by == "Tester"
    assert question.gold_spans == candidate.gold_spans
    assert question.generation == candidate.generation


def test_apply_decision_refuses_a_reject_or_another_candidate() -> None:
    candidate = make_candidate()
    with pytest.raises(DatasetError, match="cannot accept"):
        apply_decision(candidate, reject(candidate, "Tester", "vague"))
    other = accept(make_candidate("cand-2"), DecisionLog(), "Tester")
    with pytest.raises(DatasetError, match="cannot accept"):
        apply_decision(candidate, other)


def test_golden_set_holds_accepted_in_id_order_then_handwritten() -> None:
    candidates = [make_candidate(f"cand-{n}") for n in range(1, 5)]
    log = DecisionLog()
    log.history.append(accept(candidates[2], log, "Tester"))
    log.history.append(accept(candidates[0], log, "Tester"))
    log.history.append(reject(candidates[1], "Tester", "vague"))
    golden = build_golden_set(candidates, log, [handwritten()])
    assert [q.id for q in golden] == ["q001", "q002", "h001"]
    assert golden[0].question == candidates[2].question


def test_golden_set_uses_the_latest_decision() -> None:
    candidate = make_candidate()
    log = DecisionLog()
    log.history.append(accept(candidate, log, "Tester"))
    log.history.append(reject(candidate, "Tester", "wrong_answer"))
    assert build_golden_set([candidate], log) == []


def test_golden_set_refuses_unknown_candidates_and_duplicate_ids() -> None:
    candidate = make_candidate()
    log = DecisionLog()
    log.history.append(accept(candidate, log, "Tester"))
    with pytest.raises(DatasetError, match="not in the candidates"):
        build_golden_set([make_candidate("cand-2")], log)
    with pytest.raises(DatasetError, match="duplicate golden-set ids: q001"):
        build_golden_set([candidate], log, [handwritten("q001")])


def test_rebuild_writes_the_file_atomically(tmp_path: Path) -> None:
    paths = ReviewPaths.in_dir(tmp_path / "golden")
    candidate = make_candidate()
    log = DecisionLog()
    log.append(paths.decisions, accept(candidate, log, "Tester", question="Edited?"))
    write_questions(paths.handwritten, [handwritten()])
    assert rebuild_golden_set(paths, [candidate]) == 2
    golden = read_questions(paths.golden)
    assert [q.id for q in golden] == ["q001", "h001"]
    assert golden[0].question == "Edited?"
    assert not paths.golden.with_suffix(".jsonl.tmp").exists()
    for line in paths.golden.read_text().splitlines():
        assert "null" not in json.loads(line).values()


def test_rebuild_without_handwritten_file(tmp_path: Path) -> None:
    paths = ReviewPaths.in_dir(tmp_path)
    assert rebuild_golden_set(paths, [make_candidate()]) == 0
    assert paths.golden.read_text() == ""


# ----------------------------------------------------------------------- progress


def test_summarize_counts_status_types_and_reasons() -> None:
    candidates = [
        make_candidate("cand-1", "factual"),
        make_candidate("cand-2", "numeric"),
        make_candidate("cand-3", "factual"),
        make_candidate("cand-4", "comparison"),
    ]
    log = DecisionLog()
    log.history.append(accept(candidates[0], log, "Tester"))
    log.history.append(accept(candidates[1], log, "Tester"))
    log.history.append(reject(candidates[2], "Tester", "keyword_matched"))
    summary = summarize(candidates, log)
    assert summary.total == 4
    assert dict(summary.by_status) == {"pending": 1, "accepted": 2, "rejected": 1}
    assert summary.accepted_by_type["factual"] == 1
    assert summary.accepted_by_type["numeric"] == 1
    assert summary.accepted_by_type["adversarial"] == 0
    assert summary.reject_reasons["keyword_matched"] == 1
    assert summary.reject_reasons["vague"] == 0


def test_targets_add_up_to_one_hundred() -> None:
    assert sum(GOLDEN_TARGETS.values()) == 100


def test_filter_by_status_type_and_flags() -> None:
    candidates = [
        make_candidate("cand-1", "factual", flags=("copied_wording",)),
        make_candidate("cand-2", "numeric"),
        make_candidate("cand-3", "factual"),
    ]
    log = DecisionLog()
    log.history.append(reject(candidates[2], "Tester", "vague"))
    assert [c.id for c in filter_candidates(candidates, log)] == ["cand-1", "cand-2"]
    assert [c.id for c in filter_candidates(candidates, log, types=["numeric"])] == ["cand-2"]
    assert [c.id for c in filter_candidates(candidates, log, flagged_only=True)] == ["cand-1"]
    rejected = filter_candidates(candidates, log, statuses=["rejected"])
    assert [c.id for c in rejected] == ["cand-3"]
    assert filter_candidates(candidates, log, statuses=[]) == []


# ----------------------------------------------------------------------- context


def test_span_context_cuts_around_the_span() -> None:
    context = span_context(DOC, _span(), window=4)
    assert context.span == SPAN_TEXT
    assert context.before == DOC[_span().start - 4 : _span().start]
    assert context.after == DOC[_span().end : _span().end + 4]


def test_span_context_at_document_edges() -> None:
    span = GoldSpan(doc_id="d.md", start=0, end=6, text="# CORS")
    context = span_context(DOC, span, window=1000)
    assert context.before == ""
    assert context.after == DOC[6:]


def test_span_context_detects_a_changed_corpus() -> None:
    with pytest.raises(DatasetError, match="no longer matches the corpus"):
        span_context(DOC.replace("CORSMiddleware", "CorsMiddleware"), _span())


# ----------------------------------------------------------------------- settings


def test_paths_from_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("RAGJURY_GOLDEN_DIR", str(tmp_path / "g"))
    monkeypatch.setenv("RAGJURY_CORPUS_DIR", str(tmp_path / "c"))
    paths = ReviewPaths.from_env()
    assert paths.candidates == tmp_path / "g" / "candidates.jsonl"
    assert paths.decisions == tmp_path / "g" / "review_decisions.jsonl"
    assert paths.golden == tmp_path / "g" / "golden_set.jsonl"
    assert paths.handwritten == tmp_path / "g" / "handwritten.jsonl"
    assert paths.corpus == tmp_path / "c"


def test_paths_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RAGJURY_GOLDEN_DIR", raising=False)
    monkeypatch.delenv("RAGJURY_CORPUS_DIR", raising=False)
    paths = ReviewPaths.from_env()
    assert paths.candidates == Path("data/golden/candidates.jsonl")
    assert paths.corpus == Path("data/corpus/fastapi")


def test_default_reviewer_prefers_the_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAGJURY_REVIEWER", "  Env Name ")
    assert default_reviewer() == "Env Name"


def test_default_reviewer_falls_back_to_git(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RAGJURY_REVIEWER", raising=False)

    class Result:
        stdout = "Git Name\n"

    monkeypatch.setattr("subprocess.run", lambda *a, **k: Result())
    assert default_reviewer() == "Git Name"


def test_default_reviewer_without_git(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RAGJURY_REVIEWER", raising=False)

    def missing(*args: object, **kwargs: object) -> None:
        raise FileNotFoundError

    monkeypatch.setattr("subprocess.run", missing)
    assert default_reviewer() == ""
