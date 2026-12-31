"""Tests for judging stored runs: the store schema, `judge_run` and `ragjury judge`."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ragjury import cli
from ragjury.datagen.schema import write_questions
from ragjury.judge.judge import DEFAULT_JUDGE_MODEL, LLMJudge
from ragjury.providers.client import LLMClient
from ragjury.runner import judge_run
from ragjury.store.db import JudgedRow, RunStore
from tests.unit.test_judge import JudgeProvider
from tests.unit.test_runner import DOC, QUESTIONS, FakePipeline, question, run, span

TEXTS = {"a.md#chunk_0": "miss text", "a.md#chunk_2": "hit text"}


def make_judge(script: dict[str, list[str | BaseException]] | None = None) -> LLMJudge:
    return LLMJudge(LLMClient({"ollama": JudgeProvider(script)}), "judge-model")


@pytest.fixture
def store(tmp_path: Path) -> RunStore:
    return RunStore(tmp_path / "runs.db")


def run_id(store: RunStore, pipeline: FakePipeline | None = None) -> str:
    run(store, pipeline or FakePipeline(), workers=1)
    return store.list_runs()[0].id


def by_question(store: RunStore, rid: str) -> dict[str, object]:
    return {r.question_id: r for r in store.results(rid)}


# --- store ------------------------------------------------------------------------------


def test_older_database_gains_the_new_columns(tmp_path: Path) -> None:
    path = tmp_path / "runs.db"
    old = RunStore(path)
    rid = run_id(old)
    old.close()
    with sqlite3.connect(path) as connection:
        connection.execute("DROP TABLE judgments")
        connection.execute("ALTER TABLE results DROP COLUMN refusal_correct")
    reopened = RunStore(path)
    columns = {row[1] for row in sqlite3.connect(path).execute("PRAGMA table_info(results)")}
    assert "refusal_correct" in columns
    assert len(reopened.results(rid)) == 4
    assert all(r.refusal_correct is None for r in reopened.results(rid))


def test_store_judge_methods_reject_unknown_ids(store: RunStore) -> None:
    with pytest.raises(KeyError):
        store.start_judging("run-nope", "judge-model")
    with pytest.raises(KeyError):
        store.save_judged([JudgedRow(999, None, None, None, None, [])])
    assert store.judgments(999) == []


# --- judge_run ------------------------------------------------------------------------------


def test_judge_run_scores_and_stores_every_answer(store: RunStore) -> None:
    rid = run_id(store)
    seen: list[tuple[int, int]] = []
    summary = judge_run(
        store, rid, make_judge(), QUESTIONS, TEXTS, workers=2, progress=lambda *a: seen.append(a)
    )
    results = by_question(store, rid)
    for qid in ("q001", "q002", "q003"):
        result = results[qid]
        assert result.faithfulness == pytest.approx(2 / 3)  # type: ignore[attr-defined]
        assert result.relevance == 3  # type: ignore[attr-defined]
        assert result.correctness == "pass"  # type: ignore[attr-defined]
        assert result.refusal_correct is None  # type: ignore[attr-defined]
    assert results["q004"].refusal_correct is True  # type: ignore[attr-defined]
    assert store.get_run(rid).judge_model == "judge-model"  # type: ignore[union-attr]
    verdicts = [j for r in store.results(rid) for j in store.judgments(r.id or 0)]
    assert len(verdicts) == 10
    assert {j.prompt_version for j in verdicts} == {
        "faithfulness_v1",
        "relevance_v1",
        "correctness_v1",
        "rule",
    }
    assert summary.judged == 4 and seen[-1] == (4, 4)
    assert summary.faithfulness == pytest.approx(2 / 3)
    assert summary.relevance == 3 and summary.correctness == 1.0
    assert summary.refusal_accuracy == 1.0 and summary.false_refusals == 0
    assert summary.judge_errors == 0 and summary.retried == 0


def test_passages_given_to_the_judge_are_the_retrieved_chunks(store: RunStore) -> None:
    rid = run_id(store)
    provider = JudgeProvider()
    judge = LLMJudge(LLMClient({"ollama": provider}), "judge-model")
    judge_run(store, rid, judge, QUESTIONS, TEXTS, workers=1)
    prompts = [r.prompt for r in provider.calls("faithfulness")]
    assert any(
        "[a.md#chunk_2]\nhit text" in p and "[a.md#chunk_0]\nmiss text" in p for p in prompts
    )


def test_judging_again_replaces_the_earlier_verdicts(store: RunStore) -> None:
    rid = run_id(store)
    judge_run(store, rid, make_judge(), QUESTIONS, TEXTS, workers=1)
    summary = judge_run(
        store, rid, make_judge({"correctness": ["bad"] * 9}), QUESTIONS, TEXTS, workers=1
    )
    results = by_question(store, rid)
    assert [results[q].correctness for q in ("q001", "q002", "q003")] == [None] * 3  # type: ignore[attr-defined]
    assert summary.judge_errors == 3 and summary.correctness is None
    verdicts = [j for r in store.results(rid) for j in store.judgments(r.id or 0)]
    assert len(verdicts) == 10


def test_retries_are_counted(store: RunStore) -> None:
    rid = run_id(store)
    summary = judge_run(store, rid, make_judge({"relevance": ["bad"]}), QUESTIONS, TEXTS, workers=1)
    assert summary.retried == 1 and summary.judge_errors == 0


def test_failed_pipeline_answers_are_skipped(store: RunStore) -> None:
    rid = run_id(store, FakePipeline(fail={"q002"}))
    summary = judge_run(store, rid, make_judge(), QUESTIONS, TEXTS, workers=1)
    assert summary.judged == 3
    assert by_question(store, rid)["q002"].faithfulness is None  # type: ignore[attr-defined]


def test_missing_chunk_text_is_a_judge_error_not_a_score(store: RunStore) -> None:
    rid = run_id(store)
    summary = judge_run(store, rid, make_judge(), QUESTIONS, {"a.md#chunk_0": "miss"}, workers=1)
    assert summary.judge_errors == 2  # q001 and q002 retrieved the missing chunk
    q001 = by_question(store, rid)["q001"]
    assert q001.faithfulness is None and q001.correctness is None  # type: ignore[attr-defined]
    [failure] = store.judgments(q001.id)  # type: ignore[attr-defined]
    assert failure.metric == "all" and "not in the corpus" in (failure.error or "")


def test_judge_run_rejects_bad_input(store: RunStore) -> None:
    rid = run_id(store)
    with pytest.raises(KeyError):
        judge_run(store, "run-nope", make_judge(), QUESTIONS, TEXTS)
    with pytest.raises(ValueError, match="workers"):
        judge_run(store, rid, make_judge(), QUESTIONS, TEXTS, workers=0)
    with pytest.raises(ValueError, match="not in the golden set: q004"):
        judge_run(store, rid, make_judge(), QUESTIONS[:3], TEXTS)


def test_judge_run_refuses_retrieval_only_runs(store: RunStore) -> None:
    run(store, FakePipeline(), retrieval_only=True)
    [stored] = store.list_runs()
    with pytest.raises(ValueError, match="retrieval-only: it has no answers to judge"):
        judge_run(store, stored.id, make_judge(), QUESTIONS, TEXTS)


def test_interrupted_judging_keeps_finished_verdicts(store: RunStore) -> None:
    rid = run_id(store)
    relevant = '{"reasoning": "on topic", "score": 3}'
    judge = make_judge({"relevance": [relevant, relevant, KeyboardInterrupt()]})
    with pytest.raises(KeyboardInterrupt):
        judge_run(store, rid, judge, QUESTIONS, TEXTS, workers=1)
    results = by_question(store, rid)
    assert [results[q].relevance for q in ("q001", "q002", "q003")] == [3, 3, None]  # type: ignore[attr-defined]


# --- ragjury judge ---------------------------------------------------------------------------


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, offline_tokenizer: object) -> Path:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "cors.md").write_text(DOC)
    start = DOC.index("Add CORSMiddleware")
    gold = span("cors.md", start, start + len("Add CORSMiddleware"))
    cors = question("q001", [gold]).model_copy(update={"question": "Add CORSMiddleware?"})
    write_questions(tmp_path / "golden.jsonl", [cors, question("q002")])
    (tmp_path / "bm25.yaml").write_text(
        "name: bm25-test\nretriever: bm25\nchunker: heading\ntop_k: 2\n"
    )
    provider = JudgeProvider(
        {"generator": ["Use CORSMiddleware [cors.md#chunk_0].", "I don't know."]}
    )
    monkeypatch.setattr(
        cli, "LLMClient", lambda cache: LLMClient({"ollama": provider}, cache=cache)
    )
    monkeypatch.chdir(tmp_path)
    return tmp_path


def invoke(*args: str) -> object:
    return CliRunner().invoke(cli.app, list(args))


RUN_ARGS = ["run", "--config", "bm25.yaml", "--golden", "golden.jsonl", "--corpus", "corpus",
            "--db", "runs.db", "--cache-dir", "cache", "--workers", "1"]  # fmt: skip


def test_cli_run_with_judge(project: Path) -> None:
    result = invoke(*RUN_ARGS, "--judge")
    assert result.exit_code == 0, result.output  # type: ignore[attr-defined]
    output = result.output  # type: ignore[attr-defined]
    assert "Judged run-" in output and f"with {DEFAULT_JUDGE_MODEL}" in output
    assert "Faithfulness 0.667 · relevance 3.00/3 · correctness pass rate 1.000" in output
    assert "Refusal accuracy 1.000 · false refusals 0" in output
    [stored] = RunStore(project / "runs.db").list_runs()
    assert stored.judge_model == DEFAULT_JUDGE_MODEL


def test_cli_judge_defaults_to_the_newest_run(project: Path) -> None:
    assert invoke(*RUN_ARGS).exit_code == 0  # type: ignore[attr-defined]
    result = invoke("judge", "--db", "runs.db", "--corpus", "corpus", "--cache-dir", "cache",
                    "--judge-model", "other-judge")  # fmt: skip
    assert result.exit_code == 0, result.output  # type: ignore[attr-defined]
    assert "with other-judge" in result.output  # type: ignore[attr-defined]
    assert "2 answers judged" in result.output  # type: ignore[attr-defined]


def test_cli_judge_refuses_changed_inputs(project: Path) -> None:
    assert invoke(*RUN_ARGS).exit_code == 0  # type: ignore[attr-defined]
    (project / "corpus" / "cors.md").write_text(DOC + "\nMore text.\n")
    result = invoke("judge", "--db", "runs.db", "--corpus", "corpus")
    assert result.exit_code == 1 and "corpus in corpus changed" in result.output  # type: ignore[attr-defined]
    (project / "golden.jsonl").write_text((project / "golden.jsonl").read_text() + "\n")
    result = invoke("judge", "--db", "runs.db", "--corpus", "corpus")
    assert result.exit_code == 1 and "changed since run" in result.output  # type: ignore[attr-defined]
    (project / "golden.jsonl").unlink()
    result = invoke("judge", "--db", "runs.db", "--corpus", "corpus")
    assert result.exit_code == 1 and "not found" in result.output  # type: ignore[attr-defined]


@pytest.mark.usefixtures("project")
def test_cli_judge_needs_a_run() -> None:
    result = invoke("judge", "--db", "none.db")
    assert result.exit_code == 1 and "ragjury run" in result.output  # type: ignore[attr-defined]
    RunStore(Path("empty.db")).close()
    result = invoke("judge", "--db", "empty.db")
    assert result.exit_code == 1 and "has no runs" in result.output  # type: ignore[attr-defined]
    result = invoke("judge", "run-nope", "--db", "empty.db")
    assert result.exit_code == 1 and "no run run-nope" in result.output  # type: ignore[attr-defined]
