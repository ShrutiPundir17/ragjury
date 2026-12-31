"""Tests for the run store, the runner and `ragjury run`, with a fake pipeline."""

from __future__ import annotations

import json
import subprocess
import threading
from datetime import UTC, datetime
from pathlib import Path

import pytest
from sqlalchemy.exc import IntegrityError
from typer.testing import CliRunner

from ragjury import cli
from ragjury.config import PipelineConfig
from ragjury.datagen.schema import GoldenQuestion, GoldSpan, write_questions
from ragjury.exceptions import ProviderError
from ragjury.pipeline.base import Answer, Pipeline, Retrieval, Usage
from ragjury.pipeline.chunkers import Chunk
from ragjury.pipeline.retrievers import RetrievedChunk
from ragjury.providers.client import LLMClient
from ragjury.runner import git_sha, new_run_id, run_eval, score_answer
from ragjury.store.db import RunStore
from ragjury.store.models import Result, Run
from tests.fakes import FakeProvider

CONFIG = PipelineConfig(name="test", top_k=3)


def chunk(doc_id: str, start: int, end: int, index: int) -> Chunk:
    return Chunk(f"{doc_id}#chunk_{index}", doc_id, index, "x" * (end - start), start, end, (), 1)


def span(doc_id: str, start: int, end: int) -> GoldSpan:
    return GoldSpan(doc_id=doc_id, start=start, end=end, text="x" * (end - start))


def question(qid: str, gold: list[GoldSpan] | None = None) -> GoldenQuestion:
    answerable = gold is not None
    return GoldenQuestion(
        id=qid,
        question=f"question {qid}?",
        expected_answer="answer",
        type="factual" if answerable else "unanswerable",
        difficulty="easy",
        answerable=answerable,
        gold_doc_ids=tuple(sorted({s.doc_id for s in gold or []})),
        gold_spans=tuple(gold or ()),
        source="human",
        reviewed_by="Tester",
    )


MISS = chunk("a.md", 0, 50, 0)
HIT = chunk("a.md", 100, 200, 2)
GOLD = [span("a.md", 120, 140)]
QUESTIONS = [
    question("q001", GOLD),  # gold at rank 1
    question("q002", GOLD),  # gold at rank 2
    question("q003", GOLD),  # missed
    question("q004"),  # unanswerable, refused
]
RANKINGS = {"q001": [HIT, MISS], "q002": [MISS, HIT], "q003": [MISS], "q004": [MISS]}


class FakePipeline:
    """Answers from fixed rankings; can fail, interrupt or wait for a parallel call."""

    def __init__(
        self,
        fail: set[str] | None = None,
        raise_on: dict[str, BaseException] | None = None,
        barrier: threading.Barrier | None = None,
    ) -> None:
        self.fail = fail or set()
        self.raise_on = raise_on or {}
        self.barrier = barrier
        self.threads: set[str] = set()
        self._lock = threading.Lock()

    def retrieve(self, text: str) -> Retrieval:
        qid = text.split()[1].rstrip("?")
        if qid in self.fail:
            raise ProviderError("index is gone")
        contexts = tuple(RetrievedChunk(c, 1.0, i) for i, c in enumerate(RANKINGS[qid], 1))
        return Retrieval(text, contexts, 2.0)

    def answer(self, text: str) -> Answer:
        qid = text.split()[1].rstrip("?")
        with self._lock:
            self.threads.add(threading.current_thread().name)
        if self.barrier is not None and qid in ("q001", "q002"):
            self.barrier.wait()  # both must be in flight at once, or this times out
        if qid in self.raise_on:
            raise self.raise_on[qid]
        if qid in self.fail:
            raise ProviderError("ollama is down")
        refused = qid == "q004"
        contexts = tuple(RetrievedChunk(c, 1.0, i) for i, c in enumerate(RANKINGS[qid], 1))
        return Answer(
            question=text,
            text="I don't know." if refused else f"answer {qid}",
            contexts=contexts,
            citations=() if refused else (contexts[0].chunk.chunk_id,),
            refused=refused,
            usage=Usage(prompt_tokens=100, completion_tokens=10),
            latency_ms=50.0,
            retrieval_ms=5.0,
            generation_ms=45.0,
        )


@pytest.fixture
def store(tmp_path: Path) -> RunStore:
    return RunStore(tmp_path / "runs.db")


def run(
    store: RunStore, pipeline: Pipeline, workers: int = 4, *, retrieval_only: bool = False
) -> object:
    return run_eval(
        pipeline,
        CONFIG,
        QUESTIONS,
        store,
        dataset_path=Path("golden.jsonl"),
        dataset_hash="d" * 64,
        corpus_hash="c" * 64,
        workers=workers,
        commit="abc123",
        retrieval_only=retrieval_only,
    )


# --- store --------------------------------------------------------------------------


def make_run(run_id: str, hour: int) -> Run:
    return Run(
        id=run_id,
        created_at=datetime(2026, 12, 20, hour, tzinfo=UTC),
        config_name="test",
        config_hash="h",
        config_json="{}",
        dataset_path="g",
        dataset_hash="d",
        corpus_hash="c",
        k=5,
        n_questions=1,
    )


def test_store_round_trip_and_ordering(store: RunStore) -> None:
    store.add_run(make_run("run-a", 9))
    store.add_run(make_run("run-b", 10))
    store.add_results(
        [
            Result(run_id="run-a", question_id="q002", question_type="factual"),
            Result(run_id="run-a", question_id="q001", question_type="factual", hit=1.0),
        ]
    )
    assert [r.id for r in store.list_runs()] == ["run-b", "run-a"]
    assert [r.question_id for r in store.results("run-a")] == ["q001", "q002"]
    assert store.results("run-b") == []
    finished = store.finish_run("run-a", "completed", 1.5)
    assert (finished.status, finished.duration_s) == ("completed", 1.5)
    assert store.get_run("nope") is None
    with pytest.raises(KeyError):
        store.finish_run("nope", "completed", 1.0)


def test_store_enforces_run_and_unique_question(store: RunStore) -> None:
    with pytest.raises(IntegrityError):
        store.add_results([Result(run_id="missing", question_id="q1", question_type="factual")])
    store.add_run(make_run("run-a", 9))
    store.add_results([Result(run_id="run-a", question_id="q1", question_type="factual")])
    with pytest.raises(IntegrityError):
        store.add_results([Result(run_id="run-a", question_id="q1", question_type="factual")])


def test_store_reopens_existing_file(tmp_path: Path) -> None:
    RunStore(tmp_path / "x" / "runs.db").add_run(make_run("run-a", 9))
    assert [r.id for r in RunStore(tmp_path / "x" / "runs.db").list_runs()] == ["run-a"]


# --- runner -------------------------------------------------------------------------


def test_run_is_stored_with_everything_needed_to_reproduce_it(store: RunStore) -> None:
    summary = run(store, FakePipeline())
    stored = store.get_run(summary.run.id)  # type: ignore[attr-defined]
    assert stored is not None
    assert stored.status == "completed"
    assert stored.config_hash == CONFIG.config_hash()
    assert json.loads(stored.config_json)["top_k"] == 3
    assert (stored.dataset_hash, stored.corpus_hash, stored.git_sha) == (
        "d" * 64,
        "c" * 64,
        "abc123",
    )
    assert (stored.k, stored.n_questions) == (3, 4)
    assert stored.duration_s is not None and stored.duration_s >= 0


def test_per_question_scores(store: RunStore) -> None:
    summary = run(store, FakePipeline())
    rows = {r.question_id: r for r in store.results(summary.run.id)}  # type: ignore[attr-defined]
    assert (rows["q001"].hit, rows["q001"].rr) == (1.0, 1.0)
    assert (rows["q002"].hit, rows["q002"].rr) == (1.0, 0.5)
    assert (rows["q003"].hit, rows["q003"].rr, rows["q003"].recall) == (0.0, 0.0, 0.0)
    unanswerable = rows["q004"]
    assert unanswerable.hit is None and unanswerable.rr is None and unanswerable.ndcg is None
    assert unanswerable.refused is True
    assert json.loads(rows["q002"].retrieved_ids) == ["a.md#chunk_0", "a.md#chunk_2"]
    assert json.loads(rows["q001"].citations) == ["a.md#chunk_2"]
    assert (rows["q001"].tokens_in, rows["q001"].tokens_out) == (100, 10)
    assert rows["q001"].faithfulness is None  # set later by the judge, never defaulted to 0


def test_summary_means_and_refusals(store: RunStore) -> None:
    summary = run(store, FakePipeline())
    assert summary.scored == 3  # type: ignore[attr-defined]
    assert summary.retrieval.reciprocal_rank == pytest.approx(0.5)  # type: ignore[attr-defined]
    assert summary.retrieval.hit == pytest.approx(2 / 3)  # type: ignore[attr-defined]
    assert summary.refusals == {True: 0, False: 1}  # type: ignore[attr-defined]
    assert summary.errors == 0  # type: ignore[attr-defined]


def test_questions_run_in_parallel(store: RunStore) -> None:
    pipeline = FakePipeline(barrier=threading.Barrier(2, timeout=5))
    run(store, pipeline, workers=4)
    assert len(pipeline.threads) >= 2


def test_one_worker_still_completes(store: RunStore) -> None:
    summary = run(store, FakePipeline(), workers=1)
    assert summary.run.status == "completed"  # type: ignore[attr-defined]


def test_failed_question_is_stored_without_scores(store: RunStore) -> None:
    summary = run(store, FakePipeline(fail={"q002"}))
    assert summary.run.status == "partial"  # type: ignore[attr-defined]
    assert summary.errors == 1  # type: ignore[attr-defined]
    rows = {r.question_id: r for r in store.results(summary.run.id)}  # type: ignore[attr-defined]
    assert rows["q002"].error == "ProviderError: ollama is down"
    assert rows["q002"].hit is None and rows["q002"].answer is None
    assert rows["q001"].hit == 1.0  # the others are unaffected
    assert summary.scored == 2  # type: ignore[attr-defined]


@pytest.mark.parametrize("error", [KeyboardInterrupt(), RuntimeError("bug")])
def test_interrupted_run_is_marked_failed_and_keeps_finished_results(
    store: RunStore, error: BaseException
) -> None:
    with pytest.raises(type(error)):
        run(store, FakePipeline(raise_on={"q003": error}), workers=1)
    [stored] = store.list_runs()
    assert stored.status == "failed"
    assert stored.error is not None and type(error).__name__ in stored.error
    assert {r.question_id for r in store.results(stored.id)} <= {"q001", "q002", "q004"}


def test_same_inputs_give_identical_scores(store: RunStore) -> None:
    first = run(store, FakePipeline())
    second = run(store, FakePipeline())

    def scores(summary: object) -> list[tuple[object, ...]]:
        return [
            (r.question_id, r.hit, r.recall, r.precision, r.rr, r.ndcg, r.retrieved_ids)
            for r in store.results(summary.run.id)  # type: ignore[attr-defined]
        ]

    assert scores(first) == scores(second)
    assert first.run.id != second.run.id  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("questions", "workers", "message"),
    [
        ([], 4, "no questions"),
        ([question("q1"), question("q1")], 4, "unique"),
        ([question("q1")], 0, "workers"),
    ],
)
def test_rejects_bad_input(
    store: RunStore, questions: list[GoldenQuestion], workers: int, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        run_eval(
            FakePipeline(), CONFIG, questions, store, dataset_path=Path("g"), dataset_hash="d",
            corpus_hash="c", workers=workers,
        )  # fmt: skip
    assert store.list_runs() == []


def test_score_answer_is_pure() -> None:
    answer = FakePipeline().answer("question q002?")
    assert score_answer(QUESTIONS[1], answer, "r", 3) == score_answer(QUESTIONS[1], answer, "r", 3)


def test_run_ids_sort_by_time() -> None:
    early = new_run_id(datetime(2026, 12, 20, 9, 0, 0, tzinfo=UTC))
    late = new_run_id(datetime(2026, 12, 20, 10, 0, 0, tzinfo=UTC))
    assert early.startswith("run-20261220-090000-") and early < late


def test_git_sha(tmp_path: Path) -> None:
    assert git_sha(tmp_path) is None  # not a repository
    git = ["git", "-c", "user.name=T", "-c", "user.email=t@example.com"]
    subprocess.run([*git, "init", "-q"], cwd=tmp_path, check=True)
    (tmp_path / "f.txt").write_text("1")
    subprocess.run([*git, "add", "f.txt"], cwd=tmp_path, check=True)
    subprocess.run([*git, "commit", "-q", "-m", "c"], cwd=tmp_path, check=True)
    sha = git_sha(tmp_path)
    assert sha is not None and len(sha) == 40
    (tmp_path / "f.txt").write_text("2")
    assert git_sha(tmp_path) == f"{sha}-dirty"


# --- CLI ----------------------------------------------------------------------------

DOC = "# CORS\n\nAdd CORSMiddleware to allow cross-origin requests.\n"


@pytest.mark.usefixtures("offline_tokenizer")
def test_cli_run_stores_and_prints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "cors.md").write_text(DOC)
    start = DOC.index("Add CORSMiddleware")
    gold = span("cors.md", start, start + len("Add CORSMiddleware"))
    golden = tmp_path / "golden.jsonl"
    cors = question("q001", [gold]).model_copy(update={"question": "Add CORSMiddleware?"})
    write_questions(golden, [cors, question("q002")])
    config = tmp_path / "bm25.yaml"
    config.write_text("name: bm25-test\nretriever: bm25\nchunker: heading\ntop_k: 2\n")
    fake = FakeProvider("ollama", ["Use CORSMiddleware [cors.md#chunk_0].", "I don't know."])
    monkeypatch.setattr(cli, "LLMClient", lambda cache: LLMClient({"ollama": fake}, cache=cache))
    db = tmp_path / "runs.db"
    result = CliRunner().invoke(
        cli.app,
        ["run", "--config", str(config), "--golden", str(golden), "--corpus", str(corpus),
         "--db", str(db), "--cache-dir", str(tmp_path / "cache"), "--workers", "1"],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert ": completed" in result.output
    assert "Retrieval@2 over 1 questions: hit 1.000" in result.output
    assert "Refused 1 of 1 questions that should be declined, and 0 that" in result.output
    [stored] = RunStore(db).list_runs()
    assert stored.config_name == "bm25-test" and stored.n_questions == 2
    assert len(RunStore(db).results(stored.id)) == 2


def test_retrieval_only_run_scores_chunks_without_answers(store: RunStore) -> None:
    summary = run(store, FakePipeline(fail={"q003"}), retrieval_only=True)
    [stored] = store.list_runs()
    assert stored.mode == "retrieval" and stored.status == "partial"
    by_id = {r.question_id: r for r in store.results(stored.id)}
    q1, q2 = by_id["q001"], by_id["q002"]
    assert (q1.rr, q2.rr) == (1.0, 0.5)
    assert json.loads(q2.retrieved_ids) == [MISS.chunk_id, HIT.chunk_id]
    assert q1.answer is None and q1.refused is None and q1.tokens_in is None
    assert q1.latency_ms is None and q1.retrieval_ms == 2.0
    assert by_id["q004"].hit is None
    assert by_id["q003"].error == "ProviderError: index is gone"
    assert summary.refusals == {True: 0, False: 0}  # type: ignore[attr-defined]


def test_full_runs_have_no_mode(store: RunStore) -> None:
    run(store, FakePipeline())
    assert store.list_runs()[0].mode is None


def test_retrieval_only_needs_a_pipeline_that_can_retrieve(store: RunStore) -> None:
    class AnswerOnly:
        def answer(self, text: str) -> Answer:
            raise AssertionError("not called")

    with pytest.raises(ValueError, match="cannot run retrieval on its own"):
        run(store, AnswerOnly(), retrieval_only=True)
    assert store.list_runs() == []


def test_cli_retrieval_only_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "cors.md").write_text(DOC)
    start = DOC.index("Add CORSMiddleware")
    gold = span("cors.md", start, start + len("Add CORSMiddleware"))
    golden = tmp_path / "golden.jsonl"
    cors = question("q001", [gold]).model_copy(update={"question": "Add CORSMiddleware?"})
    write_questions(golden, [cors, question("q002")])
    config = tmp_path / "bm25.yaml"
    config.write_text("name: bm25-test\nretriever: bm25\nchunker: heading\ntop_k: 2\n")
    fake = FakeProvider("ollama", [])
    monkeypatch.setattr(cli, "LLMClient", lambda cache: LLMClient({"ollama": fake}, cache=cache))
    db = tmp_path / "runs.db"
    args = ["run", "--config", str(config), "--golden", str(golden), "--corpus", str(corpus),
            "--db", str(db), "--cache-dir", str(tmp_path / "cache"),
            "--retrieval-only"]  # fmt: skip
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    assert "2/2 questions retrieved" in result.output
    assert "Retrieval@2 over 1 questions: hit 1.000" in result.output
    assert "Retrieval only: no answers were generated" in result.output
    assert "Refused" not in result.output
    assert fake.requests == []  # no LLM call at all
    [stored] = RunStore(db).list_runs()
    assert stored.mode == "retrieval"
    judged = CliRunner().invoke(cli.app, [*args, "--judge"])
    assert judged.exit_code == 1 and "drop --judge" in judged.output


def test_cli_run_missing_corpus(tmp_path: Path) -> None:
    result = CliRunner().invoke(cli.app, ["run", "--corpus", str(tmp_path / "nope")])
    assert result.exit_code == 1
    assert "make corpus" in result.output
