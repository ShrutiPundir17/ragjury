"""Tests for the RAGAS cross-check, with a fake scorer: no model, no network."""

from __future__ import annotations

import asyncio
import math
import signal
import sqlite3
import sys
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import pytest

from ragjury import cli
from ragjury.exceptions import ConfigError
from ragjury.judge import ragas_adapter
from ragjury.judge.ragas_adapter import (
    OllamaRagasScorer,
    cross_check_run,
    summarize_crosscheck,
)
from ragjury.runner import judge_run
from ragjury.store.db import RunStore
from ragjury.store.models import CrossCheck
from tests.unit.test_judge_run import (
    RUN_ARGS,
    TEXTS,
    invoke,
    make_judge,
    project,  # noqa: F401 - pytest fixture used by the CLI tests
    run_id,
)
from tests.unit.test_runner import QUESTIONS, FakePipeline

Value = float | BaseException


class FakeScorer:
    """Returns scripted scores per (metric, question) and records every call."""

    tool = "ragas test"
    model = "judge-model"

    def __init__(
        self, scores: dict[tuple[str, str], Value] | None = None, delay: float = 0
    ) -> None:
        self.scores = scores or {}
        self.delay = delay
        self.calls: list[tuple[str, str, tuple[str, ...], str]] = []
        self.active = 0
        self.peak = 0
        self.closed = False

    async def _score(
        self, metric: str, question: str, contexts: Sequence[str], extra: str
    ) -> float:
        self.calls.append((metric, question, tuple(contexts), extra))
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            await asyncio.sleep(self.delay)
        finally:
            self.active -= 1
        qid = question.split()[1].rstrip("?")
        value = self.scores.get((metric, qid), 0.5)
        if isinstance(value, BaseException):
            raise value
        return value

    async def faithfulness(self, question: str, answer: str, contexts: Sequence[str]) -> float:
        return await self._score("faithfulness", question, contexts, answer)

    async def context_recall(self, question: str, contexts: Sequence[str], reference: str) -> float:
        return await self._score("context_recall", question, contexts, reference)

    async def aclose(self) -> None:
        self.closed = True


@pytest.fixture
def store(tmp_path: Path) -> RunStore:
    return RunStore(tmp_path / "runs.db")


def judged_run(store: RunStore) -> str:
    rid = run_id(store)
    judge_run(store, rid, make_judge(), QUESTIONS, TEXTS, workers=1)
    return rid


def rows(store: RunStore, rid: str) -> dict[tuple[str, str], CrossCheck]:
    qids = {r.id: r.question_id for r in store.results(rid)}
    return {(qids[c.result_id], c.metric): c for c in store.crosschecks(rid)}


# --- what gets scored -----------------------------------------------------------------------


def test_scores_answerable_questions_and_skips_the_rest(store: RunStore) -> None:
    rid = judged_run(store)
    scorer = FakeScorer({("faithfulness", "q001"): 1.0, ("context_recall", "q003"): 0.0})
    report = cross_check_run(store, rid, scorer, QUESTIONS, TEXTS, workers=2)
    stored = rows(store, rid)
    # q001-q003 are answered and answerable; q004 is unanswerable, so RAGAS has nothing to do.
    assert set(stored) == {(q, m) for q in ("q001", "q002", "q003")
                           for m in ("faithfulness", "context_recall")}  # fmt: skip
    assert stored["q001", "faithfulness"].score == 1.0
    assert stored["q003", "context_recall"].score == 0.0
    assert all(c.tool == "ragas test" and c.judge_model == "judge-model" for c in stored.values())
    assert all(c.error is None and c.latency_ms is not None for c in stored.values())
    assert report.scored == 6 and report.errors == 0 and scorer.closed


def test_scorer_gets_chunk_texts_question_answer_and_reference(store: RunStore) -> None:
    rid = judged_run(store)
    scorer = FakeScorer()
    cross_check_run(store, rid, scorer, QUESTIONS, TEXTS, workers=1)
    calls = {(m, q.split()[1].rstrip("?")): (c, e) for m, q, c, e in scorer.calls}
    # Plain chunk texts in retrieval order: no "[id]" headers, which RAGAS does not expect.
    assert calls["faithfulness", "q002"] == (("miss text", "hit text"), "answer q002")
    assert calls["context_recall", "q001"] == (("hit text", "miss text"), "answer")


def test_refused_answerable_question_gets_context_recall_only(store: RunStore) -> None:
    rid = run_id(store)
    [refused] = [r for r in store.results(rid) if r.question_id == "q004"]
    questions = [q if q.id != "q004" else QUESTIONS[0].model_copy(update={"id": "q004"})
                 for q in QUESTIONS]  # fmt: skip
    cross_check_run(store, rid, FakeScorer(), questions, TEXTS, workers=1)
    assert refused.refused
    assert {m for q, m in rows(store, rid) if q == "q004"} == {"context_recall"}


def test_failed_pipeline_answers_are_skipped(store: RunStore) -> None:
    rid = run_id(store, FakePipeline(fail={"q002"}))
    cross_check_run(store, rid, FakeScorer(), QUESTIONS, TEXTS, workers=1)
    assert not any(q == "q002" for q, _ in rows(store, rid))


# --- failures are errors, never 0 -----------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (math.nan, "no usable score (nan)"),
        (1.5, "no usable score (1.5)"),
        (ValueError("bad JSON"), "ValueError: bad JSON"),
    ],
)
def test_unusable_scores_are_stored_as_errors(store: RunStore, value: Value, message: str) -> None:
    rid = judged_run(store)
    scorer = FakeScorer({("faithfulness", "q001"): value})
    report = cross_check_run(store, rid, scorer, QUESTIONS, TEXTS, workers=1)
    row = rows(store, rid)["q001", "faithfulness"]
    assert row.score is None and message in (row.error or "")
    assert report.errors == 1 and report.scored == 5


def test_a_slow_score_times_out_into_an_error(
    store: RunStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    rid = judged_run(store)
    monkeypatch.setattr(ragas_adapter, "DEFAULT_TIMEOUT_S", 0.01)
    cross_check_run(store, rid, FakeScorer(delay=1), QUESTIONS, TEXTS, workers=6)
    assert all(
        c.score is None and "no score within" in (c.error or "") for c in rows(store, rid).values()
    )


def test_missing_or_no_chunks_are_errors(store: RunStore) -> None:
    rid = judged_run(store)
    scorer = FakeScorer()
    cross_check_run(store, rid, scorer, QUESTIONS, {"a.md#chunk_0": "miss"}, workers=1)
    stored = rows(store, rid)
    assert "not in the corpus: a.md#chunk_2" in (stored["q001", "faithfulness"].error or "")
    assert stored["q003", "faithfulness"].score == 0.5  # q003 only retrieved the known chunk
    with sqlite3.connect(store.path) as db:
        db.execute("UPDATE results SET retrieved_ids = '[]' WHERE question_id = 'q003'")
    cross_check_run(store, rid, scorer, QUESTIONS, TEXTS, workers=1)
    assert rows(store, rid)["q003", "context_recall"].error == "no retrieved chunks"


# --- storage ---------------------------------------------------------------------------------


def test_cross_checking_again_replaces_and_judging_again_keeps(store: RunStore) -> None:
    rid = judged_run(store)
    cross_check_run(store, rid, FakeScorer(), QUESTIONS, TEXTS, workers=1)
    cross_check_run(store, rid, FakeScorer({("faithfulness", "q001"): 0.9}), QUESTIONS, TEXTS)
    assert len(store.crosschecks(rid)) == 6
    assert rows(store, rid)["q001", "faithfulness"].score == 0.9
    judge_run(store, rid, make_judge(), QUESTIONS, TEXTS, workers=1)
    assert len(store.crosschecks(rid)) == 6  # a judge re-run never clears the cross-check


def test_ctrl_c_keeps_finished_scores_and_closes_the_client(store: RunStore) -> None:
    rid = judged_run(store)
    scorer = FakeScorer(delay=0.01)

    def press_ctrl_c(done: int, _total: int) -> None:
        if done == 3:  # a real SIGINT, as when the user presses Ctrl+C mid-run
            signal.raise_signal(signal.SIGINT)

    with pytest.raises(KeyboardInterrupt):
        cross_check_run(store, rid, scorer, QUESTIONS, TEXTS, workers=1, progress=press_ctrl_c)
    assert 3 <= len(store.crosschecks(rid)) < 6
    assert scorer.closed


def test_scores_are_saved_while_the_run_goes(
    store: RunStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    rid = judged_run(store)
    monkeypatch.setattr(ragas_adapter, "_SAVE_EVERY", 2)
    stored_so_far: list[int] = []
    cross_check_run(
        store, rid, FakeScorer(), QUESTIONS, TEXTS, workers=1,
        progress=lambda *_: stored_so_far.append(len(store.crosschecks(rid))),
    )  # fmt: skip
    assert stored_so_far == [0, 0, 2, 2, 4, 4]
    assert len(store.crosschecks(rid)) == 6


def test_workers_limit_parallel_scoring(store: RunStore) -> None:
    rid = judged_run(store)
    scorer = FakeScorer(delay=0.01)
    cross_check_run(store, rid, scorer, QUESTIONS, TEXTS, workers=2)
    assert scorer.peak == 2
    scorer = FakeScorer(delay=0.01)
    cross_check_run(store, rid, scorer, QUESTIONS, TEXTS, workers=1)
    assert scorer.peak == 1


def test_progress_reaches_the_total(store: RunStore) -> None:
    rid = judged_run(store)
    seen: list[tuple[int, int]] = []
    cross_check_run(store, rid, FakeScorer(), QUESTIONS, TEXTS, progress=lambda *a: seen.append(a))
    assert seen[-1] == (6, 6) and len(seen) == 6


def test_bad_input_is_rejected(store: RunStore) -> None:
    rid = judged_run(store)
    with pytest.raises(ValueError, match="workers"):
        cross_check_run(store, rid, FakeScorer(), QUESTIONS, TEXTS, workers=0)
    with pytest.raises(KeyError):
        cross_check_run(store, "run-nope", FakeScorer(), QUESTIONS, TEXTS)
    with pytest.raises(ValueError, match="not in the golden set: q004"):
        cross_check_run(store, rid, FakeScorer(), QUESTIONS[:3], TEXTS)
    with pytest.raises(KeyError):
        summarize_crosscheck(store, "run-nope")


def test_store_crosscheck_methods_reject_unknown_ids(store: RunStore) -> None:
    with pytest.raises(KeyError):
        store.start_crosscheck("run-nope")
    row = CrossCheck(result_id=999, metric="faithfulness", tool="t", judge_model="m")
    with pytest.raises(KeyError):
        store.save_crosschecks([row])
    assert store.crosschecks("run-nope") == []


def test_older_database_gains_the_crosschecks_table(tmp_path: Path) -> None:
    path = tmp_path / "runs.db"
    old = RunStore(path)
    rid = run_id(old)
    old.close()
    with sqlite3.connect(path) as db:
        db.execute("DROP TABLE crosschecks")
    assert RunStore(path).crosschecks(rid) == []


# --- comparison ------------------------------------------------------------------------------


def test_report_compares_with_the_judge_and_span_recall(store: RunStore) -> None:
    rid = judged_run(store)  # judge faithfulness 2/3 everywhere; span recall 1, 1, 0
    scorer = FakeScorer({
        ("faithfulness", "q001"): 1.0, ("faithfulness", "q002"): 0.5,
        ("faithfulness", "q003"): 0.0,
        ("context_recall", "q001"): 0.8, ("context_recall", "q002"): 1.0,
        ("context_recall", "q003"): 0.25,
    })  # fmt: skip
    report = cross_check_run(store, rid, scorer, QUESTIONS, TEXTS)
    faith, recall = report.comparisons
    assert (faith.metric, faith.ours, faith.n) == ("faithfulness", "judge faithfulness", 3)
    assert faith.ours_mean == pytest.approx(2 / 3) and faith.ragas_mean == pytest.approx(0.5)
    assert faith.pearson is None and faith.spearman is None  # the judge side is constant
    assert faith.disagreements[0][0] == "q003"
    assert faith.within_tolerance == pytest.approx(1 / 3)
    assert (recall.metric, recall.ours) == ("context_recall", "span Recall@k")
    assert recall.mean_abs_diff == pytest.approx((0.2 + 0 + 0.25) / 3)
    assert recall.within_tolerance == pytest.approx(2 / 3)
    assert recall.pearson is not None and recall.pearson > 0.9
    # Equal scores are not listed as disagreements.
    assert [d[0] for d in recall.disagreements] == ["q003", "q001"]
    assert report.tool == "ragas test" and report.judge_model == "judge-model"


def test_report_without_scores_is_empty(store: RunStore) -> None:
    rid = run_id(store)
    report = summarize_crosscheck(store, rid)
    assert report.comparisons == () and report.scored == report.errors == 0
    assert report.tool == ""


# --- the real RAGAS wrapper, without calling a model -----------------------------------------


def test_scorer_needs_the_ragas_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "ragas", None)
    with pytest.raises(ConfigError, match=r"ragjury\[ragas\]"):
        OllamaRagasScorer("llama3.1:8b")


def test_scorer_turns_off_telemetry_and_delegates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("ragas")
    monkeypatch.delenv("RAGAS_DO_NOT_TRACK", raising=False)
    scorer = OllamaRagasScorer("llama3.1:8b", cache_dir=tmp_path / "ragas")
    import os

    assert os.environ["RAGAS_DO_NOT_TRACK"] == "true"
    assert scorer.tool.startswith("ragas 0.4") and scorer.model == "llama3.1:8b"
    seen: list[dict[str, object]] = []

    async def fake_ascore(**kwargs: object) -> SimpleNamespace:
        seen.append(kwargs)
        return SimpleNamespace(value=0.75)

    monkeypatch.setattr(scorer._faithfulness, "ascore", fake_ascore)
    monkeypatch.setattr(scorer._context_recall, "ascore", fake_ascore)

    async def both() -> tuple[float, float]:
        f = await scorer.faithfulness("q?", "a", ("c1",))
        r = await scorer.context_recall("q?", ("c1",), "ref")
        await scorer.aclose()
        return f, r

    assert asyncio.run(both()) == (0.75, 0.75)
    assert seen == [
        {"user_input": "q?", "response": "a", "retrieved_contexts": ["c1"]},
        {"user_input": "q?", "retrieved_contexts": ["c1"], "reference": "ref"},
    ]


# --- ragjury crosscheck ----------------------------------------------------------------------


@pytest.fixture
def fake_scorer(monkeypatch: pytest.MonkeyPatch) -> FakeScorer:
    # The fake keys on the question's second word: "Add CORSMiddleware?" -> "CORSMiddleware".
    scorer = FakeScorer({("faithfulness", "CORSMiddleware"): math.nan})
    monkeypatch.setattr(cli, "OllamaRagasScorer", lambda model, **_: scorer)
    return scorer


@pytest.mark.usefixtures("fake_scorer")
def test_cli_crosscheck_prints_the_comparison(project: Path) -> None:  # noqa: F811
    assert invoke(*RUN_ARGS, "--judge").exit_code == 0  # type: ignore[attr-defined]
    result = invoke("crosscheck", "--db", "runs.db", "--corpus", "corpus", "--cache-dir", "cache")
    output = result.output  # type: ignore[attr-defined]
    assert result.exit_code == 0, output  # type: ignore[attr-defined]
    assert "Cross-checked run-" in output and "with ragas test on judge-model" in output
    assert "context_recall: RAGAS 0.500 vs span Recall@k 1.000 (n=1)" in output
    assert "1 RAGAS scores failed; they are stored as errors, not as 0" in output


@pytest.mark.usefixtures("fake_scorer")
def test_cli_crosscheck_without_scores_says_so(project: Path) -> None:  # noqa: F811
    assert invoke(*RUN_ARGS).exit_code == 0  # type: ignore[attr-defined]
    with sqlite3.connect(project / "runs.db") as db:
        db.execute("UPDATE results SET error = 'down'")
    result = invoke("crosscheck", "--db", "runs.db", "--corpus", "corpus")
    assert result.exit_code == 0 and "No result has both" in result.output  # type: ignore[attr-defined]


@pytest.mark.usefixtures("project", "fake_scorer")
def test_cli_crosscheck_needs_a_run() -> None:
    result = invoke("crosscheck", "--db", "none.db")
    assert result.exit_code == 1 and "ragjury run" in result.output  # type: ignore[attr-defined]
    RunStore(Path("empty.db")).close()
    result = invoke("crosscheck", "--db", "empty.db")
    assert result.exit_code == 1 and "has no runs" in result.output  # type: ignore[attr-defined]
    result = invoke("crosscheck", "run-nope", "--db", "empty.db")
    assert result.exit_code == 1 and "no run run-nope" in result.output  # type: ignore[attr-defined]


def test_cli_crosscheck_reports_a_missing_extra(
    project: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert invoke(*RUN_ARGS).exit_code == 0  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ragas", None)
    result = invoke("crosscheck", "--db", "runs.db", "--corpus", "corpus")
    assert result.exit_code == 1 and "ragjury[ragas]" in result.output  # type: ignore[attr-defined]
