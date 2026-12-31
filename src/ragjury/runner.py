"""Run one pipeline config over the golden set and store the run.

Questions are answered in parallel by a thread pool: answering is mostly waiting on the
LLM, and the pipeline's caches, rate limiter and embedder are safe to share between
threads. Results are written by the calling thread only, in small batches as questions
finish, so an interrupted run keeps what it finished and is marked ``failed``.

A question whose pipeline call fails is stored with its error and no scores, and the
run ends ``partial``. Scores of questions that worked are never affected.
"""

from __future__ import annotations

import json
import subprocess
import uuid
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from ragjury.config import PipelineConfig
from ragjury.datagen.schema import GoldenQuestion
from ragjury.exceptions import JudgeError, RAGJuryError
from ragjury.judge.judge import RULE, LLMJudge, judge_answer, judgment_details
from ragjury.metrics.refusal import refusal_accuracy
from ragjury.metrics.retrieval import RetrievalScores, mean_scores, score_retrieval
from ragjury.pipeline.base import Answer, Pipeline, Retrieval, RetrievingPipeline
from ragjury.store.db import JudgedRow, RunStore
from ragjury.store.models import Judgment, Result, Run

DEFAULT_WORKERS = 4
WRITE_BATCH = 10


@dataclass(frozen=True)
class RunSummary:
    """What a finished run produced.

    Attributes:
        run: The stored run.
        retrieval: Mean retrieval scores over questions with gold spans that did not fail;
            ``None`` when there are none.
        scored: Questions in ``retrieval``.
        refusals: Answers that declined, by whether the question was answerable.
        errors: Questions whose pipeline call failed.
    """

    run: Run
    retrieval: RetrievalScores | None
    scored: int
    refusals: dict[bool, int]
    errors: int


def score_answer(question: GoldenQuestion, answer: Answer, run_id: str, k: int) -> Result:
    """Build the stored result of one answered question (a pure function)."""
    chunks = [context.chunk for context in answer.contexts]
    retrieval = score_retrieval(chunks, question.gold_spans, k) if question.gold_spans else None
    return Result(
        run_id=run_id,
        question_id=question.id,
        question_type=question.type,
        retrieved_ids=json.dumps([chunk.chunk_id for chunk in chunks]),
        hit=retrieval.hit if retrieval else None,
        recall=retrieval.recall if retrieval else None,
        precision=retrieval.precision if retrieval else None,
        rr=retrieval.reciprocal_rank if retrieval else None,
        ndcg=retrieval.ndcg if retrieval else None,
        answer=answer.text,
        citations=json.dumps(list(answer.citations)),
        refused=answer.refused,
        latency_ms=answer.latency_ms,
        retrieval_ms=answer.retrieval_ms,
        generation_ms=answer.generation_ms,
        tokens_in=answer.usage.prompt_tokens,
        tokens_out=answer.usage.completion_tokens,
        cached=answer.usage.cached,
    )


def score_retrieval_only(
    question: GoldenQuestion, retrieval: Retrieval, run_id: str, k: int
) -> Result:
    """Build the stored result of a retrieval-only question: chunks and scores, no answer."""
    chunks = [context.chunk for context in retrieval.contexts]
    scores = score_retrieval(chunks, question.gold_spans, k) if question.gold_spans else None
    return Result(
        run_id=run_id,
        question_id=question.id,
        question_type=question.type,
        retrieved_ids=json.dumps([chunk.chunk_id for chunk in chunks]),
        hit=scores.hit if scores else None,
        recall=scores.recall if scores else None,
        precision=scores.precision if scores else None,
        rr=scores.reciprocal_rank if scores else None,
        ndcg=scores.ndcg if scores else None,
        retrieval_ms=retrieval.retrieval_ms,
    )


def failed_result(question: GoldenQuestion, run_id: str, error: Exception) -> Result:
    """Build the stored result of a question whose pipeline call failed: no scores."""
    return Result(
        run_id=run_id,
        question_id=question.id,
        question_type=question.type,
        error=f"{type(error).__name__}: {error}",
    )


def new_run_id(now: datetime) -> str:
    """Return a sortable, unique run id such as ``run-20261220-143012-3f9a``."""
    return f"run-{now:%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}"


def git_sha(cwd: Path | None = None) -> str | None:
    """Return the current commit, suffixed ``-dirty`` with uncommitted changes, or ``None``."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return f"{sha}-dirty" if status else sha


def run_eval(
    pipeline: Pipeline,
    config: PipelineConfig,
    questions: Sequence[GoldenQuestion],
    store: RunStore,
    *,
    dataset_path: Path,
    dataset_hash: str,
    corpus_hash: str,
    workers: int = DEFAULT_WORKERS,
    commit: str | None = None,
    progress: Callable[[int, int], None] | None = None,
    retrieval_only: bool = False,
) -> RunSummary:
    """Answer every question with ``pipeline``, score retrieval and store the run.

    With ``retrieval_only`` the pipeline only retrieves: no answers are generated, so the
    run takes seconds, cannot be judged, and is stored with ``mode="retrieval"``.

    Args:
        pipeline: The pipeline under test.
        config: Its config, stored with the run; ``top_k`` is the retrieval cut-off.
        questions: Golden-set questions.
        store: Where the run and its results are written.
        dataset_path: Golden-set file, recorded with the run.
        dataset_hash: SHA-256 of that file.
        corpus_hash: Hash of the corpus the pipeline indexed.
        workers: Questions answered at the same time.
        commit: Git commit to record; see `git_sha`.
        progress: Called with (done, total) after each question.
        retrieval_only: Retrieve and score chunks without generating answers.

    Returns:
        The stored run and its mean scores.

    Raises:
        ValueError: If ``questions`` is empty, ids repeat, ``workers`` is below 1, or
            ``retrieval_only`` is set for a pipeline that cannot retrieve on its own.
    """
    if not questions:
        raise ValueError("no questions to run")
    if len({q.id for q in questions}) != len(questions):
        raise ValueError("question ids must be unique")
    if workers < 1:
        msg = f"workers must be at least 1, got {workers}"
        raise ValueError(msg)
    if retrieval_only and not isinstance(pipeline, RetrievingPipeline):
        raise ValueError("this pipeline cannot run retrieval on its own")
    created = datetime.now(UTC)
    run = Run(
        id=new_run_id(created),
        created_at=created,
        git_sha=commit,
        config_name=config.name,
        config_hash=config.config_hash(),
        config_json=config.model_dump_json(),
        dataset_path=str(dataset_path),
        dataset_hash=dataset_hash,
        corpus_hash=corpus_hash,
        k=config.top_k,
        n_questions=len(questions),
        mode="retrieval" if retrieval_only else None,
    )
    store.add_run(run)

    def evaluate(question: GoldenQuestion) -> Result:
        if retrieval_only:
            assert isinstance(pipeline, RetrievingPipeline)
            retrieval = pipeline.retrieve(question.question)
            return score_retrieval_only(question, retrieval, run.id, config.top_k)
        return score_answer(question, pipeline.answer(question.question), run.id, config.top_k)

    results: list[Result] = []
    pending: list[Result] = []
    try:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ragjury-run") as pool:
            futures: dict[Future[Result], GoldenQuestion] = {
                pool.submit(evaluate, question): question for question in questions
            }
            try:
                for future in as_completed(futures):
                    question = futures[future]
                    try:
                        result = future.result()
                    except RAGJuryError as error:
                        result = failed_result(question, run.id, error)
                    results.append(result)
                    pending.append(result)
                    if len(pending) >= WRITE_BATCH:
                        store.add_results(pending)
                        pending = []
                    if progress is not None:
                        progress(len(results), len(questions))
            except BaseException:
                pool.shutdown(wait=False, cancel_futures=True)
                raise
        store.add_results(pending)
    except BaseException as error:
        store.add_results(pending)
        store.finish_run(run.id, "failed", _elapsed(created), f"{error!r}")
        raise
    errors = sum(1 for result in results if result.error)
    finished = store.finish_run(run.id, "partial" if errors else "completed", _elapsed(created))
    return summarize(finished, questions, results, errors)


def _elapsed(since: datetime) -> float:
    # Wall-clock time: on macOS the monotonic clock stops while the machine sleeps, and a
    # long local run often spans a sleep, which would make the stored duration far too short.
    return (datetime.now(UTC) - since).total_seconds()


def summarize(
    run: Run, questions: Sequence[GoldenQuestion], results: Sequence[Result], errors: int
) -> RunSummary:
    """Average the retrieval scores and count refusals of a run's results."""
    answerable = {q.id: q.answerable for q in questions}
    scored = [
        RetrievalScores(
            k=run.k,
            hit=r.hit,
            recall=r.recall or 0.0,
            precision=r.precision or 0.0,
            reciprocal_rank=r.rr or 0.0,
            ndcg=r.ndcg or 0.0,
        )
        for r in results
        if r.hit is not None
    ]
    refusals = {True: 0, False: 0}
    for r in results:
        if r.refused:
            refusals[answerable[r.question_id]] += 1
    return RunSummary(
        run=run,
        retrieval=mean_scores(scored) if scored else None,
        scored=len(scored),
        refusals=refusals,
        errors=errors,
    )


@dataclass(frozen=True)
class JudgeSummary:
    """Mean judge scores of a run.

    Attributes:
        run: The judged run.
        judged: Results judged (pipeline failures are skipped).
        faithfulness: Mean supported-claim share over answers with a faithfulness score.
        relevance: Mean relevance (1-3).
        correctness: Pass rate over answerable questions with a verdict.
        refusal_accuracy: Share of should-decline questions handled correctly.
        false_refusals: Answerable questions that were declined.
        judge_errors: Verdicts the judge could not reach; their scores are empty.
        retried: Verdicts that needed more than one judge call.
    """

    run: Run
    judged: int
    faithfulness: float | None
    relevance: float | None
    correctness: float | None
    refusal_accuracy: float | None
    false_refusals: int
    judge_errors: int
    retried: int


def judge_result(
    judge: LLMJudge,
    question: GoldenQuestion,
    result: Result,
    chunk_texts: Mapping[str, str],
) -> JudgedRow:
    """Judge one stored result against the chunk texts it was given."""
    ids = json.loads(result.retrieved_ids)
    missing = [chunk_id for chunk_id in ids if chunk_id not in chunk_texts]
    if missing:
        msg = f"retrieved chunks not in the corpus: {', '.join(missing[:3])}"
        raise JudgeError(msg)
    judged = judge_answer(
        judge,
        question,
        result.answer or "",
        bool(result.refused),
        [f"[{chunk_id}]\n{chunk_texts[chunk_id]}" for chunk_id in ids],
    )
    result_id = _stored_id(result)
    rows = [
        Judgment(
            result_id=result_id,
            metric=j.metric,
            score=j.score,
            verdict=j.verdict,
            reasoning=j.reasoning,
            details=judgment_details(j),
            judge_model=j.judge_model,
            prompt_version=j.prompt_version,
            attempts=j.attempts,
            latency_ms=j.latency_ms,
            cached=j.cached,
            error=j.error,
        )
        for j in judged.judgments
    ]
    return JudgedRow(
        result_id=result_id,
        faithfulness=judged.faithfulness,
        relevance=judged.relevance,
        correctness=judged.correctness,
        refusal_correct=judged.refusal_correct,
        judgments=rows,
    )


def judge_run(
    store: RunStore,
    run_id: str,
    judge: LLMJudge,
    questions: Sequence[GoldenQuestion],
    chunk_texts: Mapping[str, str],
    *,
    workers: int = DEFAULT_WORKERS,
    progress: Callable[[int, int], None] | None = None,
) -> JudgeSummary:
    """Judge every answered result of a stored run and store the verdicts.

    Earlier judgments of the run are replaced. Results whose pipeline call failed have no
    answer and are skipped.

    Args:
        store: The run store.
        run_id: Run to judge.
        judge: The LLM judge.
        questions: The run's golden questions (reference answers and types).
        chunk_texts: Chunk id to text, for the passages each answer was given.
        workers: Results judged at the same time.
        progress: Called with (done, total) after each result.

    Raises:
        KeyError: If the run does not exist.
        ValueError: If ``workers`` is below 1 or a result's question is missing.
    """
    if workers < 1:
        msg = f"workers must be at least 1, got {workers}"
        raise ValueError(msg)
    run = store.get_run(run_id)
    if run is None:
        raise KeyError(run_id)
    if run.mode == "retrieval":
        msg = f"run {run_id} is retrieval-only: it has no answers to judge"
        raise ValueError(msg)
    by_id = {question.id: question for question in questions}
    results = [result for result in store.results(run_id) if result.error is None]
    unknown = sorted({r.question_id for r in results} - by_id.keys())
    if unknown:
        msg = f"questions not in the golden set: {', '.join(unknown[:5])}"
        raise ValueError(msg)
    store.start_judging(run_id, judge.model)
    rows: list[JudgedRow] = []
    pending: list[JudgedRow] = []
    try:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ragjury-judge") as pool:
            futures = {
                pool.submit(judge_result, judge, by_id[r.question_id], r, chunk_texts): r
                for r in results
            }
            try:
                for future in as_completed(futures):
                    try:
                        row = future.result()
                    except RAGJuryError as error:
                        row = _unjudged(futures[future], judge.model, error)
                    rows.append(row)
                    pending.append(row)
                    if len(pending) >= WRITE_BATCH:
                        store.save_judged(pending)
                        pending = []
                    if progress is not None:
                        progress(len(rows), len(results))
            except BaseException:
                pool.shutdown(wait=False, cancel_futures=True)
                raise
    finally:
        store.save_judged(pending)
    return summarize_judgments(run, by_id, results, rows)


def _unjudged(result: Result, judge_model: str, error: Exception) -> JudgedRow:
    result_id = _stored_id(result)
    failure = Judgment(
        result_id=result_id,
        metric="all",
        judge_model=judge_model,
        prompt_version=RULE,
        error=f"{type(error).__name__}: {error}",
    )
    return JudgedRow(result_id, None, None, None, None, [failure])


def _stored_id(result: Result) -> int:
    if result.id is None:
        msg = f"result {result.question_id} has not been stored"
        raise ValueError(msg)
    return result.id


def summarize_judgments(
    run: Run,
    questions: Mapping[str, GoldenQuestion],
    results: Sequence[Result],
    rows: Sequence[JudgedRow],
) -> JudgeSummary:
    """Average a run's judge scores (a pure function)."""
    by_result = {result.id: result for result in results}
    faith = [row.faithfulness for row in rows if row.faithfulness is not None]
    relevance = [row.relevance for row in rows if row.relevance is not None]
    verdicts = [
        row.correctness
        for row in rows
        if row.correctness is not None
        and questions[by_result[row.result_id].question_id].answerable
    ]
    refusals = [row.refusal_correct for row in rows if row.refusal_correct is not None]
    judgments = [judgment for row in rows for judgment in row.judgments]
    return JudgeSummary(
        run=run,
        judged=len(rows),
        faithfulness=sum(faith) / len(faith) if faith else None,
        relevance=sum(relevance) / len(relevance) if relevance else None,
        correctness=verdicts.count("pass") / len(verdicts) if verdicts else None,
        refusal_accuracy=refusal_accuracy(refusals) if refusals else None,
        false_refusals=sum(
            1 for result in results if result.refused and questions[result.question_id].answerable
        ),
        judge_errors=sum(1 for judgment in judgments if judgment.error is not None),
        retried=sum(1 for judgment in judgments if judgment.attempts > 1),
    )
