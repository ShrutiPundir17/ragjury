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
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from ragjury.config import PipelineConfig
from ragjury.datagen.schema import GoldenQuestion
from ragjury.exceptions import RAGJuryError
from ragjury.metrics.retrieval import RetrievalScores, mean_scores, score_retrieval
from ragjury.pipeline.base import Answer, Pipeline
from ragjury.store.db import RunStore
from ragjury.store.models import Result, Run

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
) -> RunSummary:
    """Answer every question with ``pipeline``, score retrieval and store the run.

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

    Returns:
        The stored run and its mean scores.

    Raises:
        ValueError: If ``questions`` is empty, ids repeat or ``workers`` is below 1.
    """
    if not questions:
        raise ValueError("no questions to run")
    if len({q.id for q in questions}) != len(questions):
        raise ValueError("question ids must be unique")
    if workers < 1:
        msg = f"workers must be at least 1, got {workers}"
        raise ValueError(msg)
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
    )
    store.add_run(run)
    results: list[Result] = []
    pending: list[Result] = []
    try:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ragjury-run") as pool:
            futures: dict[Future[Answer], GoldenQuestion] = {
                pool.submit(pipeline.answer, question.question): question for question in questions
            }
            try:
                for future in as_completed(futures):
                    question = futures[future]
                    try:
                        result = score_answer(question, future.result(), run.id, config.top_k)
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
