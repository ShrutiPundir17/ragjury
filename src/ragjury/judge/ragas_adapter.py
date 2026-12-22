"""Cross-check the judge with RAGAS: faithfulness and context recall on the same local model.

RAGAS is an optional extra (``pip install 'ragjury[ragas]'``) and is imported only when a
cross-check starts, so the core package works without it. It reaches the model through
Ollama's OpenAI-compatible endpoint, so no API key or paid service is involved, and its
usage telemetry is switched off before it is imported.

What is compared:

* **Faithfulness**: RAGAS's supported-statement share against the judge's faithfulness, on
  answerable questions the pipeline answered.
* **Context recall**: RAGAS's share of reference-answer statements found in the retrieved
  chunks against RAGJury's span-overlap Recall@k, on every answerable question.

A score RAGAS cannot produce (an exception, a timeout, or NaN when it finds no statements)
is stored as an error with no score, never as 0.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import os
import time
from collections.abc import Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from ragjury.exceptions import ConfigError
from ragjury.metrics.agreement import mean_absolute_difference, pearson, share_within, spearman
from ragjury.store.models import CrossCheck

if TYPE_CHECKING:
    from ragjury.datagen.schema import GoldenQuestion
    from ragjury.store.db import RunStore
    from ragjury.store.models import Result

RAGAS_METRICS = ("faithfulness", "context_recall")
DEFAULT_OLLAMA_OPENAI_URL = "http://localhost:11434/v1"
DEFAULT_TIMEOUT_S = 600.0
AGREEMENT_TOLERANCE = 0.2
"""Two scores 'agree' when they differ by at most this much."""
_SAVE_EVERY = 10
_TOP_DISAGREEMENTS = 5


class RagasScorer(Protocol):
    """Scores one answer the way RAGAS does; the real one calls RAGAS, tests use a fake."""

    tool: str
    model: str

    async def faithfulness(self, question: str, answer: str, contexts: Sequence[str]) -> float:
        """Return the share of the answer's statements the contexts support."""
        ...

    async def context_recall(self, question: str, contexts: Sequence[str], reference: str) -> float:
        """Return the share of the reference answer's statements found in the contexts."""
        ...

    async def aclose(self) -> None:
        """Release the HTTP client."""
        ...


class OllamaRagasScorer:
    """RAGAS metrics on a local Ollama model, at temperature 0 with a fixed seed.

    Args:
        model: Ollama model; use the judge's model so the two are comparable.
        base_url: Ollama's OpenAI-compatible endpoint.
        cache_dir: Folder for RAGAS's disk cache of model replies; ``None`` disables it.
        seed: Sampling seed sent with every call.

    Raises:
        ConfigError: If the ``ragas`` extra is not installed.
    """

    def __init__(
        self,
        model: str,
        *,
        base_url: str = DEFAULT_OLLAMA_OPENAI_URL,
        cache_dir: Path | None = None,
        seed: int = 0,
    ) -> None:
        # RAGAS reads this once, on first use; set before the import so nothing is sent.
        os.environ["RAGAS_DO_NOT_TRACK"] = "true"
        try:
            import ragas
            from openai import AsyncOpenAI
            from ragas.cache import DiskCacheBackend
            from ragas.llms import llm_factory
            from ragas.metrics.collections import ContextRecall, Faithfulness
        except ImportError as error:
            msg = "the RAGAS cross-check needs the ragas extra: pip install 'ragjury[ragas]'"
            raise ConfigError(msg) from error
        self.tool = f"ragas {ragas.__version__}"
        self.model = model
        # Ollama ignores the key, but the OpenAI client refuses to start without one.
        self._client = AsyncOpenAI(base_url=base_url, api_key="ollama")
        cache = DiskCacheBackend(cache_dir=str(cache_dir)) if cache_dir is not None else None
        llm = llm_factory(
            model, client=self._client, cache=cache, temperature=0, max_tokens=1024, seed=seed
        )
        self._faithfulness = Faithfulness(llm=llm)
        self._context_recall = ContextRecall(llm=llm)

    async def faithfulness(self, question: str, answer: str, contexts: Sequence[str]) -> float:
        """Return RAGAS faithfulness; NaN when RAGAS finds no statements."""
        result = await self._faithfulness.ascore(
            user_input=question, response=answer, retrieved_contexts=list(contexts)
        )
        return float(result.value)

    async def context_recall(self, question: str, contexts: Sequence[str], reference: str) -> float:
        """Return RAGAS context recall; NaN when RAGAS finds no statements."""
        result = await self._context_recall.ascore(
            user_input=question, retrieved_contexts=list(contexts), reference=reference
        )
        return float(result.value)

    async def aclose(self) -> None:
        """Close the OpenAI client's connections."""
        await self._client.close()


@dataclass(frozen=True, slots=True)
class MetricComparison:
    """How closely RAGAS agrees with RAGJury on one metric.

    Attributes:
        metric: ``faithfulness`` or ``context_recall``.
        ours: What RAGJury's score is: the judge's faithfulness, or span Recall@k.
        n: Results scored by both.
        ours_mean: RAGJury's mean over those results.
        ragas_mean: RAGAS's mean over those results.
        mean_abs_diff: Mean of the absolute differences.
        within_tolerance: Share of results whose scores differ by at most
            `AGREEMENT_TOLERANCE`.
        pearson: Linear correlation; ``None`` when either side is constant.
        spearman: Rank correlation; ``None`` when either side is constant.
        disagreements: The largest differences, as ``(question_id, ours, ragas)``.
    """

    metric: str
    ours: str
    n: int
    ours_mean: float
    ragas_mean: float
    mean_abs_diff: float
    within_tolerance: float
    pearson: float | None
    spearman: float | None
    disagreements: tuple[tuple[str, float, float], ...]


@dataclass(frozen=True, slots=True)
class CrossCheckReport:
    """A run's RAGAS cross-check.

    Attributes:
        run_id: The run.
        tool: RAGAS and its version.
        judge_model: The model RAGAS called.
        scored: Scores RAGAS produced.
        errors: Scores RAGAS could not produce; stored with no score.
        comparisons: One per metric that has scores on both sides.
    """

    run_id: str
    tool: str
    judge_model: str
    scored: int
    errors: int
    comparisons: tuple[MetricComparison, ...]


Progress = Callable[[int, int], None]


def cross_check_run(
    store: RunStore,
    run_id: str,
    scorer: RagasScorer,
    questions: Sequence[GoldenQuestion],
    chunk_texts: Mapping[str, str],
    *,
    workers: int = 4,
    progress: Progress | None = None,
) -> CrossCheckReport:
    """Score a stored run with RAGAS, store the scores and compare them with RAGJury's.

    Earlier cross-check scores of the run are replaced. Scores are saved every few results,
    so an interrupted cross-check keeps what it finished.

    Raises:
        KeyError: If the run does not exist.
        ValueError: If ``workers`` is below 1, or a result's question is not in ``questions``.
    """
    if workers < 1:
        raise ValueError("workers must be at least 1")
    if store.get_run(run_id) is None:
        raise KeyError(run_id)
    by_id = {q.id: q for q in questions}
    results = store.results(run_id)
    unknown = sorted({r.question_id for r in results} - by_id.keys())
    if unknown:
        msg = f"results for questions not in the golden set: {', '.join(unknown[:3])}"
        raise ValueError(msg)
    jobs = [
        (result, metric)
        for result in results
        for metric in _metrics_for(result, by_id[result.question_id])
    ]
    store.start_crosscheck(run_id)
    pending: list[CrossCheck] = []
    # One loop for scoring and cleanup. Saving and closing happen here, outside the
    # coroutine: when Ctrl+C or another BaseException escapes a task, the coroutine's own
    # `finally` would only run later, during garbage collection.
    with asyncio.Runner() as runner:
        try:
            runner.run(
                _score_all(store, scorer, jobs, by_id, chunk_texts, workers, progress, pending)
            )
        finally:
            if pending:
                store.save_crosschecks(pending)
            with contextlib.suppress(Exception):
                runner.run(scorer.aclose())
    return summarize_crosscheck(store, run_id)


def _metrics_for(result: Result, question: GoldenQuestion) -> tuple[str, ...]:
    """Return the metrics RAGAS can score for one result."""
    if result.error is not None or not question.answerable:
        return ()
    if result.refused or not result.answer:
        return ("context_recall",)
    return RAGAS_METRICS


async def _score_all(
    store: RunStore,
    scorer: RagasScorer,
    jobs: Sequence[tuple[Result, str]],
    questions: Mapping[str, GoldenQuestion],
    chunk_texts: Mapping[str, str],
    workers: int,
    progress: Progress | None,
    pending: list[CrossCheck],
) -> None:
    """Score every job, saving every few rows; unsaved rows stay in ``pending``."""
    limit = asyncio.Semaphore(workers)
    done = 0

    async def score(result: Result, metric: str) -> CrossCheck:
        async with limit:
            return await _score_one(scorer, result, metric, questions, chunk_texts)

    tasks: list[asyncio.Task[CrossCheck]] = []
    try:
        tasks = [asyncio.create_task(score(result, metric)) for result, metric in jobs]
        for finished in asyncio.as_completed(tasks):
            pending.append(await finished)
            done += 1
            if progress is not None:
                progress(done, len(jobs))
            if len(pending) >= _SAVE_EVERY:
                store.save_crosschecks(pending)
                pending.clear()
    finally:
        for task in tasks:
            task.cancel()


async def _score_one(
    scorer: RagasScorer,
    result: Result,
    metric: str,
    questions: Mapping[str, GoldenQuestion],
    chunk_texts: Mapping[str, str],
) -> CrossCheck:
    question = questions[result.question_id]
    result_id = result.id
    if result_id is None:  # pragma: no cover - stored results always have an id
        msg = f"result for {result.question_id} has no id"
        raise ValueError(msg)
    row = CrossCheck(result_id=result_id, metric=metric, tool=scorer.tool, judge_model=scorer.model)
    ids: list[str] = json.loads(result.retrieved_ids)
    missing = [chunk_id for chunk_id in ids if chunk_id not in chunk_texts]
    if not ids or missing:
        row.error = (
            f"retrieved chunks not in the corpus: {', '.join(missing[:3])}"
            if missing
            else "no retrieved chunks"
        )
        return row
    contexts = [chunk_texts[chunk_id] for chunk_id in ids]
    call: Coroutine[Any, Any, float] = (
        scorer.faithfulness(question.question, result.answer or "", contexts)
        if metric == "faithfulness"
        else scorer.context_recall(question.question, contexts, question.expected_answer)
    )
    start = time.perf_counter()
    try:
        value = await asyncio.wait_for(call, timeout=DEFAULT_TIMEOUT_S)
    except TimeoutError:
        row.error = f"RAGAS gave no score within {DEFAULT_TIMEOUT_S:.0f} s"
    except Exception as error:
        row.error = f"{type(error).__name__}: {error}"[:500]
    else:
        if math.isfinite(value) and 0.0 <= value <= 1.0:
            row.score = value
        else:
            row.error = f"RAGAS returned no usable score ({value})"
    row.latency_ms = (time.perf_counter() - start) * 1000
    return row


def summarize_crosscheck(store: RunStore, run_id: str) -> CrossCheckReport:
    """Compare a run's stored RAGAS scores with RAGJury's own.

    Raises:
        KeyError: If the run does not exist.
    """
    run = store.get_run(run_id)
    if run is None:
        raise KeyError(run_id)
    results = {r.id: r for r in store.results(run_id)}
    rows = store.crosschecks(run_id)
    comparisons = []
    for metric in RAGAS_METRICS:
        pairs = []
        for row in rows:
            result = results[row.result_id]
            ours = result.faithfulness if metric == "faithfulness" else result.recall
            if row.metric == metric and row.score is not None and ours is not None:
                pairs.append((result.question_id, ours, row.score))
        if pairs:
            comparisons.append(_compare(metric, pairs))
    first = rows[0] if rows else None
    return CrossCheckReport(
        run_id=run_id,
        tool=first.tool if first else "",
        judge_model=first.judge_model if first else "",
        scored=sum(row.score is not None for row in rows),
        errors=sum(row.error is not None for row in rows),
        comparisons=tuple(comparisons),
    )


def _compare(metric: str, pairs: Sequence[tuple[str, float, float]]) -> MetricComparison:
    ours = [p[1] for p in pairs]
    theirs = [p[2] for p in pairs]
    worst = sorted(pairs, key=lambda p: (-abs(p[1] - p[2]), p[0]))
    return MetricComparison(
        metric=metric,
        ours="judge faithfulness" if metric == "faithfulness" else "span Recall@k",
        n=len(pairs),
        ours_mean=sum(ours) / len(ours),
        ragas_mean=sum(theirs) / len(theirs),
        mean_abs_diff=mean_absolute_difference(ours, theirs),
        within_tolerance=share_within(ours, theirs, AGREEMENT_TOLERANCE),
        pearson=pearson(ours, theirs),
        spearman=spearman(ours, theirs),
        disagreements=tuple(p for p in worst[:_TOP_DISAGREEMENTS] if p[1] != p[2]),
    )
