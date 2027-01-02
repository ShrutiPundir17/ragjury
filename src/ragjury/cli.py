"""Command-line interface: the `ragjury` command."""

import dataclasses
import json
import os
import random
import subprocess
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, NoReturn

import typer

from ragjury import __version__
from ragjury.analysis.bias import BiasReport, bias_tests
from ragjury.analysis.calibration import (
    DEFAULT_FAITHFULNESS_CUTOFF,
    DEFAULT_REPORTS_DIR,
    CalibrationReport,
    SplitChoice,
    calibrate,
    in_split,
    judge_items,
)
from ragjury.analysis.cost import DEFAULT_PRICES
from ragjury.config import PipelineConfig, load_config
from ragjury.corpus import fetch_corpus, load_source
from ragjury.datagen.generate import (
    QuestionGenerator,
    load_datagen_config,
    rejection_summary,
    write_rejections,
)
from ragjury.datagen.labels import (
    DEFAULT_LABELS_DIR,
    DEFAULT_SEED,
    DEFAULT_SET_SIZE,
    DEFAULT_TUNING_COUNT,
    DEFAULT_WEAK_COUNT,
    LabelLog,
    LabelPaths,
    candidates_from_run,
    read_items,
    sample_calibration_set,
    write_items,
)
from ragjury.datagen.review import DEFAULT_CORPUS_DIR, DEFAULT_DATA_DIR, GOLDEN_TARGETS
from ragjury.datagen.schema import (
    QUESTION_TYPES,
    GoldenQuestion,
    read_questions,
    write_questions,
)
from ragjury.datagen.smoke import DEFAULT_SMOKE_SEED, DEFAULT_SMOKE_SIZE, smoke_subset
from ragjury.datagen.validate import file_sha256, validate_golden_set
from ragjury.env import load_dotenv
from ragjury.exceptions import CorpusError, DatasetError, RAGJuryError
from ragjury.gate.check import check_gate, render_markdown
from ragjury.gate.config import DEFAULT_GATE_CONFIG, load_gate_config
from ragjury.gate.snapshot import read_snapshot, snapshot_from_store, write_snapshot
from ragjury.judge.judge import (
    DEFAULT_JUDGE_MODEL,
    DEFAULT_PROMPT_VERSIONS,
    JUDGE_METRICS,
    LLMJudge,
)
from ragjury.judge.ragas_adapter import (
    AGREEMENT_TOLERANCE,
    DEFAULT_OLLAMA_OPENAI_URL,
    CrossCheckReport,
    OllamaRagasScorer,
    cross_check_run,
)
from ragjury.metrics.retrieval import RetrievalScores, mean_scores
from ragjury.pipeline.base import (
    DEFAULT_CACHE_DIR,
    build_chunks,
    build_pipeline,
    pipeline_chunks,
    stored_run_chunks,
)
from ragjury.pipeline.embedders import ModelTokenizer, make_embedder
from ragjury.pipeline.loaders import corpus_hash, load_corpus
from ragjury.pipeline.retrievers import BM25Retriever, DenseRetriever
from ragjury.providers import LLMCache, LLMClient
from ragjury.runner import (
    DEFAULT_WORKERS,
    JudgeSummary,
    RunSummary,
    git_sha,
    judge_run,
    run_eval,
)
from ragjury.store.db import DEFAULT_DB_PATH, RunStore
from ragjury.store.models import Run
from ragjury.sweep import load_sweep
from ragjury.training.data import (
    PROMPT_VERSION,
    QUESTIONS_PER_CHUNK,
    TrainingDataBuilder,
    gold_chunk_ids,
    read_pairs,
    training_chunks,
    write_pairs,
)
from ragjury.training.trainers import (
    EMBEDDER_BASE,
    RERANKER_BASE,
    TrainSettings,
    train_embedder,
    train_reranker,
)

app = typer.Typer(
    name="ragjury",
    help="Evaluate any RAG pipeline and gate releases on its quality.",
    no_args_is_help=True,
    add_completion=False,
)


def _print_version(value: bool) -> None:
    if value:
        typer.echo(f"ragjury {__version__}")
        raise typer.Exit


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            callback=_print_version,
            is_eager=True,
            help="Show the version and exit.",
        ),
    ] = False,
) -> None:
    """Evaluate any RAG pipeline and gate releases on its quality."""


def _fail(error: Exception) -> NoReturn:
    typer.secho(f"Error: {error}", fg=typer.colors.RED, err=True)
    raise typer.Exit(1)


def _progress(message: str) -> None:
    typer.secho(message, fg=typer.colors.BRIGHT_BLACK, err=True)


@app.command()
def ask(
    question: Annotated[str, typer.Argument(help="The question to answer.")],
    config_path: Annotated[
        Path, typer.Option("--config", "-c", help="Pipeline config YAML.")
    ] = Path("configs/pipelines/baseline.yaml"),
    corpus: Annotated[Path, typer.Option("--corpus", help="Folder of Markdown documents.")] = Path(
        "data/corpus/fastapi"
    ),
    cache_dir: Annotated[
        Path, typer.Option("--cache-dir", help="Embedding cache and vector index folder.")
    ] = DEFAULT_CACHE_DIR,
    show_context: Annotated[
        bool, typer.Option("--show-context", help="Print the retrieved chunk texts too.")
    ] = False,
) -> None:
    """Answer a question with the RAG pipeline and show its sources."""
    load_dotenv()
    if not corpus.is_dir():
        _fail(CorpusError(f"corpus folder {corpus} not found; run `make corpus` first"))
    try:
        config = load_config(config_path)
        with LLMClient(cache=LLMCache(cache_dir / "llm.sqlite")) as client:
            pipeline = build_pipeline(
                config, corpus, client, cache_dir=cache_dir, progress=_progress
            )
            _progress(f"Asking {config.generator_model}")
            answer = pipeline.answer(question)
    except (RAGJuryError, ValueError) as error:
        _fail(error)

    typer.echo(f"\n{answer.text}\n")
    typer.secho("Sources", bold=True)
    for hit in answer.contexts:
        cited = hit.chunk.chunk_id in answer.citations
        marker = typer.style("cited", fg=typer.colors.GREEN) if cited else "     "
        heading = " > ".join(hit.chunk.heading_path)
        typer.echo(f"  {hit.rank}. {marker} {hit.chunk.chunk_id}  {heading}  ({hit.score:.3f})")
        if show_context:
            typer.secho("     " + hit.chunk.text.strip().replace("\n", "\n     "), dim=True)
    for chunk_id in answer.invalid_citations:
        typer.secho(f"  !  made-up citation: {chunk_id}", fg=typer.colors.YELLOW)
    usage = answer.usage
    typer.secho(
        f"\nRetrieval {answer.retrieval_ms:,.0f} ms · generation {answer.generation_ms:,.0f} ms"
        f" · {usage.prompt_tokens:,} + {usage.completion_tokens:,} tokens"
        f"{' (cached)' if usage.cached else ''} · {config.generator_model}",
        dim=True,
    )


@app.command()
def run(
    config_path: Annotated[
        Path, typer.Option("--config", "-c", help="Pipeline config YAML.")
    ] = Path("configs/pipelines/baseline.yaml"),
    golden: Annotated[
        Path, typer.Option("--golden", help="Golden-set file, e.g. golden_smoke.jsonl.")
    ] = DEFAULT_DATA_DIR / "golden_set.jsonl",
    corpus: Annotated[Path, typer.Option("--corpus", help="Folder of Markdown documents.")] = (
        DEFAULT_CORPUS_DIR
    ),
    db: Annotated[Path, typer.Option("--db", help="Run store (SQLite).")] = DEFAULT_DB_PATH,
    workers: Annotated[
        int, typer.Option("--workers", help="Questions answered at the same time.")
    ] = DEFAULT_WORKERS,
    cache_dir: Annotated[
        Path, typer.Option("--cache-dir", help="LLM and embedding cache folder.")
    ] = DEFAULT_CACHE_DIR,
    judge: Annotated[
        bool, typer.Option("--judge/--no-judge", help="Score the answers with the LLM judge.")
    ] = False,
    judge_model: Annotated[
        str,
        typer.Option("--judge-model", help="Judge model; use a different one from the generator."),
    ] = DEFAULT_JUDGE_MODEL,
    retrieval_only: Annotated[
        bool,
        typer.Option(
            "--retrieval-only",
            help="Only retrieve and score chunks: no answers, no LLM calls, seconds per run.",
        ),
    ] = False,
) -> None:
    """Run a pipeline config over the golden set and store the run and its results."""
    load_dotenv()
    if retrieval_only and judge:
        _fail(ValueError("--retrieval-only runs have no answers to judge; drop --judge"))
    if not corpus.is_dir():
        _fail(CorpusError(f"corpus folder {corpus} not found; run `make corpus` first"))
    try:
        config = load_config(config_path)
        questions = read_questions(golden)
    except RAGJuryError as error:
        _fail(error)
    summary = _run_config(config, questions, golden, corpus, db, workers, cache_dir, retrieval_only)
    stored = summary.run
    if judge:
        typer.echo("")
        _judge_and_report(db, stored.id, judge_model, corpus, workers, cache_dir)


def _run_config(
    config: PipelineConfig,
    questions: Sequence[GoldenQuestion],
    golden: Path,
    corpus: Path,
    db: Path,
    workers: int,
    cache_dir: Path,
    retrieval_only: bool,
) -> RunSummary:
    """Build the pipeline, run it over ``questions``, store the run and print its summary."""
    store = RunStore(db)
    try:
        documents = load_corpus(corpus)
        with LLMClient(cache=LLMCache(cache_dir / "llm.sqlite")) as client:
            pipeline = build_pipeline(
                config, corpus, client, cache_dir=cache_dir, progress=_progress
            )
            what = "Retrieving for" if retrieval_only else "Running"
            _progress(f"{what} {len(questions)} questions with {workers} workers")
            summary = run_eval(
                pipeline,
                config,
                questions,
                store,
                dataset_path=golden,
                dataset_hash=file_sha256(golden),
                corpus_hash=corpus_hash(documents),
                workers=workers,
                commit=git_sha(),
                progress=_count_retrieved if retrieval_only else _count,
                retrieval_only=retrieval_only,
            )
    except (RAGJuryError, ValueError) as error:
        _fail(error)
    finally:
        store.close()
    _print_run_summary(summary, config, questions, db, retrieval_only)
    return summary


def _print_run_summary(
    summary: RunSummary,
    config: PipelineConfig,
    questions: Sequence[GoldenQuestion],
    db: Path,
    retrieval_only: bool,
) -> None:
    stored = summary.run
    typer.echo("")
    typer.secho(f"Run {stored.id}: {stored.status}", bold=True)
    typer.echo(
        f"  {config.name} · config {stored.config_hash[:12]} · golden set"
        f" {stored.dataset_hash[:12]} · {stored.duration_s or 0:,.0f} s"
    )
    if summary.retrieval is not None:
        m = summary.retrieval
        typer.echo(
            f"  Retrieval@{m.k} over {summary.scored} questions: hit {m.hit:.3f} · recall"
            f" {m.recall:.3f} · precision {m.precision:.3f} · MRR {m.reciprocal_rank:.3f}"
            f" · nDCG {m.ndcg:.3f}"
        )
    unanswerable = sum(1 for q in questions if not q.answerable)
    if retrieval_only:
        typer.echo("  Retrieval only: no answers were generated, so it cannot be judged")
    else:
        typer.echo(
            f"  Refused {summary.refusals[False]} of {unanswerable} questions that should be"
            f" declined, and {summary.refusals[True]} that the docs answer"
        )
    if summary.errors:
        typer.secho(
            f"  {summary.errors} question(s) failed; their errors are stored with the run.",
            fg=typer.colors.YELLOW,
        )
    typer.echo(f"  Stored in {db}")


@app.command("sweep")
def sweep_command(
    sweep_path: Annotated[Path, typer.Argument(help="Sweep file, e.g. configs/sweeps/x.yaml.")],
    golden: Annotated[
        Path, typer.Option("--golden", help="Golden-set file, e.g. golden_smoke.jsonl.")
    ] = DEFAULT_DATA_DIR / "golden_set.jsonl",
    corpus: Annotated[Path, typer.Option("--corpus", help="Folder of Markdown documents.")] = (
        DEFAULT_CORPUS_DIR
    ),
    db: Annotated[Path, typer.Option("--db", help="Run store (SQLite).")] = DEFAULT_DB_PATH,
    workers: Annotated[
        int, typer.Option("--workers", help="Questions answered at the same time.")
    ] = DEFAULT_WORKERS,
    cache_dir: Annotated[
        Path, typer.Option("--cache-dir", help="LLM and embedding cache folder.")
    ] = DEFAULT_CACHE_DIR,
    retrieval_only: Annotated[
        bool,
        typer.Option("--retrieval-only", help="Only retrieve and score chunks; no answers."),
    ] = False,
    judge: Annotated[
        bool, typer.Option("--judge/--no-judge", help="Judge each run after it finishes.")
    ] = False,
    judge_model: Annotated[
        str,
        typer.Option("--judge-model", help="Judge model; use a different one from the generator."),
    ] = DEFAULT_JUDGE_MODEL,
    rerun: Annotated[
        bool,
        typer.Option("--rerun", help="Run every config, even ones this sweep already completed."),
    ] = False,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="List the configs and exit without running.")
    ] = False,
) -> None:
    """Run every config a sweep file describes, one after another, and compare them.

    A config already completed on the same golden set in the same mode is skipped, so an
    interrupted sweep resumes where it stopped (``--rerun`` runs everything again).
    """
    load_dotenv()
    if retrieval_only and judge:
        _fail(ValueError("--retrieval-only runs have no answers to judge; drop --judge"))
    try:
        sweep = load_sweep(sweep_path)
        questions = read_questions(golden)
    except RAGJuryError as error:
        _fail(error)
    configs = [sweep.base, *sweep.configs]
    mode = "retrieval" if retrieval_only else None
    done = {} if rerun else _completed_runs(db, file_sha256(golden), mode)
    typer.secho(
        f"Sweep {sweep.spec.name} ({sweep.spec.mode}): {len(configs)} configs, the base first",
        bold=True,
    )
    for config in configs:
        previous = done.get(config.config_hash())
        note = f"  (done: {previous})" if previous else ""
        typer.echo(f"  {config.name}{note}")
    if dry_run:
        return
    if not corpus.is_dir():
        _fail(CorpusError(f"corpus folder {corpus} not found; run `make corpus` first"))
    rows: list[tuple[str, str, RetrievalScores | None]] = []
    for number, config in enumerate(configs, 1):
        typer.echo("")
        typer.secho(f"[{number}/{len(configs)}] {config.name}", bold=True)
        previous = done.get(config.config_hash())
        if previous is not None:
            typer.echo(f"  Already completed as {previous}; skipped")
            rows.append((config.name, previous, _stored_retrieval(db, previous)))
            continue
        try:
            summary = _run_config(
                config, questions, golden, corpus, db, workers, cache_dir, retrieval_only
            )
        except typer.Exit:
            rows.append((config.name, "failed", None))
            continue
        rows.append((config.name, summary.run.id, summary.retrieval))
        if judge:
            typer.echo("")
            _judge_and_report(db, summary.run.id, judge_model, corpus, workers, cache_dir)
    typer.echo("")
    typer.secho(f"Sweep {sweep.spec.name} finished", bold=True)
    for name, run_id, scores in rows:
        if scores is None:
            typer.echo(f"  {name:48} {run_id}")
        else:
            typer.echo(
                f"  {name:48} recall@{scores.k} {scores.recall:.3f} · MRR"
                f" {scores.reciprocal_rank:.3f} · nDCG {scores.ndcg:.3f}  {run_id}"
            )


def _completed_runs(db: Path, dataset_hash: str, mode: str | None) -> dict[str, str]:
    """Newest completed run id by config hash, for one golden set and mode."""
    if not db.exists():
        return {}
    store = RunStore(db)
    try:
        runs = store.list_runs()
    finally:
        store.close()
    done: dict[str, str] = {}
    for run in runs:  # newest first
        if run.status == "completed" and run.dataset_hash == dataset_hash and run.mode == mode:
            done.setdefault(run.config_hash, run.id)
    return done


def _stored_retrieval(db: Path, run_id: str) -> RetrievalScores | None:
    """Mean retrieval scores of a stored run, as `run_eval` summarises them."""
    store = RunStore(db)
    try:
        run = store.get_run(run_id)
        results = store.results(run_id)
    finally:
        store.close()
    if run is None:
        return None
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
    return mean_scores(scored) if scored else None


@app.command("judge")
def judge_command(
    run_id: Annotated[
        str | None, typer.Argument(help="Run to judge; defaults to the newest run.")
    ] = None,
    judge_model: Annotated[
        str,
        typer.Option("--judge-model", help="Judge model; use a different one from the generator."),
    ] = DEFAULT_JUDGE_MODEL,
    corpus: Annotated[Path, typer.Option("--corpus", help="Folder of Markdown documents.")] = (
        DEFAULT_CORPUS_DIR
    ),
    db: Annotated[Path, typer.Option("--db", help="Run store (SQLite).")] = DEFAULT_DB_PATH,
    workers: Annotated[
        int, typer.Option("--workers", help="Answers judged at the same time.")
    ] = DEFAULT_WORKERS,
    cache_dir: Annotated[
        Path, typer.Option("--cache-dir", help="LLM and embedding cache folder.")
    ] = DEFAULT_CACHE_DIR,
) -> None:
    """Score a stored run's answers with the LLM judge (replaces earlier judgments)."""
    if not db.is_file():
        _fail(FileNotFoundError(f"no run store at {db}; run `ragjury run` first"))
    store = RunStore(db)
    try:
        runs = store.list_runs()
    finally:
        store.close()
    if run_id is None and not runs:
        _fail(KeyError("the run store has no runs; run `ragjury run` first"))
    _judge_and_report(db, run_id or runs[0].id, judge_model, corpus, workers, cache_dir)


def _judge_and_report(
    db: Path, run_id: str, judge_model: str, corpus: Path, workers: int, cache_dir: Path
) -> None:
    load_dotenv()
    store = RunStore(db)
    try:
        run = store.get_run(run_id)
        if run is None:
            _fail(KeyError(f"no run {run_id} in {db}"))
        chunk_texts = _run_chunk_texts(run, corpus)
        questions = read_questions(Path(run.dataset_path))
        _progress(f"Judging {run.id} with {judge_model}, {workers} at a time")
        with LLMClient(cache=LLMCache(cache_dir / "llm.sqlite")) as client:
            summary = judge_run(
                store,
                run.id,
                LLMJudge(client, judge_model),
                questions,
                chunk_texts,
                workers=workers,
                progress=_count_judged,
            )
    except (RAGJuryError, ValueError) as error:
        _fail(error)
    finally:
        store.close()
    _print_judge_summary(summary, judge_model)


@app.command("crosscheck")
def crosscheck_command(
    run_id: Annotated[
        str | None, typer.Argument(help="Run to cross-check; defaults to the newest run.")
    ] = None,
    judge_model: Annotated[
        str,
        typer.Option("--judge-model", help="Model RAGAS calls; use the judge's model."),
    ] = DEFAULT_JUDGE_MODEL,
    base_url: Annotated[
        str, typer.Option("--base-url", help="Ollama's OpenAI-compatible endpoint.")
    ] = DEFAULT_OLLAMA_OPENAI_URL,
    corpus: Annotated[Path, typer.Option("--corpus", help="Folder of Markdown documents.")] = (
        DEFAULT_CORPUS_DIR
    ),
    db: Annotated[Path, typer.Option("--db", help="Run store (SQLite).")] = DEFAULT_DB_PATH,
    workers: Annotated[
        int, typer.Option("--workers", help="Scores computed at the same time.")
    ] = DEFAULT_WORKERS,
    cache_dir: Annotated[
        Path, typer.Option("--cache-dir", help="LLM and embedding cache folder.")
    ] = DEFAULT_CACHE_DIR,
) -> None:
    """Cross-check a judged run with RAGAS faithfulness and context recall (needs ragas extra)."""
    if not db.is_file():
        _fail(FileNotFoundError(f"no run store at {db}; run `ragjury run` first"))
    store = RunStore(db)
    try:
        runs = store.list_runs()
        if run_id is None and not runs:
            _fail(KeyError("the run store has no runs; run `ragjury run` first"))
        run = store.get_run(run_id or runs[0].id)
        if run is None:
            _fail(KeyError(f"no run {run_id} in {db}"))
        chunk_texts = _run_chunk_texts(run, corpus)
        questions = read_questions(Path(run.dataset_path))
        scorer = OllamaRagasScorer(judge_model, base_url=base_url, cache_dir=cache_dir / "ragas")
        _progress(f"Cross-checking {run.id} with {scorer.tool} on {judge_model}")
        report = cross_check_run(
            store, run.id, scorer, questions, chunk_texts, workers=workers, progress=_count_scored
        )
    except (RAGJuryError, ValueError) as error:
        _fail(error)
    finally:
        store.close()
    _print_crosscheck(report)


def _print_crosscheck(report: CrossCheckReport) -> None:
    def number(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.3f}"

    typer.echo(f"Cross-checked {report.run_id} with {report.tool} on {report.judge_model}")
    for c in report.comparisons:
        typer.echo(
            f"{c.metric}: RAGAS {c.ragas_mean:.3f} vs {c.ours} {c.ours_mean:.3f} (n={c.n})"
            f" · mean |diff| {c.mean_abs_diff:.3f}"
            f" · within {AGREEMENT_TOLERANCE:g}: {c.within_tolerance:.0%}"
            f" · Pearson {number(c.pearson)} · Spearman {number(c.spearman)}"
        )
        for question_id, ours, ragas in c.disagreements:
            typer.echo(f"  {question_id}: ours {ours:.2f}, RAGAS {ragas:.2f}")
    if not report.comparisons:
        typer.echo("No result has both a RAGAS score and a RAGJury score to compare.")
    if report.errors:
        typer.secho(
            f"{report.errors} RAGAS scores failed; they are stored as errors, not as 0",
            fg=typer.colors.YELLOW,
        )


def _run_chunk_texts(run: Run, corpus: Path) -> dict[str, str]:
    """Rebuild the chunk texts of a stored run, after checking its inputs are unchanged."""
    golden = Path(run.dataset_path)
    if not golden.is_file():
        raise DatasetError(f"golden set {golden} of run {run.id} not found")
    if file_sha256(golden) != run.dataset_hash:
        raise DatasetError(f"{golden} changed since run {run.id}; judge a new run instead")
    chunks = stored_run_chunks(
        run.config_json, run.corpus_hash, corpus, run_name=f"run {run.id}", progress=_progress
    )
    return {c.chunk_id: c.text for c in chunks}


def _print_judge_summary(summary: JudgeSummary, judge_model: str) -> None:
    def show(value: float | None, digits: int = 3) -> str:
        return "n/a" if value is None else f"{value:.{digits}f}"

    typer.secho(f"Judged {summary.run.id} with {judge_model}", bold=True)
    typer.echo(
        f"  Faithfulness {show(summary.faithfulness)} · relevance {show(summary.relevance, 2)}/3"
        f" · correctness pass rate {show(summary.correctness)}"
    )
    typer.echo(
        f"  Refusal accuracy {show(summary.refusal_accuracy)} · false refusals"
        f" {summary.false_refusals}"
    )
    retried = f", {summary.retried} needed a retry" if summary.retried else ""
    typer.echo(f"  {summary.judged} answers judged{retried}")
    if summary.judge_errors:
        typer.secho(
            f"  {summary.judge_errors} verdict(s) could not be reached; they have no score"
            " and are stored as judge errors.",
            fg=typer.colors.YELLOW,
        )


def _count_judged(done: int, total: int) -> None:
    if done == total or done % 10 == 0:
        _progress(f"{done}/{total} answers judged")


def _count_scored(done: int, total: int) -> None:
    if done == total or done % 10 == 0:
        _progress(f"{done}/{total} RAGAS scores")


def _count(done: int, total: int) -> None:
    if done == total or done % 10 == 0:
        _progress(f"{done}/{total} questions answered")


def _count_retrieved(done: int, total: int) -> None:
    if done == total or done % 10 == 0:
        _progress(f"{done}/{total} questions retrieved")


corpus_app = typer.Typer(help="Download and inspect document corpora.", no_args_is_help=True)
app.add_typer(corpus_app, name="corpus")


@corpus_app.command("fetch")
def corpus_fetch(
    source_path: Annotated[Path, typer.Argument(help="Corpus source YAML.")] = Path(
        "configs/corpus/fastapi.yaml"
    ),
    root: Annotated[Path, typer.Option("--root", help="Corpus root folder.")] = Path("data/corpus"),
    verify: Annotated[
        bool, typer.Option("--verify/--no-verify", help="Check the pinned corpus hash.")
    ] = True,
) -> None:
    """Download a pinned corpus and check its hash."""
    try:
        source = load_source(source_path)
        _progress(f"Downloading {source.repo} at {source.ref} ({source.commit[:12]})")
        result = fetch_corpus(source, root, verify=verify)
    except RAGJuryError as error:
        _fail(error)
    typer.echo(f"Wrote {result.documents} documents to {result.path}")
    typer.echo(f"corpus_hash: {result.corpus_hash}")


train_app = typer.Typer(help="Fine-tune the embedder and the reranker.", no_args_is_help=True)
app.add_typer(train_app, name="train")


@train_app.command("data")
def train_data(
    config_path: Annotated[
        Path, typer.Option("--config", "-c", help="Pipeline whose chunks and embedder to use.")
    ] = Path("configs/pipelines/baseline.yaml"),
    golden: Annotated[
        Path, typer.Option("--golden", help="Golden set to keep out of the training data.")
    ] = DEFAULT_DATA_DIR / "golden_set.jsonl",
    corpus: Annotated[Path, typer.Option("--corpus", help="Folder of Markdown documents.")] = (
        DEFAULT_CORPUS_DIR
    ),
    out: Annotated[Path, typer.Option("--out", help="Folder for train.jsonl and val.jsonl.")] = (
        Path("data/training")
    ),
    model: Annotated[str, typer.Option("--model", help="LLM that drafts the questions.")] = (
        "qwen2.5:7b-instruct"
    ),
    per_chunk: Annotated[
        int, typer.Option("--per-chunk", min=1, max=10, help="Questions asked for per chunk.")
    ] = QUESTIONS_PER_CHUNK,
    limit: Annotated[
        int | None, typer.Option("--limit", min=1, help="Draft from only this many chunks.")
    ] = None,
    workers: Annotated[int, typer.Option("--workers", min=1, help="LLM calls at once.")] = 4,
    cache_dir: Annotated[
        Path, typer.Option("--cache-dir", help="LLM and embedding cache folder.")
    ] = DEFAULT_CACHE_DIR,
) -> None:
    """Draft training pairs from chunks that hold no golden-set gold text."""
    load_dotenv()
    if not corpus.is_dir():
        _fail(CorpusError(f"corpus folder {corpus} not found; run `make corpus` first"))
    try:
        config = load_config(config_path)
        questions = read_questions(golden)
        chunks = pipeline_chunks(config, corpus, progress=_progress)
        gold = gold_chunk_ids(chunks, questions)
        pool = [chunk for chunk in chunks if chunk.chunk_id not in gold]
        sources = training_chunks(chunks, questions)
        if limit is not None:
            sources = random.Random(42).sample(sources, min(limit, len(sources)))
        embedder = make_embedder(config, cache_path=cache_dir / "embeddings.sqlite")
        dense = DenseRetriever(embedder)
        keyword = BM25Retriever()
        _progress(f"Indexing {len(pool)} chunks without gold text ({len(gold)} left out)")
        dense.index(pool)
        keyword.index(pool)
        with LLMClient(cache=LLMCache(cache_dir / "llm.sqlite")) as client:
            builder = TrainingDataBuilder(client, model, embedder, dense, keyword, questions,
                                          per_chunk=per_chunk, workers=workers)  # fmt: skip
            _progress(
                f"Drafting {per_chunk} questions each from {len(sources)} chunks with {model}"
            )
            report = builder.build(sources, progress=_progress)
    except RAGJuryError as error:
        _fail(error)
    train, val = report.split("train"), report.split("val")
    write_pairs(out / "train.jsonl", train)
    write_pairs(out / "val.jsonl", val)
    summary = {
        "prompt_version": PROMPT_VERSION,
        "model": model,
        "pipeline_config": config.name,
        "golden_sha256": file_sha256(golden),
        "per_chunk": per_chunk,
        "source_chunks": len(sources),
        "gold_chunks_excluded": len(gold),
        "train_pairs": len(train),
        "val_pairs": len(val),
        "rejections": dict(sorted(report.rejections.items())),
    }
    (out / "report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    typer.echo(f"Wrote {len(train)} train and {len(val)} validation pairs to {out}")
    reasons = ", ".join(f"{r} {n}" for r, n in sorted(report.rejections.items()))
    typer.echo(f"Dropped: {reasons or 'none'}")
    typer.echo(f"LLM calls: {report.calls} ({report.cached_calls} from cache)")


def _train(
    kind: str,
    data: Path,
    out: Path,
    base: str,
    settings: TrainSettings,
) -> None:
    """Load the pairs, fine-tune one model and print its validation scores."""
    train_path, val_path = data / "train.jsonl", data / "val.jsonl"
    for path in (train_path, val_path):
        if not path.is_file():
            _fail(DatasetError(f"{path} not found; run `ragjury train data` first"))
    train, val = read_pairs(train_path), read_pairs(val_path)
    if not train or not val:
        _fail(DatasetError(f"{data} needs training and validation pairs"))
    try:
        import accelerate  # noqa: F401  # the trainers need it
    except ImportError:
        _fail(RAGJuryError("training needs the train extra: uv sync --extra train"))
    _progress(f"Fine-tuning {base} on {len(train)} pairs ({len(val)} for validation) into {out}")
    trainer = train_embedder if kind == "embedder" else train_reranker
    result = trainer(train, val, out, base_model=base, settings=settings, progress=_progress)
    for name, after in result.after.items():
        before = result.before.get(name)
        change = f" ({after - before:+.4f})" if before is not None else ""
        typer.echo(f"  val {name}: {before} -> {after}{change}")
    typer.echo(f"Saved the fine-tuned {kind} to {out}")


_DEVICE_HELP = "mps, cuda or cpu; default: the best available."


@train_app.command("embedder")
def train_embedder_command(
    data: Annotated[Path, typer.Option("--data", help="Folder with train.jsonl, val.jsonl.")] = (
        Path("data/training")
    ),
    out: Annotated[Path, typer.Option("--out", help="Folder to save the model in.")] = Path(
        "models/bge-small-fastapi"
    ),
    base: Annotated[str, typer.Option("--base", help="Model to start from.")] = EMBEDDER_BASE,
    epochs: Annotated[int, typer.Option("--epochs", min=1)] = 1,
    batch_size: Annotated[int, typer.Option("--batch-size", min=2)] = 32,
    learning_rate: Annotated[float, typer.Option("--lr")] = 2e-5,
    negatives: Annotated[int, typer.Option("--negatives", min=0, max=4)] = 3,
    device: Annotated[str | None, typer.Option("--device", help=_DEVICE_HELP)] = None,
) -> None:
    """Fine-tune the embedder with in-batch and hard negatives (MNRL)."""
    settings = TrainSettings(epochs=epochs, learning_rate=learning_rate, batch_size=batch_size,
                             negatives=negatives, device=device)  # fmt: skip
    _train("embedder", data, out, base, settings)


@train_app.command("reranker")
def train_reranker_command(
    data: Annotated[Path, typer.Option("--data", help="Folder with train.jsonl, val.jsonl.")] = (
        Path("data/training")
    ),
    out: Annotated[Path, typer.Option("--out", help="Folder to save the model in.")] = Path(
        "models/bge-reranker-fastapi"
    ),
    base: Annotated[str, typer.Option("--base", help="Model to start from.")] = RERANKER_BASE,
    epochs: Annotated[int, typer.Option("--epochs", min=1)] = 1,
    batch_size: Annotated[int, typer.Option("--batch-size", min=2)] = 16,
    learning_rate: Annotated[float, typer.Option("--lr")] = 2e-5,
    negatives: Annotated[int, typer.Option("--negatives", min=1, max=4)] = 3,
    device: Annotated[str | None, typer.Option("--device", help=_DEVICE_HELP)] = None,
) -> None:
    """Fine-tune the cross-encoder reranker on (question, chunk, relevant or not) rows."""
    settings = TrainSettings(epochs=epochs, learning_rate=learning_rate, batch_size=batch_size,
                             negatives=negatives, device=device)  # fmt: skip
    _train("reranker", data, out, base, settings)


golden_app = typer.Typer(help="Build and check the golden set.", no_args_is_help=True)
app.add_typer(golden_app, name="golden")


@golden_app.command("generate")
def golden_generate(
    config_path: Annotated[
        Path, typer.Option("--config", "-c", help="Generation config YAML.")
    ] = Path("configs/datagen/default.yaml"),
    corpus: Annotated[Path, typer.Option("--corpus", help="Folder of Markdown documents.")] = Path(
        "data/corpus/fastapi"
    ),
    out: Annotated[Path, typer.Option("--out", help="Candidates JSONL to write.")] = Path(
        "data/golden/candidates.jsonl"
    ),
    rejected_out: Annotated[
        Path, typer.Option("--rejected-out", help="Rejected drafts JSONL to write.")
    ] = Path("data/golden/candidates_rejected.jsonl"),
    cache_dir: Annotated[
        Path, typer.Option("--cache-dir", help="LLM and embedding cache folder.")
    ] = DEFAULT_CACHE_DIR,
) -> None:
    """Draft candidate golden-set questions with an LLM, for human review."""
    load_dotenv()
    if not corpus.is_dir():
        _fail(CorpusError(f"corpus folder {corpus} not found; run `make corpus` first"))
    try:
        config = load_datagen_config(config_path)
        tokenizer = ModelTokenizer(config.embedder)
        reference = PipelineConfig(
            chunker="fixed",
            chunk_size=config.chunk_size,
            overlap=config.overlap,
            embedder=config.embedder,
        )
        chunks = build_chunks(reference, corpus, tokenizer, max_tokens=tokenizer.window)
        embedder = make_embedder(reference, cache_path=cache_dir / "embeddings.sqlite")
        with LLMClient(cache=LLMCache(cache_dir / "llm.sqlite")) as client:
            generator = QuestionGenerator(client, config, chunks, embedder)
            _progress(
                f"Drafting {sum(config.counts.values())} candidates with {config.model} from "
                f"{generator.sampler.eligible} of {len(chunks)} reference chunks"
            )
            report = generator.generate(progress=_progress)
    except RAGJuryError as error:
        _fail(error)
    write_questions(out, report.candidates)
    write_rejections(rejected_out, report.rejections)
    typer.echo(f"Wrote {len(report.candidates)} candidates to {out}")
    reasons = ", ".join(
        f"{reason} {n}" for reason, n in rejection_summary(report.rejections).items()
    )
    typer.echo(f"Rejected {len(report.rejections)} drafts ({reasons or 'none'}) to {rejected_out}")
    typer.echo(f"LLM calls: {report.calls} ({report.cached_calls} from cache)")
    if report.exhausted:
        typer.secho(
            f"Fewer candidates than asked for: {', '.join(report.exhausted)}",
            fg=typer.colors.YELLOW,
        )


@golden_app.command("validate")
def golden_validate(
    path: Annotated[
        Path, typer.Option("--path", help="Golden-set file to validate.")
    ] = DEFAULT_DATA_DIR / "golden_set.jsonl",
    corpus: Annotated[
        Path, typer.Option("--corpus", help="Corpus folder the gold spans point into.")
    ] = DEFAULT_CORPUS_DIR,
    partial: Annotated[
        bool,
        typer.Option("--partial", help="Do not require the planned type counts (mid-review)."),
    ] = False,
    embeddings: Annotated[
        bool,
        typer.Option(
            "--embeddings/--no-embeddings", help="Check near duplicates by embedding similarity."
        ),
    ] = True,
    cache_dir: Annotated[
        Path, typer.Option("--cache-dir", help="Embedding cache folder.")
    ] = DEFAULT_CACHE_DIR,
) -> None:
    """Check the golden set: schema, gold evidence, duplicates and type counts."""
    if not corpus.is_dir():
        _fail(CorpusError(f"corpus folder {corpus} not found; run `make corpus` first"))
    try:
        documents = {document.doc_id: document.text for document in load_corpus(corpus)}
        embedder = (
            make_embedder(PipelineConfig(), cache_path=cache_dir / "embeddings.sqlite")
            if embeddings
            else None
        )
        report = validate_golden_set(path, documents, embedder, check_targets=not partial)
    except RAGJuryError as error:
        _fail(error)
    typer.echo(f"{path}: {report.questions} questions, sha256 {report.dataset_sha256[:12]}")
    for kind, count in report.type_counts.items():
        typer.echo(f"  {kind:<13} {count:>3} / {GOLDEN_TARGETS[kind]}")
    for issue in report.issues:
        colour = typer.colors.RED if issue.severity == "error" else typer.colors.YELLOW
        where = f"{issue.question_id}: " if issue.question_id else ""
        typer.secho(f"{issue.severity} [{issue.check}] {where}{issue.message}", fg=colour)
    if not report.ok:
        typer.secho(
            f"Invalid: {len(report.errors)} error(s), {len(report.warnings)} warning(s).",
            fg=typer.colors.RED,
        )
        raise typer.Exit(1)
    typer.secho(f"Valid, with {len(report.warnings)} warning(s).", fg=typer.colors.GREEN)


@golden_app.command("smoke")
def golden_smoke(
    path: Annotated[
        Path, typer.Option("--path", help="Golden-set file to draw from.")
    ] = DEFAULT_DATA_DIR / "golden_set.jsonl",
    out: Annotated[
        Path, typer.Option("--out", help="Smoke-subset file to write.")
    ] = DEFAULT_DATA_DIR / "golden_smoke.jsonl",
    size: Annotated[int, typer.Option("--size", help="Number of questions.")] = (
        DEFAULT_SMOKE_SIZE
    ),
    seed: Annotated[int, typer.Option("--seed", help="Random seed.")] = DEFAULT_SMOKE_SEED,
) -> None:
    """Write the smoke subset: a seeded, type-stratified slice of the golden set for CI."""
    try:
        questions = read_questions(path)
        subset = smoke_subset(questions, size=size, seed=seed)
        write_questions(out, subset)
    except RAGJuryError as error:
        _fail(error)
    counts = Counter(question.type for question in subset)
    typer.echo(f"{out}: {len(subset)} of {len(questions)} questions (seed {seed})")
    for kind in QUESTION_TYPES:
        if counts[kind]:
            typer.echo(f"  {kind:<13} {counts[kind]:>3}")


labels_app = typer.Typer(help="Human labels for judge calibration.", no_args_is_help=True)
app.add_typer(labels_app, name="labels")


@labels_app.command("sample")
def labels_sample(
    baseline: Annotated[str, typer.Option("--baseline", help="Run to draw most answers from.")],
    weak: Annotated[
        str, typer.Option("--weak", help="Run of a deliberately weak config (e.g. top_k 1).")
    ],
    size: Annotated[int, typer.Option("--size", help="Answers to label.")] = DEFAULT_SET_SIZE,
    weak_count: Annotated[
        int, typer.Option("--weak-count", help="How many come from the weak run.")
    ] = DEFAULT_WEAK_COUNT,
    tuning: Annotated[
        int,
        typer.Option("--tuning", help="How many go to the tuning split; the rest are held out."),
    ] = DEFAULT_TUNING_COUNT,
    seed: Annotated[int, typer.Option("--seed", help="Sampling seed.")] = DEFAULT_SEED,
    corpus: Annotated[Path, typer.Option("--corpus", help="Folder of Markdown documents.")] = (
        DEFAULT_CORPUS_DIR
    ),
    db: Annotated[Path, typer.Option("--db", help="Run store (SQLite).")] = DEFAULT_DB_PATH,
    out: Annotated[Path, typer.Option("--out", help="Labels folder.")] = DEFAULT_LABELS_DIR,
    force: Annotated[
        bool, typer.Option("--force", help="Replace an existing calibration set.")
    ] = False,
) -> None:
    """Draw the answers to label from two stored runs into calibration_set.jsonl."""
    paths = LabelPaths.in_dir(out)
    if paths.calibration_set.exists() and not force:
        _fail(
            FileExistsError(
                f"{paths.calibration_set} exists and labels may refer to it; "
                "use --force to replace it"
            )
        )
    if not db.is_file():
        _fail(FileNotFoundError(f"no run store at {db}; run `ragjury run` first"))
    store = RunStore(db)
    try:
        pools = []
        for run_id in (baseline, weak):
            run = store.get_run(run_id)
            if run is None:
                _fail(KeyError(f"no run {run_id} in {db}"))
            questions = read_questions(Path(run.dataset_path))
            pools.append(
                candidates_from_run(store, run_id, questions, _run_chunk_texts(run, corpus))
            )
        items = sample_calibration_set(
            pools[0], pools[1], size=size, weak_count=weak_count, tuning_count=tuning, seed=seed
        )
    except (RAGJuryError, ValueError, KeyError) as error:
        _fail(error)
    finally:
        store.close()
    write_items(paths.calibration_set, items)
    by_type = Counter(item.question_type for item in items)
    typer.echo(f"Wrote {len(items)} items to {paths.calibration_set}")
    typer.echo("By type: " + ", ".join(f"{k} {by_type[k]}" for k in QUESTION_TYPES if by_type[k]))
    for split in ("tuning", "heldout"):
        of_split = [i for i in items if i.split == split]
        weak_n = sum(i.source == "weak" for i in of_split)
        typer.echo(f"{split}: {len(of_split)} ({weak_n} from the weak run)")


@app.command("calibrate")
def calibrate_command(
    split: Annotated[
        str,
        typer.Option(
            "--split",
            help="tuning (default: use while improving the judge), heldout (final result "
            "only: never tune on it) or all.",
        ),
    ] = "tuning",
    round_: Annotated[int, typer.Option("--round", help="Which labelling round to use.")] = 1,
    judge_model: Annotated[
        str, typer.Option("--judge-model", help="Judge model to calibrate.")
    ] = DEFAULT_JUDGE_MODEL,
    prompt: Annotated[
        list[str] | None,
        typer.Option(
            "--prompt", help="Judge prompt for a metric, e.g. faithfulness=faithfulness_v2."
        ),
    ] = None,
    cutoff: Annotated[
        float, typer.Option("--cutoff", help="Faithfulness score that counts as pass.")
    ] = DEFAULT_FAITHFULNESS_CUTOFF,
    labels_dir: Annotated[
        Path, typer.Option("--labels-dir", help="Folder with the calibration set and labels.")
    ] = DEFAULT_LABELS_DIR,
    out: Annotated[
        Path | None, typer.Option("--out", help="Also write the report as JSON here.")
    ] = None,
    workers: Annotated[
        int, typer.Option("--workers", help="Items judged at the same time.")
    ] = DEFAULT_WORKERS,
    cache_dir: Annotated[
        Path, typer.Option("--cache-dir", help="LLM cache folder.")
    ] = DEFAULT_CACHE_DIR,
) -> None:
    """Measure how well the judge agrees with your labels (Cohen's kappa per metric)."""
    if split not in ("tuning", "heldout", "all"):
        _fail(ValueError(f"--split must be tuning, heldout or all, not {split!r}"))
    chosen_split: SplitChoice = split  # type: ignore[assignment]
    versions = dict(DEFAULT_PROMPT_VERSIONS)
    for choice in prompt or []:
        metric, _, version = choice.partition("=")
        if metric not in JUDGE_METRICS or not version:
            _fail(
                ValueError(f"--prompt must look like faithfulness=faithfulness_v1, not {choice!r}")
            )
        versions[metric] = version
    paths = LabelPaths.in_dir(labels_dir)
    try:
        items = read_items(paths.calibration_set)
        labels = LabelLog.read(paths.labels).current(round_)
    except RAGJuryError as error:
        _fail(error)
    chosen = [item for item in in_split(items, chosen_split) if item.id in labels]
    if not chosen:
        typer.echo(
            f"No {split} item has a round {round_} label yet: label them on the dashboard's "
            "Label page (ragjury dashboard)."
        )
        return
    load_dotenv()
    _progress(f"Judging {len(chosen)} labelled {split} items with {judge_model}")
    try:
        with LLMClient(cache=LLMCache(cache_dir / "llm.sqlite")) as client:
            judge = LLMJudge(client, judge_model, prompt_versions=versions)
            verdicts = judge_items(judge, chosen, workers=workers, progress=_count_judged)
        report = calibrate(
            items, labels, verdicts, split=chosen_split, judge_model=judge_model,
            prompt_versions=versions, cutoff=cutoff,
        )  # fmt: skip
    except (RAGJuryError, ValueError) as error:
        _fail(error)
    _print_calibration(report)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(dataclasses.asdict(report), indent=2) + "\n", "utf-8")
        typer.echo(f"Report written to {out}")


def _print_calibration(report: CalibrationReport) -> None:
    who = ", ".join(report.labellers) or "nobody"
    typer.echo(
        f"Calibration on the {report.split} split: {report.labelled} of {report.items} items "
        f"labelled (by {who})"
    )
    typer.echo(
        f"Judge {report.judge_model} · prompts "
        + ", ".join(report.prompt_versions.values())
        + f" · faithfulness cut-off {report.cutoff:g}"
    )
    for m in report.metrics:
        kappa = "n/a" if m.kappa is None else f"{m.kappa:.2f}"
        agreement = "n/a" if m.agreement is None else f"{m.agreement:.0%}"
        typer.echo(f"\n{m.metric}: kappa {kappa} · agreement {agreement} (n={m.n})")
        cell = max(len(label) for label in m.labels) + 2
        prefix = " " * len("  human " + max(m.labels, key=len) + " ")
        typer.echo(prefix + "judge:".rjust(cell))
        typer.echo(prefix + "".join(label.rjust(cell) for label in m.labels))
        for label, row in zip(m.labels, m.matrix, strict=True):
            name = label.ljust(max(len(x) for x in m.labels))
            typer.echo(f"  human {name} " + "".join(str(count).rjust(cell) for count in row))
        for d in m.disagreements:
            score = "" if d.judge_score is None else f" ({d.judge_score:.2f})"
            typer.echo(f"  {d.item_id} {d.question_id}: you {d.human}, judge {d.judge}{score}"
                       f": {d.reasoning[:140]}")  # fmt: skip
        if m.judge_errors:
            typer.secho(
                f"  {m.judge_errors} item(s) the judge could not score", fg=typer.colors.YELLOW
            )
    if report.unlabelled:
        waiting = ", ".join(report.unlabelled[:10])
        typer.echo(f"\n{len(report.unlabelled)} item(s) not labelled yet: {waiting}")
    if report.split == "heldout":
        typer.secho(
            "\nHeld-out result: report it, but never tune the judge on these items.",
            fg=typer.colors.YELLOW,
        )


@app.command("bias")
def bias_command(
    split: Annotated[
        str, typer.Option("--split", help="Items to test: all (default), tuning or heldout.")
    ] = "all",
    judge_model: Annotated[
        str, typer.Option("--judge-model", help="Judge model to test.")
    ] = DEFAULT_JUDGE_MODEL,
    cutoff: Annotated[
        float, typer.Option("--cutoff", help="Faithfulness score that counts as pass.")
    ] = DEFAULT_FAITHFULNESS_CUTOFF,
    labels_dir: Annotated[
        Path, typer.Option("--labels-dir", help="Folder with the calibration set.")
    ] = DEFAULT_LABELS_DIR,
    out: Annotated[
        Path | None, typer.Option("--out", help="Also write the report as JSON here.")
    ] = None,
    workers: Annotated[
        int, typer.Option("--workers", help="Items judged at the same time.")
    ] = DEFAULT_WORKERS,
    cache_dir: Annotated[
        Path, typer.Option("--cache-dir", help="LLM cache folder.")
    ] = DEFAULT_CACHE_DIR,
) -> None:
    """Test the judge for position and length bias on the calibration items."""
    if split not in ("tuning", "heldout", "all"):
        _fail(ValueError(f"--split must be tuning, heldout or all, not {split!r}"))
    chosen_split: SplitChoice = split  # type: ignore[assignment]
    try:
        items = in_split(read_items(LabelPaths.in_dir(labels_dir).calibration_set), chosen_split)
    except RAGJuryError as error:
        _fail(error)
    if not items:
        typer.echo("No calibration items: draw them with ragjury labels sample.")
        return
    load_dotenv()
    _progress(f"Testing {judge_model} for bias on {len(items)} items")

    def count(step: str, done: int, total: int) -> None:
        if done == total or done % 10 == 0:
            _progress(f"{step}: {done}/{total} answers judged")

    try:
        with LLMClient(cache=LLMCache(cache_dir / "llm.sqlite")) as client:
            judge = LLMJudge(client, judge_model)
            report = bias_tests(judge, items, cutoff=cutoff, workers=workers, progress=count)
    except (RAGJuryError, ValueError) as error:
        _fail(error)
    _print_bias(report)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(dataclasses.asdict(report), indent=2) + "\n", "utf-8")
        typer.echo(f"Report written to {out}")


def _print_bias(report: BiasReport) -> None:
    typer.echo(
        f"Bias tests on {report.items} items · judge {report.judge_model} · "
        f"faithfulness cut-off {report.cutoff:g}"
    )
    for s in report.shifts:
        mean = "n/a" if s.mean_change is None else f"{s.mean_change:+.3f}"
        typer.echo(
            f"\n{s.perturbation} → {s.metric}: {s.flips} of {s.n} labels changed · "
            f"mean change {mean} · {s.rises} up, {s.falls} down"
        )
        for c in s.changes:
            typer.echo(f"  {c.item_id} {c.question_id}: {c.before} → {c.after}")
        if s.judge_errors:
            typer.secho(
                f"  {s.judge_errors} item(s) left out: the judge failed on one version",
                fg=typer.colors.YELLOW,
            )


def _newest_or(run_id: str | None, db: Path) -> str:
    if not db.exists():
        _fail(FileNotFoundError(f"no run store at {db}; run `ragjury run` first"))
    if run_id is not None:
        return run_id
    store = RunStore(db)
    try:
        runs = store.list_runs()
    finally:
        store.close()
    if not runs:
        _fail(KeyError("the run store has no runs; run `ragjury run` first"))
    return runs[0].id


@app.command("baseline")
def baseline_command(
    run_id: Annotated[str, typer.Argument(help="Run to make the gate's baseline.")],
    config: Annotated[
        Path, typer.Option("--config", help="Gate config; its baseline path is written.")
    ] = DEFAULT_GATE_CONFIG,
    db: Annotated[Path, typer.Option("--db", help="Run store (SQLite).")] = DEFAULT_DB_PATH,
) -> None:
    """Save a run's per-question scores as the gate's baseline."""
    run_id = _newest_or(run_id, db)
    store = RunStore(db)
    try:
        gate = load_gate_config(config)
        snapshot = snapshot_from_store(store, run_id)
    except RAGJuryError as error:
        _fail(error)
    finally:
        store.close()
    write_snapshot(gate.baseline, snapshot)
    judged = f", judged by {snapshot.judge_model}" if snapshot.judge_model else ", not judged"
    typer.echo(
        f"Baseline {snapshot.run_id} ({snapshot.config_name}, {len(snapshot.questions)} "
        f"questions{judged}) written to {gate.baseline}"
    )


@app.command("gate")
def gate_command(
    run_id: Annotated[
        str | None, typer.Argument(help="Run to check; defaults to the newest run.")
    ] = None,
    config: Annotated[Path, typer.Option("--config", help="Gate config.")] = DEFAULT_GATE_CONFIG,
    db: Annotated[Path, typer.Option("--db", help="Run store (SQLite).")] = DEFAULT_DB_PATH,
    report: Annotated[
        Path, typer.Option("--report", help="Where to write the Markdown report.")
    ] = Path("gate_report.md"),
) -> None:
    """Check a run against the baseline's floors and drops; exit 1 if it fails."""
    run_id = _newest_or(run_id, db)
    store = RunStore(db)
    try:
        gate = load_gate_config(config)
        baseline = read_snapshot(gate.baseline)
        run = snapshot_from_store(store, run_id)
    except RAGJuryError as error:
        _fail(error)
    finally:
        store.close()
    result = check_gate(run, baseline, gate)
    markdown = render_markdown(result)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(markdown, encoding="utf-8")
    typer.echo(markdown)
    typer.echo(f"Report written to {report}")
    if not result.passed:
        raise typer.Exit(1)


@app.command()
def dashboard(
    golden_dir: Annotated[
        Path,
        typer.Option("--golden-dir", help="Folder with candidates and the golden set."),
    ] = DEFAULT_DATA_DIR,
    corpus: Annotated[
        Path, typer.Option("--corpus", help="Corpus folder, to show evidence in context.")
    ] = DEFAULT_CORPUS_DIR,
    labels_dir: Annotated[
        Path, typer.Option("--labels-dir", help="Folder with the calibration set and labels.")
    ] = DEFAULT_LABELS_DIR,
    calibration_dir: Annotated[
        Path,
        typer.Option("--calibration-dir", help="Folder with calibration and bias reports."),
    ] = DEFAULT_REPORTS_DIR,
    db: Annotated[Path, typer.Option("--db", help="Run store (SQLite).")] = DEFAULT_DB_PATH,
    gate_config: Annotated[
        Path, typer.Option("--gate-config", help="Gate config, for the Home page's verdict.")
    ] = DEFAULT_GATE_CONFIG,
    prices: Annotated[
        Path, typer.Option("--prices", help="Reference API price, for the Pareto page's costs.")
    ] = DEFAULT_PRICES,
    port: Annotated[int, typer.Option("--port", help="Port to serve on.")] = 8501,
    host: Annotated[
        str,
        typer.Option(
            "--host",
            help="Address to listen on. Keep localhost unless a container maps the port "
            "to your machine only (docker-compose.yml publishes it on 127.0.0.1).",
        ),
    ] = "localhost",
) -> None:
    """Open the Streamlit dashboard in your browser."""
    app_path = Path(__file__).parent / "dashboard" / "app.py"
    env = {
        **os.environ,
        "RAGJURY_GOLDEN_DIR": str(golden_dir.resolve()),
        "RAGJURY_CORPUS_DIR": str(corpus.resolve()),
        "RAGJURY_LABELS_DIR": str(labels_dir.resolve()),
        "RAGJURY_CALIBRATION_DIR": str(calibration_dir.resolve()),
        "RAGJURY_DB": str(db.resolve()),
        "RAGJURY_GATE_CONFIG": str(gate_config.resolve()),
        "RAGJURY_PRICES": str(prices.resolve()),
    }
    command = [sys.executable, "-m", "streamlit", "run", str(app_path)]
    # Localhost by default: the Review and Label pages write files, so the dashboard must not
    # be reachable from the network. Inside a container it listens on 0.0.0.0 and Docker
    # publishes the port on 127.0.0.1 only. Headless skips Streamlit's first-run email
    # prompt, which blocks the terminal.
    command += ["--server.address", host, "--server.port", str(port)]
    command += ["--server.headless", "true"]
    command += ["--browser.gatherUsageStats", "false"]
    shown = "localhost" if host in {"0.0.0.0", "::"} else host
    typer.echo(f"Opening the dashboard at http://{shown}:{port} (Ctrl+C to stop)")
    raise typer.Exit(subprocess.call(command, env=env))
