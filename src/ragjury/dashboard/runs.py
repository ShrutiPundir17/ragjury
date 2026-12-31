"""Read-only access to the run store for the dashboard's run pages.

Pages get runs and their per-question scores from here. Reads are cached by the store
file's modification time, so a page reloads instantly until a new run is written. The
store is never created or changed here: a missing file means no runs yet.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import streamlit as st

from ragjury.analysis.cost import DEFAULT_PRICES, Price, load_price
from ragjury.analysis.regressions import Outcome, outcome_from_result
from ragjury.datagen.review import DEFAULT_CORPUS_DIR
from ragjury.datagen.schema import GoldenQuestion, read_questions
from ragjury.exceptions import ConfigError, CorpusError, DatasetError
from ragjury.gate.check import live_latencies
from ragjury.gate.config import DEFAULT_GATE_CONFIG
from ragjury.gate.snapshot import RunSnapshot, snapshot_from_store
from ragjury.pipeline.base import stored_run_chunks
from ragjury.pipeline.chunkers import Chunk
from ragjury.store.db import DEFAULT_DB_PATH, RunStore


@dataclass(frozen=True, slots=True)
class RunInfo:
    """What the run pages list about a run."""

    id: str
    created_at: datetime
    config_name: str
    config_hash: str
    judge_model: str | None
    n_questions: int
    status: str
    config_json: str = "{}"
    dataset_path: str = ""
    corpus_hash: str = ""
    mode: str | None = None

    @property
    def label(self) -> str:
        """``run id · config · date``, for pickers."""
        return f"{self.id} · {self.config_name} · {self.created_at:%Y-%m-%d %H:%M}"


def corpus_dir() -> Path:
    """The corpus folder: ``RAGJURY_CORPUS_DIR``, else ``data/corpus/fastapi``."""
    return Path(os.environ.get("RAGJURY_CORPUS_DIR") or DEFAULT_CORPUS_DIR)


def prices_path() -> Path:
    """The reference price file: ``RAGJURY_PRICES``, else ``configs/prices.yaml``."""
    return Path(os.environ.get("RAGJURY_PRICES") or DEFAULT_PRICES)


def db_path() -> Path:
    """``RAGJURY_DB``, else the default run store."""
    return Path(os.environ.get("RAGJURY_DB") or DEFAULT_DB_PATH)


def gate_config_path() -> Path:
    """``RAGJURY_GATE_CONFIG``, else the default gate config."""
    return Path(os.environ.get("RAGJURY_GATE_CONFIG") or DEFAULT_GATE_CONFIG)


def store_stamp(path: Path) -> float:
    """A value that changes whenever the store is written, to key the caches."""
    stamp = 0.0
    for part in (path, path.with_name(path.name + "-wal")):
        if part.exists():
            stamp = max(stamp, part.stat().st_mtime)
    return stamp


@st.cache_data(show_spinner=False, max_entries=8)
def load_runs(path: str, stamp: float) -> list[RunInfo]:
    """Every completed run in the store, newest first; empty if the store does not exist.

    ``stamp`` only keys the cache (see `store_stamp`).
    """
    del stamp
    if not Path(path).exists():
        return []
    store = RunStore(Path(path))
    try:
        runs = store.list_runs()
    finally:
        store.close()
    return [
        RunInfo(
            id=run.id,
            created_at=run.created_at,
            config_name=run.config_name,
            config_hash=run.config_hash,
            judge_model=run.judge_model,
            n_questions=run.n_questions,
            status=run.status,
            config_json=run.config_json,
            dataset_path=run.dataset_path,
            corpus_hash=run.corpus_hash,
            mode=run.mode,
        )
        for run in runs
        if run.status == "completed"
    ]


@st.cache_data(show_spinner=False, max_entries=256)
def load_snapshot(path: str, stamp: float, run_id: str) -> RunSnapshot:
    """A run's per-question gated scores. ``stamp`` only keys the cache."""
    del stamp
    store = RunStore(Path(path))
    try:
        return snapshot_from_store(store, run_id)
    finally:
        store.close()


def metric_values(snapshot: RunSnapshot, metric: str) -> list[float]:
    """The run's scores for a gated metric, skipping questions it does not apply to."""
    values = (getattr(q, metric) for q in snapshot.questions.values())
    return [float(v) for v in values if v is not None]


def metric_mean(snapshot: RunSnapshot, metric: str) -> float | None:
    """The mean of `metric_values`, or ``None`` if the run has no such scores."""
    values = metric_values(snapshot, metric)
    return float(np.mean(values)) if values else None


def p95_latency(snapshot: RunSnapshot) -> float | None:
    """p95 latency in ms of the answers really generated; ``None`` if most were cached."""
    live = live_latencies(snapshot)
    return None if live is None else float(np.percentile(live, 95))


@dataclass(frozen=True, slots=True)
class Verdict:
    """The judge's verdict on one metric of one answer."""

    score: float | None
    verdict: str | None
    reasoning: str
    error: str | None


@dataclass(frozen=True, slots=True)
class QuestionDetail:
    """What one run did with one question: its answer, chunks and the judge's verdicts."""

    answer: str | None
    refused: bool | None
    retrieved_ids: tuple[str, ...]
    error: str | None
    verdicts: dict[str, Verdict] = field(default_factory=dict)
    citations: tuple[str, ...] = ()
    latency_ms: float | None = None
    tokens_in: int | None = None
    tokens_out: int | None = None
    cached: bool = False


@st.cache_data(show_spinner=False, max_entries=64)
def load_outcomes(path: str, stamp: float, run_id: str) -> dict[str, Outcome]:
    """A run's per-question results, by question id. ``stamp`` only keys the cache."""
    del stamp
    store = RunStore(Path(path))
    try:
        return {r.question_id: outcome_from_result(r) for r in store.results(run_id)}
    finally:
        store.close()


@st.cache_data(show_spinner=False, max_entries=256)
def load_detail(path: str, stamp: float, run_id: str, question_id: str) -> QuestionDetail | None:
    """One question's answer, retrieved chunks and verdicts in a run; ``None`` if absent."""
    del stamp
    store = RunStore(Path(path))
    try:
        result = next((r for r in store.results(run_id) if r.question_id == question_id), None)
        if result is None or result.id is None:
            return None
        verdicts = {
            j.metric: Verdict(j.score, j.verdict, j.reasoning, j.error)
            for j in store.judgments(result.id)
        }
    finally:
        store.close()
    return QuestionDetail(
        answer=result.answer,
        refused=result.refused,
        retrieved_ids=tuple(json.loads(result.retrieved_ids or "[]")),
        error=result.error,
        verdicts=verdicts,
        citations=tuple(json.loads(result.citations or "[]")),
        latency_ms=result.latency_ms,
        tokens_in=result.tokens_in,
        tokens_out=result.tokens_out,
        cached=bool(result.cached),
    )


@st.cache_data(show_spinner=False, max_entries=8)
def load_questions(path: str, stamp: float) -> dict[str, GoldenQuestion]:
    """The golden-set questions in ``path`` by id; empty if the file is missing or broken.

    ``stamp`` only keys the cache (the file's modification time).
    """
    del stamp
    try:
        return {q.id: q for q in read_questions(Path(path))}
    except DatasetError:
        return {}


def file_stamp(path: Path) -> float:
    """The file's modification time, or 0 if it does not exist."""
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_data(show_spinner="Rebuilding the run's chunks…", max_entries=4)
def load_chunks(
    corpus: str, stamp: float, config_json: str, corpus_hash: str
) -> dict[str, Chunk] | str:
    """A run's chunks by id, rebuilt from the corpus; an error message if that cannot be done.

    ``stamp`` only keys the cache (the corpus folder's modification time).
    """
    del stamp
    try:
        chunks = stored_run_chunks(config_json, corpus_hash, Path(corpus))
    except (CorpusError, ConfigError) as exc:
        return str(exc)
    return {chunk.chunk_id: chunk for chunk in chunks}


@st.cache_data(show_spinner=False, max_entries=64)
def load_tokens(path: str, stamp: float, run_id: str) -> list[tuple[int | None, int | None]]:
    """Each answer's generator tokens in and out. ``stamp`` only keys the cache."""
    del stamp
    store = RunStore(Path(path))
    try:
        return [(r.tokens_in, r.tokens_out) for r in store.results(run_id)]
    finally:
        store.close()


@st.cache_data(show_spinner=False, max_entries=4)
def load_reference_price(path: str, stamp: float) -> Price | str:
    """The reference price, or an error message. ``stamp`` only keys the cache."""
    del stamp
    try:
        return load_price(Path(path))
    except ConfigError as exc:
        return str(exc)
