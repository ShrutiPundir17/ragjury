"""Read-only access to the run store for the dashboard's run pages.

Pages get runs and their per-question scores from here. Reads are cached by the store
file's modification time, so a page reloads instantly until a new run is written. The
store is never created or changed here: a missing file means no runs yet.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import streamlit as st

from ragjury.gate.check import live_latencies
from ragjury.gate.config import DEFAULT_GATE_CONFIG
from ragjury.gate.snapshot import RunSnapshot, snapshot_from_store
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

    @property
    def label(self) -> str:
        """``run id · config · date``, for pickers."""
        return f"{self.id} · {self.config_name} · {self.created_at:%Y-%m-%d %H:%M}"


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
