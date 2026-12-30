"""Home page: how the latest run is doing, at a glance.

It shows one run (the newest by default): whether it passes the quality gate against the
committed baseline, and a tile per gated metric with its 95% confidence interval, its
change against the baseline and its trend over the recent runs of the same config. It reads
the run store and ``configs/gate.yaml`` only; nothing is judged or written.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path

import streamlit as st

from ragjury.analysis.stats import bootstrap_ci
from ragjury.dashboard.runs import (
    RunInfo,
    db_path,
    gate_config_path,
    load_runs,
    load_snapshot,
    metric_mean,
    metric_values,
    p95_latency,
    store_stamp,
)
from ragjury.gate.check import GateReport, MetricCheck, check_gate, metric_name, render_markdown
from ragjury.gate.config import GATED_METRICS, GateConfigError, load_gate_config
from ragjury.gate.snapshot import RunSnapshot, SnapshotError, read_snapshot

TREND_RUNS = 20
"""Most runs a tile's trend line shows."""

_STATUS = {
    "pass": ":green[pass]",
    "warn": ":orange[warning]",
    "fail": ":red[fail]",
    "skip": ":gray[skipped]",
}


def config_history(runs: Sequence[RunInfo], run: RunInfo, limit: int = TREND_RUNS) -> list[RunInfo]:
    """Runs of ``run``'s config up to and including it, oldest first, at most ``limit``."""
    same = [r for r in runs if r.config_name == run.config_name and r.created_at <= run.created_at]
    return sorted(same, key=lambda r: (r.created_at, r.id))[-limit:]


def trend(
    history: Sequence[RunInfo],
    snapshot: Callable[[str], RunSnapshot],
    value: Callable[[RunSnapshot], float | None],
) -> list[float]:
    """``value`` of each run in ``history``, skipping runs without one."""
    points = (value(snapshot(r.id)) for r in history)
    return [p for p in points if p is not None]


def gate_report(snapshot: RunSnapshot, config_path: Path) -> GateReport | str:
    """The gate's verdict on ``snapshot``, or why it could not be checked."""
    try:
        config = load_gate_config(config_path)
        baseline = read_snapshot(config.baseline)
    except (GateConfigError, SnapshotError) as exc:
        return str(exc)
    return check_gate(snapshot, baseline, config)


def _check(report: GateReport | None, metric: str) -> MetricCheck | None:
    if report is None:
        return None
    return next((c for c in report.checks if c.metric == metric), None)


def _banner(report: GateReport) -> None:
    base = report.baseline.run_id
    if report.run.run_id == base:
        st.info(f"This run is the gate baseline (`{base}`).", icon=":material/flag:")
        return
    rule = "full rule" if report.rule == "full" else "floors only (too few shared questions)"
    if report.passed:
        st.success(f"Passes the quality gate against baseline `{base}` · {rule}.", icon="✅")
    else:
        failed = [metric_name(c.metric, report.run.k) for c in report.checks if c.status == "fail"]
        st.error(
            f"Fails the quality gate against baseline `{base}` · {rule}. "
            f"Failed: {', '.join(failed)}.",
            icon="❌",
        )


def _metric_tile(
    metric: str,
    snapshot: RunSnapshot,
    check: MetricCheck | None,
    points: list[float],
) -> None:
    values = metric_values(snapshot, metric)
    name = metric_name(metric, snapshot.k)
    delta = None if check is None or check.change is None else f"{check.change:+.3f}"
    with st.container(border=True):
        if not values:
            st.metric(name, "n/a")
            st.caption("No scores: the run is not judged." if metric != "recall" else "No scores.")
            return
        ci = bootstrap_ci(values)
        st.metric(
            name,
            f"{ci.mean:.3f}",
            delta=delta,
            delta_description="vs baseline" if delta else None,
            chart_data=points if len(points) > 1 else None,
            chart_type="line",
            help=f"Trend over the last {len(points)} runs of this config.",
        )
        parts = [f"95% CI [{ci.low:.3f}, {ci.high:.3f}] · n={ci.n}"]
        if check is not None and check.floor is not None:
            parts.append(f"floor {check.floor:g} · {_STATUS[check.status]}")
        st.caption(" · ".join(parts))


def _latency_tile(snapshot: RunSnapshot, check: MetricCheck | None, points: list[float]) -> None:
    p95 = p95_latency(snapshot)
    with st.container(border=True):
        if p95 is None:
            st.metric("p95 latency", "n/a")
            st.caption("Most answers came from the LLM cache, so their latency is not real.")
            return
        delta = None if check is None or check.change is None else f"{check.change:+.0%}"
        st.metric(
            "p95 latency",
            f"{p95 / 1000:.1f} s",
            delta=delta,
            delta_color="inverse",
            delta_description="vs baseline" if delta else None,
            chart_data=[p / 1000 for p in points] if len(points) > 1 else None,
            chart_type="line",
            help="Answers really generated, not served from the LLM cache.",
        )
        status = "" if check is None else f" · {_STATUS[check.status]}"
        st.caption(f"Answers not from the cache{status}")


def render() -> None:
    """Draw the page."""
    st.title("Home")
    path = db_path()
    stamp = store_stamp(path)
    runs = load_runs(str(path), stamp)
    if not runs:
        st.info(
            f"No completed runs in `{path}` yet. Start one with `ragjury run --judge`.",
            icon=":material/info:",
        )
        return
    run = st.selectbox(
        "Run", runs, format_func=lambda r: r.label, key="home_run", help="Newest first."
    )
    assert run is not None  # the list is not empty

    def snapshot(run_id: str) -> RunSnapshot:
        return load_snapshot(str(path), stamp, run_id)

    current = snapshot(run.id)
    st.caption(
        f"Config `{run.config_name}` · {run.n_questions} questions · "
        f"judged by {run.judge_model or 'nobody yet'}"
    )
    if run.judge_model is None:
        st.info(f"Not judged yet: run `ragjury judge {run.id}`.", icon=":material/info:")

    outcome = gate_report(current, gate_config_path())
    report = outcome if isinstance(outcome, GateReport) else None
    if report is None:
        st.warning(f"Gate not checked: {outcome}", icon=":material/warning:")
    else:
        _banner(report)

    history = config_history(runs, run)
    columns = st.columns(len(GATED_METRICS) + 1)
    for column, metric in zip(columns, GATED_METRICS, strict=False):
        with column:
            points = trend(history, snapshot, partial(metric_mean, metric=metric))
            _metric_tile(metric, current, _check(report, metric), points)
    with columns[-1]:
        _latency_tile(current, _check(report, "latency_p95"), trend(history, snapshot, p95_latency))

    if report is not None:
        with st.expander("Full gate report"):
            body = render_markdown(report).split("\n", 1)[1]  # the page has its own title
            st.markdown(body)
