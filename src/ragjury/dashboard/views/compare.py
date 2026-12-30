"""Compare page: two runs side by side.

Pick run A (before) and run B (after). For each gated metric the page shows both runs'
means with their 95% CIs and the change B - A on the questions both scored, with its
bootstrap CI and a paired permutation test; significant changes are coloured green
(better) or red (worse). Below that come p95 latency and the settings that differ between
the two pipeline configs. It only reads the run store.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import altair as alt
import streamlit as st

from ragjury.analysis.compare import (
    DEFAULT_ALPHA,
    LatencyDelta,
    MetricDelta,
    compare_latency,
    compare_runs,
    comparison_notes,
    config_diff,
    config_rows,
)
from ragjury.analysis.stats import ConfidenceInterval
from ragjury.dashboard.runs import (
    RunInfo,
    db_path,
    gate_config_path,
    load_runs,
    load_snapshot,
    store_stamp,
)
from ragjury.gate.check import metric_name
from ragjury.gate.config import GateConfigError, load_gate_config

_VERDICT = {
    "better": ":green[**better**]",
    "worse": ":red[**worse**]",
    "no significant change": ":gray[no significant change]",
    "not comparable": ":gray[not comparable]",
}
_COLOURS = {"better": "#2e7d32", "worse": "#c62828", "no significant change": "#9e9e9e"}


def significance_level(config_path: Path | None = None) -> float:
    """The gate's alpha, so the dashboard and the gate agree; 0.05 without a gate config."""
    try:
        return load_gate_config(config_path or gate_config_path()).alpha
    except GateConfigError:
        return DEFAULT_ALPHA


def _name(metric: str, a_k: int, b_k: int) -> str:
    if metric == "recall" and a_k != b_k:
        return "Recall@k"
    return metric_name(metric, a_k)


def _mean(ci: ConfidenceInterval | None) -> str:
    return "n/a" if ci is None else f"{ci.mean:.3f}"


def _p(value: float | None) -> str:
    if value is None:
        return "n/a"
    return "<0.001" if value < 0.001 else f"{value:.3f}"


def _change(delta: MetricDelta) -> str:
    c = delta.change
    if c is None:
        return "n/a"
    text = f"{c.mean:+.3f} [{c.low:+.3f}, {c.high:+.3f}]"
    colour = {"better": "green", "worse": "red"}.get(delta.verdict)
    return f":{colour}[{text}]" if colour else text


def _seconds(ms: float | None) -> str:
    return "n/a" if ms is None else f"{ms / 1000:.1f} s"


def metrics_table(deltas: Sequence[MetricDelta], latency: LatencyDelta, a_k: int, b_k: int) -> str:
    """The comparison as a Markdown table, one row per metric and one for latency."""
    lines = [
        "| Metric | Run A | Run B | Change B - A [95% CI] | p | Questions | Result |",
        "|---|---|---|---|---|---|---|",
    ]
    for d in deltas:
        lines.append(
            f"| {_name(d.metric, a_k, b_k)} | {_mean(d.a)} | {_mean(d.b)} | {_change(d)} "
            f"| {_p(d.p_value)} | {d.paired} | {_VERDICT[d.verdict]} |"
        )
    if latency.change is None:
        change, result = "n/a", ":gray[not comparable: answers came from the LLM cache]"
    else:
        change, result = f"{latency.change:+.0%}", ":gray[not tested]"
    lines.append(
        f"| p95 latency | {_seconds(latency.a)} | {_seconds(latency.b)} | {change} | n/a | n/a "
        f"| {result} |"
    )
    return "\n".join(lines)


def change_chart(deltas: Sequence[MetricDelta], a_k: int, b_k: int) -> alt.LayerChart:
    """Each metric's change with its 95% CI as a bar, coloured by verdict, around zero."""
    rows = [
        {
            "metric": _name(d.metric, a_k, b_k),
            "change": d.change.mean,
            "low": d.change.low,
            "high": d.change.high,
            "result": d.verdict,
        }
        for d in deltas
        if d.change is not None
    ]
    order = [str(row["metric"]) for row in rows]
    colour = alt.Color(
        "result:N",
        title="Result",
        scale=alt.Scale(domain=list(_COLOURS), range=list(_COLOURS.values())),
    )
    base = alt.Chart(alt.InlineData(values=rows)).encode(
        y=alt.Y("metric:N", sort=order, title=None, axis=alt.Axis(labelLimit=250))
    )
    bars = base.mark_rule(strokeWidth=3).encode(
        x=alt.X("low:Q", title="Change, run B - run A (95% CI)"), x2="high:Q", color=colour
    )
    points = base.mark_point(filled=True, size=90).encode(
        x="change:Q",
        color=colour,
        tooltip=[
            alt.Tooltip("metric:N", title="Metric"),
            alt.Tooltip("change:Q", title="Change", format="+.3f"),
            alt.Tooltip("low:Q", title="CI low", format="+.3f"),
            alt.Tooltip("high:Q", title="CI high", format="+.3f"),
            alt.Tooltip("result:N", title="Result"),
        ],
    )
    zero = alt.Chart(alt.InlineData(values=[{"x": 0}])).mark_rule(strokeDash=[4, 4]).encode(x="x:Q")
    chart = alt.layer(zero, bars, points).properties(height=40 * max(len(rows), 1) + 40)
    return cast("alt.LayerChart", chart)


def summary(deltas: Sequence[MetricDelta], a_k: int, b_k: int) -> tuple[str, str]:
    """A one-line verdict and its kind.

    The kind is ``error`` if anything got worse, else ``success`` if something got better,
    else ``info``.
    """
    better = [_name(d.metric, a_k, b_k) for d in deltas if d.verdict == "better"]
    worse = [_name(d.metric, a_k, b_k) for d in deltas if d.verdict == "worse"]
    parts = []
    if better:
        parts.append(f"significantly better on {', '.join(better)}")
    if worse:
        parts.append(f"significantly worse on {', '.join(worse)}")
    if not parts:
        return "No metric changed significantly between run A and run B.", "info"
    return f"Run B is {' and '.join(parts)}.", "error" if worse else "success"


def _setting(value: Any) -> str:
    if value is None:
        return "—"
    return f"`{value}`"


def config_table(rows: Sequence[tuple[str, Any, Any]]) -> str:
    """Config settings as a Markdown table: setting, run A, run B."""
    lines = ["| Setting | Run A | Run B |", "|---|---|---|"]
    lines += [f"| `{key}` | {_setting(a)} | {_setting(b)} |" for key, a, b in rows]
    return "\n".join(lines)


def _pick(runs: Sequence[RunInfo]) -> tuple[RunInfo, RunInfo]:
    left, right = st.columns(2)
    with left:
        a = st.selectbox(
            "Run A (before)", runs, index=1, format_func=lambda r: r.label, key="compare_a"
        )
    with right:
        b = st.selectbox(
            "Run B (after)", runs, index=0, format_func=lambda r: r.label, key="compare_b"
        )
    assert a is not None and b is not None  # the list has at least two runs
    return a, b


def _describe(run: RunInfo) -> str:
    return (
        f"Config `{run.config_name}` · {run.n_questions} questions · "
        f"judged by {run.judge_model or 'nobody yet'}"
    )


def render() -> None:
    """Draw the page."""
    st.title("Compare runs")
    path = db_path()
    stamp = store_stamp(path)
    runs = load_runs(str(path), stamp)
    if len(runs) < 2:
        st.info(
            f"Comparing needs two completed runs in `{path}`; there are {len(runs)}. "
            "Start one with `ragjury run --judge`.",
            icon=":material/info:",
        )
        return
    run_a, run_b = _pick(runs)
    left, right = st.columns(2)
    left.caption(_describe(run_a))
    right.caption(_describe(run_b))
    if run_a.id == run_b.id:
        st.info("Pick two different runs.", icon=":material/info:")
        return

    a = load_snapshot(str(path), stamp, run_a.id)
    b = load_snapshot(str(path), stamp, run_b.id)
    alpha = significance_level()
    deltas = compare_runs(a, b, alpha)
    for note in comparison_notes(a, b):
        st.warning(note, icon=":material/warning:")

    text, kind = summary(deltas, a.k, b.k)
    {"error": st.error, "success": st.success, "info": st.info}[kind](text)

    st.subheader("Metrics")
    st.markdown(metrics_table(deltas, compare_latency(a, b), a.k, b.k))
    st.caption(
        "Change is run B minus run A on the questions both scored, with a bootstrap 95% CI. "
        "Better or worse means a two-sided paired permutation test found the change "
        f"significant (p < {alpha:g}); near the edge the CI and the test can disagree, and the "
        "result follows the test. The gate tests drops one-sided, so it can flag a drop this "
        "page calls not significant."
    )
    if any(d.change is not None for d in deltas):
        st.altair_chart(change_chart(deltas, a.k, b.k), width="stretch")

    st.subheader("Config")
    if run_a.config_hash == run_b.config_hash:
        st.success(
            f"Same pipeline settings (config hash `{run_a.config_hash[:12]}`).",
            icon=":material/check:",
        )
    else:
        diff = config_diff(run_a.config_json, run_b.config_json)
        st.markdown(f"{len(diff)} setting{'s differ' if len(diff) != 1 else ' differs'}:")
        st.markdown(config_table(diff))
    with st.expander("All settings"):
        st.markdown(config_table(config_rows(run_a.config_json, run_b.config_json)))
