"""Pareto page: which runs give the best correctness for their cost and for their latency.

Every completed run is a point: correctness pass rate against estimated cost per 100
questions, and against p95 latency. The runs no other run beats on both axes form the
Pareto front, drawn as a line. Cost is the generator's tokens at a reference list price
(``configs/prices.yaml``); latency counts only answers really generated, so runs served
mostly from the LLM cache have none.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

import altair as alt
import streamlit as st

from ragjury.analysis.cost import Price, cost_per_100
from ragjury.analysis.pareto import Point, pareto_front
from ragjury.dashboard.runs import (
    RunInfo,
    db_path,
    file_stamp,
    load_reference_price,
    load_runs,
    load_snapshot,
    load_tokens,
    metric_mean,
    p95_latency,
    prices_path,
    store_stamp,
)

FRONT_COLOUR = "#257de0"
OTHER_COLOUR = "#9e9e9e"


@dataclass(frozen=True, slots=True)
class RunRow:
    """One run's position on both planes.

    Attributes:
        run: The run.
        correctness: Pass rate on the questions the docs answer; ``None`` if not judged.
        cost: Estimated US dollars per 100 questions; ``None`` without a price or tokens.
        p95_s: p95 latency in seconds; ``None`` when most answers came from the cache.
    """

    run: RunInfo
    correctness: float | None
    cost: float | None
    p95_s: float | None


def significant(value: float, digits: int = 3) -> float:
    """``value`` rounded to ``digits`` significant figures."""
    if value == 0:
        return 0.0
    return round(value, digits - 1 - math.floor(math.log10(abs(value))))


def front_ids(rows: Sequence[RunRow], axis: str) -> set[str]:
    """Ids of the runs on the Pareto front for ``axis`` (``cost`` or ``p95_s``)."""
    # Rounded so that a few tokens' or milliseconds' difference does not decide the front.
    points = [
        Point(row.run.id, significant(value), row.correctness)
        for row in rows
        if (value := getattr(row, axis)) is not None and row.correctness is not None
    ]
    return {point.key for point in pareto_front(points)}


def chart_rows(rows: Sequence[RunRow], axis: str) -> list[dict[str, Any]]:
    """The plotted points of one plane, with a front flag, cheapest first."""
    front = front_ids(rows, axis)
    plotted = [
        {
            "run": row.run.id,
            "config": row.run.config_name,
            "x": getattr(row, axis),
            "correctness": row.correctness,
            "front": row.run.id in front,
            "group": "Pareto front" if row.run.id in front else "Beaten on both",
        }
        for row in rows
        if getattr(row, axis) is not None and row.correctness is not None
    ]
    return sorted(plotted, key=lambda r: (r["x"], -r["correctness"], r["run"]))


def scatter(points: Sequence[dict[str, Any]], *, x_title: str, x_format: str) -> alt.LayerChart:
    """Correctness against one cost, with the front joined by a line and labelled."""
    data = alt.InlineData(values=list(points))
    x = alt.X(
        "x:Q", title=x_title, scale=alt.Scale(zero=False, nice=True), axis=alt.Axis(format=x_format)
    )
    y = alt.Y(
        "correctness:Q",
        title="Correctness pass rate",
        scale=alt.Scale(zero=False, nice=True),
        axis=alt.Axis(format=".0%"),
    )
    tooltip = [
        alt.Tooltip("run:N", title="Run"),
        alt.Tooltip("config:N", title="Config"),
        alt.Tooltip("x:Q", title=x_title, format=x_format),
        alt.Tooltip("correctness:Q", title="Correctness", format=".1%"),
        alt.Tooltip("group:N", title="Position"),
    ]
    base = alt.Chart(data).encode(x=x, y=y)
    front = base.transform_filter("datum.front")
    line = front.mark_line(color=FRONT_COLOUR, strokeWidth=2, interpolate="step-after")
    dots = base.mark_point(size=110, strokeWidth=2, filled=True, opacity=1).encode(
        color=alt.Color(
            "group:N",
            title=None,
            scale=alt.Scale(
                domain=["Pareto front", "Beaten on both"], range=[FRONT_COLOUR, OTHER_COLOUR]
            ),
            legend=alt.Legend(orient="bottom"),
        ),
        shape=alt.Shape(
            "group:N",
            scale=alt.Scale(domain=["Pareto front", "Beaten on both"], range=["circle", "square"]),
            legend=None,
        ),
        tooltip=tooltip,
    )
    labels = front.mark_text(align="left", dx=8, dy=-8, fontSize=12).encode(text="config:N")
    return cast("alt.LayerChart", alt.layer(line, dots, labels).properties(height=340))


def table_rows(rows: Sequence[RunRow]) -> list[dict[str, Any]]:
    """One table row per run, with ✓ on the runs on each front."""
    cost_front, latency_front = front_ids(rows, "cost"), front_ids(rows, "p95_s")
    return [
        {
            "Run": row.run.label,
            "Config": row.run.config_name,
            "Correctness": row.correctness,
            "Cost / 100 Qs": row.cost,
            "p95 latency (s)": row.p95_s,
            "Front (cost)": "✓" if row.run.id in cost_front else "",
            "Front (latency)": "✓" if row.run.id in latency_front else "",
        }
        for row in rows
    ]


def missing_note(rows: Sequence[RunRow], axis: str) -> str | None:
    """Why some runs are not on a plane, or ``None`` when every run is."""
    retrieval = sum(row.run.mode == "retrieval" for row in rows)
    unjudged = sum(row.correctness is None and row.run.mode != "retrieval" for row in rows)
    unmeasured = sum(row.correctness is not None and getattr(row, axis) is None for row in rows)
    parts = []
    if retrieval:
        parts.append(f"{retrieval} retrieval-only (no answers to score)")
    if unjudged:
        parts.append(f"{unjudged} not judged yet")
    if unmeasured:
        reason = (
            "mostly answered from the LLM cache, so their latency was not measured"
            if axis == "p95_s"
            else "without token counts"
        )
        parts.append(f"{unmeasured} {reason}")
    if not parts:
        return None
    return "Not plotted: " + "; ".join(parts) + "."


def _rows(runs: Sequence[RunInfo], price: Price | None) -> list[RunRow]:
    path, stamp = str(db_path()), store_stamp(db_path())
    rows = []
    for run in runs:
        snapshot = load_snapshot(path, stamp, run.id)
        latency = p95_latency(snapshot)
        rows.append(
            RunRow(
                run=run,
                correctness=metric_mean(snapshot, "correctness"),
                cost=cost_per_100(load_tokens(path, stamp, run.id), price) if price else None,
                p95_s=latency / 1000 if latency is not None else None,
            )
        )
    return rows


def _plane(rows: Sequence[RunRow], axis: str, title: str, x_title: str, x_format: str) -> None:
    st.subheader(title)
    points = chart_rows(rows, axis)
    if points:
        st.altair_chart(scatter(points, x_title=x_title, x_format=x_format), width="stretch")
    else:
        st.info("No run has both a correctness score and this measure.", icon=":material/info:")
    note = missing_note(rows, axis)
    if note:
        st.caption(note)


def render() -> None:
    """Draw the page."""
    st.title("Pareto")
    path = db_path()
    runs = load_runs(str(path), store_stamp(path))
    if not runs:
        st.info(
            f"No completed runs in `{path}` yet. Start one with `ragjury run --judge`.",
            icon=":material/info:",
        )
        return
    prices = prices_path()
    loaded = load_reference_price(str(prices), file_stamp(prices))
    price = loaded if isinstance(loaded, Price) else None
    if price is None:
        st.warning(f"Costs are not shown: {loaded}", icon=":material/warning:")
    else:
        st.caption(
            f"Cost is an estimate: each run's generator tokens at the list price of "
            f"{price.model} (${price.input_per_million:g} per million tokens in, "
            f"${price.output_per_million:g} out; [source]({price.source}), checked "
            f"{price.checked:%d %b %Y}). Runs are free locally; cached answers count at full "
            "price."
        )
    rows = _rows(runs, price)
    left, right = st.columns(2)
    with left:
        _plane(rows, "cost", "Correctness vs cost", "Est. cost per 100 questions (USD)", "$.4f")
    with right:
        _plane(rows, "p95_s", "Correctness vs p95 latency", "p95 latency (s)", ".1f")
    st.subheader("All runs")
    st.dataframe(
        table_rows(rows),
        hide_index=True,
        width="stretch",
        column_config={
            "Correctness": st.column_config.NumberColumn(format="percent"),
            "Cost / 100 Qs": st.column_config.NumberColumn(format="$%.4f"),
            "p95 latency (s)": st.column_config.NumberColumn(format="%.1f"),
        },
    )
    st.caption(
        "A run is on the front when no other run is at least as correct for no more cost "
        "and better on one of the two; costs and latencies are compared to 3 significant "
        "figures. Correctness is the pass rate on the "
        "questions the docs answer."
    )
