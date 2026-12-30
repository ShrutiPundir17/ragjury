"""Slices page: where a run is weak, by question type or difficulty.

A heatmap shows each gated metric (columns) per slice of the golden set (rows) for one run,
and names the weakest cell. Pick a second run to colour the change instead, run B minus
run A. It only reads the run store and, to slice by difficulty, the golden set.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast, get_args

import altair as alt
import streamlit as st

from ragjury.analysis.regressions import Outcome
from ragjury.analysis.slices import Cell, CellChange, slice_changes, slice_scores, weakest
from ragjury.dashboard.components.runs import describe
from ragjury.dashboard.runs import (
    RunInfo,
    db_path,
    file_stamp,
    load_outcomes,
    load_questions,
    load_runs,
    store_stamp,
)
from ragjury.datagen.schema import Difficulty, GoldenQuestion, QuestionType

NAMES = {
    "recall": "Recall@k",
    "faithfulness": "Faithfulness",
    "correctness": "Correctness (pass rate)",
    "refusal": "Refusal accuracy",
}
SLICES = {"type": "Question type", "difficulty": "Difficulty"}
_CELL_PX = 44


def grouper(
    slice_by: str, questions: Mapping[str, GoldenQuestion]
) -> tuple[Callable[[Outcome], str | None], list[str]]:
    """How to slice questions, and the preferred slice order."""
    if slice_by == "difficulty":

        def difficulty(outcome: Outcome) -> str | None:
            question = questions.get(outcome.question_id)
            return question.difficulty if question else None

        return difficulty, list(get_args(Difficulty))
    return (lambda outcome: outcome.question_type), list(get_args(QuestionType))


def group_sizes(
    outcomes: Mapping[str, Outcome], group_of: Callable[[Outcome], str | None]
) -> Counter[str]:
    """Questions per slice."""
    return Counter(g for o in outcomes.values() if (g := group_of(o)) is not None)


def _label(group: str, sizes: Mapping[str, int]) -> str:
    return f"{group} ({sizes.get(group, 0)})"


def score_rows(cells: Sequence[Cell], sizes: Mapping[str, int]) -> list[dict[str, Any]]:
    """Heatmap rows for one run's cells."""
    return [
        {
            "slice": _label(c.group, sizes),
            "metric": NAMES[c.metric],
            "value": c.mean,
            "label": "—" if c.mean is None else f"{c.mean:.2f}",
            "n": c.n,
        }
        for c in cells
    ]


def change_rows(changes: Sequence[CellChange], sizes: Mapping[str, int]) -> list[dict[str, Any]]:
    """Heatmap rows for the change of each cell from run A to run B."""
    return [
        {
            "slice": _label(c.group, sizes),
            "metric": NAMES[c.metric],
            "value": c.change,
            "label": "—" if c.change is None else f"{c.change:+.2f}",
            "before": "—" if c.before is None else f"{c.before:.2f}",
            "after": "—" if c.after is None else f"{c.after:.2f}",
            "n": c.n_after,
        }
        for c in changes
    ]


def _is_dark(value: float | None, *, diverging: bool, reach: float) -> bool:
    if value is None:
        return False
    if diverging:
        return abs(value) > 0.6 * reach
    return value < 0.15 or value > 0.85


def heatmap(rows: Sequence[dict[str, Any]], *, diverging: bool) -> alt.LayerChart:
    """A heatmap with slices down and metrics across.

    Scores run red (0) to green (1); changes run red (worse) through yellow to green
    (better). Cells without data are grey.
    """
    slices = list(dict.fromkeys(str(r["slice"]) for r in rows))
    metrics = list(dict.fromkeys(str(r["metric"]) for r in rows))
    reach = max([abs(float(r["value"])) for r in rows if r["value"] is not None] + [0.1])
    # White text on the darkest cells, black elsewhere.
    rows = [{**r, "dark": _is_dark(r["value"], diverging=diverging, reach=reach)} for r in rows]
    if diverging:
        scale = alt.Scale(scheme="redyellowgreen", domain=[-reach, reach], domainMid=0)
        title = "Change, B - A"
        tooltip = [
            alt.Tooltip("slice:N", title="Slice"),
            alt.Tooltip("metric:N", title="Metric"),
            alt.Tooltip("before:N", title="Run A"),
            alt.Tooltip("after:N", title="Run B"),
            alt.Tooltip("label:N", title="Change"),
            alt.Tooltip("n:Q", title="Questions (run B)"),
        ]
    else:
        scale = alt.Scale(scheme="redyellowgreen", domain=[0, 1])
        title = "Score"
        tooltip = [
            alt.Tooltip("slice:N", title="Slice"),
            alt.Tooltip("metric:N", title="Metric"),
            alt.Tooltip("label:N", title="Score"),
            alt.Tooltip("n:Q", title="Questions"),
        ]
    base = alt.Chart(alt.InlineData(values=list(rows))).encode(
        x=alt.X(
            "metric:N",
            sort=metrics,
            title=None,
            axis=alt.Axis(orient="top", labelAngle=0, labelLimit=250),
        ),
        y=alt.Y("slice:N", sort=slices, title=None, axis=alt.Axis(labelLimit=250)),
        tooltip=tooltip,
    )
    empty = base.mark_rect(color="#eeeeee").transform_filter("datum.value === null")
    filled = (
        base.mark_rect()
        .encode(color=alt.Color("value:Q", scale=scale, title=title))
        .transform_filter("datum.value !== null")
    )
    text = base.mark_text(fontSize=14).encode(
        text="label:N",
        color=alt.condition("datum.dark", alt.value("white"), alt.value("black")),
    )
    chart = alt.layer(empty, filled, text).properties(height=_CELL_PX * len(slices) + 30)
    return cast("alt.LayerChart", chart)


def render() -> None:
    """Draw the page."""
    st.title("Slices")
    path = db_path()
    stamp = store_stamp(path)
    runs = load_runs(str(path), stamp)
    if not runs:
        st.info(
            f"No completed runs in `{path}` yet. Start one with `ragjury run --judge`.",
            icon=":material/info:",
        )
        return
    left, middle, right = st.columns([2, 2, 1])
    with left:
        run = st.selectbox("Run", runs, format_func=lambda r: r.label, key="slices_run")
        assert run is not None
        st.caption(describe(run))
    with middle:
        other: RunInfo | None = st.selectbox(
            "Compare with (optional)",
            [None, *runs],
            format_func=lambda r: "—" if r is None else r.label,
            key="slices_other",
            help="Colour each cell by its change from this run (A) to the run picked here (B).",
        )
        if other is not None:
            st.caption(describe(other))
    with right:
        slice_by = st.radio(
            "Slice by", list(SLICES), format_func=SLICES.__getitem__, key="slices_by"
        )

    dataset = Path(run.dataset_path)
    questions = (
        load_questions(str(dataset), file_stamp(dataset)) if slice_by == "difficulty" else {}
    )
    if slice_by == "difficulty" and not questions:
        st.warning(
            f"Slicing by difficulty needs the run's golden set, `{dataset}`, which cannot be read.",
            icon=":material/warning:",
        )
        return
    group_of, order = grouper(slice_by or "type", questions)
    outcomes = load_outcomes(str(path), stamp, run.id)
    cells = slice_scores(outcomes, group_of, order)

    if other is None or other.id == run.id:
        sizes = group_sizes(outcomes, group_of)
        low = weakest(cells)
        if low is not None:
            st.info(
                f"Weakest: **{NAMES[low.metric]}** on **{low.group}** questions, "
                f"{low.mean:.2f} over {low.n}.",
                icon=":material/troubleshoot:",
            )
        st.altair_chart(heatmap(score_rows(cells, sizes), diverging=False), width="stretch")
    else:
        other_outcomes = load_outcomes(str(path), stamp, other.id)
        if slice_by == "difficulty":
            other_dataset = Path(other.dataset_path)
            questions = {
                **questions,
                **load_questions(str(other_dataset), file_stamp(other_dataset)),
            }
            group_of, order = grouper("difficulty", questions)
        changes = slice_changes(cells, slice_scores(other_outcomes, group_of, order))
        sizes = group_sizes(other_outcomes, group_of)
        st.altair_chart(heatmap(change_rows(changes, sizes), diverging=True), width="stretch")
        st.caption(
            "Each cell is run B's mean minus run A's over all the questions each run scored "
            "in that slice; use the Compare page for significance tests."
        )
    st.caption(
        "Recall@k is over questions with gold passages, faithfulness over judged answers, "
        "correctness is the pass rate over questions the docs answer, and refusal accuracy is "
        "over questions that should be declined, so some cells are empty by design. Row "
        "labels give the questions in each slice. A cell needs 3 questions to count as weakest."
    )
