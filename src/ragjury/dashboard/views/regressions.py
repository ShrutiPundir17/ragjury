"""Regressions page: the questions that got worse from run A to run B.

It lists every question whose result went from pass to fail on some metric, the biggest
score drop first, and can also show smaller drops or the questions that were fixed. Click a
row to see both runs' answers, the judge's reasoning for that metric and the retrieved
chunks. It only reads the run store and the golden set.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import streamlit as st

from ragjury.analysis.regressions import FIX, METRICS, REGRESSION, Change, question_changes
from ragjury.dashboard.components.runs import pick_two_runs
from ragjury.dashboard.components.text import literal_markdown
from ragjury.dashboard.runs import (
    QuestionDetail,
    RunInfo,
    db_path,
    file_stamp,
    load_detail,
    load_outcomes,
    load_questions,
    load_runs,
    store_stamp,
)
from ragjury.datagen.schema import GoldenQuestion

NAMES = {
    "recall": "Recall@k",
    "faithfulness": "Faithfulness",
    "correctness": "Correctness",
    "refusal": "Refusal",
}
SHOW = {
    "regressions": "Pass → fail",
    "drops": "Every drop",
    "fixes": "Fail → pass",
}
_QUESTION_CHARS = 90


def select_changes(changes: Sequence[Change], show: str, metrics: Sequence[str]) -> list[Change]:
    """The changes to list, on ``metrics`` only.

    ``show`` is ``regressions`` (pass → fail), ``drops`` (any lower score) or ``fixes``
    (fail → pass, biggest gain first).
    """
    picked = [c for c in changes if c.metric in metrics]
    if show == "regressions":
        return [c for c in picked if c.kind == REGRESSION]
    if show == "drops":
        return [c for c in picked if c.drop > 0]
    return [c for c in reversed(picked) if c.kind == FIX]


def table_rows(
    changes: Sequence[Change], questions: dict[str, GoldenQuestion]
) -> list[dict[str, str]]:
    """One table row per change."""
    rows = []
    for c in changes:
        question = questions.get(c.question_id)
        text = question.question if question else ""
        if len(text) > _QUESTION_CHARS:
            text = text[: _QUESTION_CHARS - 1] + "…"
        rows.append(
            {
                "question": c.question_id,
                "type": c.question_type,
                "metric": NAMES[c.metric],
                "run A": c.before,
                "run B": c.after,
                "change": f"{-c.drop:+.2f}",
                "text": text,
            }
        )
    return rows


def _answer(detail: QuestionDetail | None) -> str:
    if detail is None:
        return "_Not in this run._"
    if detail.error:
        return f"_Failed: {literal_markdown(detail.error)}_"
    if detail.answer is None:
        return "_No answer._"
    # Answers are the model's own Markdown (lists, code blocks), shown as the Label page does.
    prefix = "_Declined:_ " if detail.refused else ""
    return prefix + detail.answer


def _side(
    title: str, value: str, metric: str, detail: QuestionDetail | None, other: QuestionDetail | None
) -> None:
    st.markdown(f"**{title}** · {NAMES[metric]}: **{value}**")
    st.markdown(_answer(detail))
    if detail is None:
        return
    verdict = detail.verdicts.get(metric)
    if verdict is not None:
        reasoning = verdict.error or verdict.reasoning or "No reasoning given."
        st.caption(f"Judge: {literal_markdown(reasoning)}")
    if metric == "recall":
        others = set(other.retrieved_ids) if other else set()
        chunks = [
            f"`{chunk}`" + ("" if chunk in others else " :orange[(only here)]")
            for chunk in detail.retrieved_ids
        ]
        st.caption("Retrieved: " + (", ".join(chunks) if chunks else "nothing"))


def _detail(
    change: Change, run_a: RunInfo, run_b: RunInfo, question: GoldenQuestion | None
) -> None:
    path, stamp = str(db_path()), store_stamp(db_path())
    before = load_detail(path, stamp, run_a.id, change.question_id)
    after = load_detail(path, stamp, run_b.id, change.question_id)
    with st.container(border=True):
        st.markdown(f"#### `{change.question_id}` · {change.question_type}")
        if question is not None:
            st.markdown(literal_markdown(question.question))
            with st.expander("Expected answer"):
                st.markdown(literal_markdown(question.expected_answer))
            if change.metric == "recall" and question.gold_doc_ids:
                docs = ", ".join(f"`{d}`" for d in question.gold_doc_ids)
                st.caption(f"Gold documents: {docs}")
        left, right = st.columns(2)
        with left:
            _side("Run A", change.before, change.metric, before, after)
        with right:
            _side("Run B", change.after, change.metric, after, before)


def render() -> None:
    """Draw the page."""
    st.title("Regressions")
    path = db_path()
    stamp = store_stamp(path)
    runs = load_runs(str(path), stamp)
    if len(runs) < 2:
        st.info(
            f"Finding regressions needs two completed runs in `{path}`; there are {len(runs)}. "
            "Start one with `ragjury run --judge`.",
            icon=":material/info:",
        )
        return
    run_a, run_b = pick_two_runs(runs, key="regressions")
    # The filters are drawn before any early return, so they keep their values while the
    # two pickers briefly name the same run (e.g. when swapping runs).
    counts = st.container()
    left, right = st.columns([1, 2])
    with left:
        show = st.radio(
            "Show",
            list(SHOW),
            format_func=SHOW.__getitem__,
            horizontal=True,
            key="regressions_show",
        )
    with right:
        metrics = st.multiselect(
            "Metrics",
            list(METRICS),
            default=list(METRICS),
            format_func=NAMES.__getitem__,
            key="regressions_metrics",
        )
    if run_a.id == run_b.id:
        counts.info("Pick two different runs.", icon=":material/info:")
        return

    changes = question_changes(
        load_outcomes(str(path), stamp, run_a.id), load_outcomes(str(path), stamp, run_b.id)
    )
    tiles = counts.columns(3)
    tiles[0].metric(
        "Pass → fail",
        sum(c.kind == REGRESSION for c in changes),
        border=True,
        help="Question-metric pairs that passed in run A and fail in run B.",
    )
    tiles[1].metric(
        "Fail → pass",
        sum(c.kind == FIX for c in changes),
        border=True,
        help="Question-metric pairs that failed in run A and pass in run B.",
    )
    tiles[2].metric(
        "Other drops",
        sum(c.kind == "lower" for c in changes),
        border=True,
        help="Scores that fell without crossing the pass line, e.g. pass to partial is "
        "a regression but faithfulness 1.0 to 0.9 is only a drop.",
    )

    shown = select_changes(changes, show or "regressions", metrics)
    if not shown:
        message = {
            "regressions": "No question went from pass to fail.",
            "drops": "No score dropped.",
            "fixes": "No question went from fail to pass.",
        }[show or "regressions"]
        st.success(message, icon=":material/check:")
        return

    dataset = Path(run_b.dataset_path or run_a.dataset_path)
    questions = load_questions(str(dataset), file_stamp(dataset))
    event = st.dataframe(
        table_rows(shown, questions),
        hide_index=True,
        width="stretch",
        on_select="rerun",
        selection_mode="single-row",
        key=f"regressions_table_{show}_{'-'.join(metrics)}",
    )
    st.caption(
        "Pass rules: recall passes when a gold passage is retrieved, faithfulness at 0.8 or "
        "above, correctness on a pass verdict (partial counts 0.5), refusal when declined "
        "correctly. Change is run B minus run A."
    )
    rows = event.selection.rows if event else []
    if rows:
        change = shown[rows[0]]
        _detail(change, run_a, run_b, questions.get(change.question_id))
    else:
        st.caption("Click a row to compare the two answers.")
