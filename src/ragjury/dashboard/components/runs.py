"""Run pickers shared by the pages that compare two runs."""

from __future__ import annotations

from collections.abc import Sequence

import streamlit as st

from ragjury.dashboard.runs import RunInfo


def describe(run: RunInfo) -> str:
    """One line on a run: config, size and judge."""
    if run.mode == "retrieval":
        return (
            f"Config `{run.config_name}` · {run.n_questions} questions · retrieval only, no answers"
        )
    return (
        f"Config `{run.config_name}` · {run.n_questions} questions · "
        f"judged by {run.judge_model or 'nobody yet'}"
    )


def pick_two_runs(runs: Sequence[RunInfo], key: str) -> tuple[RunInfo, RunInfo]:
    """Two pickers side by side, run A (before) and run B (after), each with a caption.

    Run A defaults to the second-newest run and run B to the newest. ``runs`` must hold at
    least two runs, newest first; ``key`` keeps each page's choices apart.
    """
    left, right = st.columns(2)
    with left:
        a = st.selectbox(
            "Run A (before)", runs, index=1, format_func=lambda r: r.label, key=f"{key}_a"
        )
        assert a is not None
        st.caption(describe(a))
    with right:
        b = st.selectbox(
            "Run B (after)", runs, index=0, format_func=lambda r: r.label, key=f"{key}_b"
        )
        assert b is not None
        st.caption(describe(b))
    return a, b
