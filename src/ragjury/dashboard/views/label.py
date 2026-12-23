"""Label page: give your own verdicts on the calibration answers, blind to the judge.

Each label is appended to ``human_labels.jsonl`` as soon as it is saved. The page never
shows the judge's scores or where an answer came from (baseline or weak run), so the
labels stay independent. The logic lives in `ragjury.datagen.labels`; this module only
draws it.
"""

from __future__ import annotations

import os
from importlib.resources import files
from pathlib import Path
from typing import get_args

import streamlit as st

from ragjury.dashboard.components.text import literal_markdown
from ragjury.datagen.labels import (
    DEFAULT_LABELS_DIR,
    CalibrationItem,
    CorrectnessLabel,
    FaithfulnessLabel,
    HumanLabel,
    LabelLog,
    LabelPaths,
    RelevanceLabel,
    read_items,
)
from ragjury.datagen.review import default_reviewer
from ragjury.exceptions import RAGJuryError

_FAITHFULNESS: tuple[FaithfulnessLabel, ...] = get_args(FaithfulnessLabel)
_RELEVANCE: tuple[RelevanceLabel, ...] = get_args(RelevanceLabel)
_CORRECTNESS: tuple[CorrectnessLabel, ...] = get_args(CorrectnessLabel)
_RELEVANCE_TEXT = {3: "3: addresses it fully", 2: "2: partly", 1: "1: does not address it"}
_SHOW = ("unlabelled", "labelled", "all")
_SPLITS = {"all": None, "tuning": "tuning", "held out": "heldout"}


def label_paths() -> LabelPaths:
    """``RAGJURY_LABELS_DIR``, else the default labels folder."""
    return LabelPaths.in_dir(Path(os.environ.get("RAGJURY_LABELS_DIR") or DEFAULT_LABELS_DIR))


def guide_text() -> str:
    """The labelling guide shipped with the package."""
    return files("ragjury.dashboard.guides").joinpath("labelling.md").read_text("utf-8")


def render() -> None:
    """Draw the Label page."""
    st.title("Label answers for judge calibration")
    flash = st.session_state.pop("label_flash", None)
    if flash:
        st.success(flash)
    paths = label_paths()
    if not paths.calibration_set.exists():
        st.error(
            f"No calibration set at `{paths.calibration_set}`. Draw one first with "
            "`ragjury labels sample --baseline <run> --weak <run>`."
        )
        return
    try:
        items = read_items(paths.calibration_set)
        log = LabelLog.read(paths.labels)
    except RAGJuryError as error:
        st.error(str(error))
        return

    with st.expander("Labelling guide: read it before you start"):
        st.markdown(guide_text())
    labeller = _sidebar_labeller()
    round_ = int(st.sidebar.number_input("Round", min_value=1, value=1, key="label_round"))
    show = st.sidebar.radio("Show", _SHOW, key="label_show")
    split = _SPLITS[st.sidebar.radio("Split", tuple(_SPLITS), key="label_split")]
    done = log.current(round_)
    _progress(items, done, round_)

    queue = [
        item
        for item in items
        if (show == "all" or (item.id in done) == (show == "labelled"))
        and (split is None or item.split == split)
    ]
    if not queue:
        scope = (
            "every item" if split is None else f"every {split.replace('heldout', 'held-out')} item"
        )
        st.success(f"Nothing to show: {scope} has a round {round_} label.")
        return
    position = _navigate(len(queue))
    item = queue[position]
    _show_item(item, done.get(item.id))
    _label_form(item, done.get(item.id), log, paths, labeller, round_)


def _sidebar_labeller() -> str:
    if "label_labeller" not in st.session_state:
        st.session_state["label_labeller"] = default_reviewer()
    name: str = st.sidebar.text_input("Labeller", key="label_labeller")
    if not name.strip():
        st.sidebar.warning("Enter your name: it is stored with every label.")
    return name.strip()


def _progress(items: list[CalibrationItem], done: dict[str, HumanLabel], round_: int) -> None:
    for split, title in (("tuning", "Tuning"), ("heldout", "Held out")):
        of_split = [i for i in items if i.split == split]
        labelled = sum(i.id in done for i in of_split)
        st.sidebar.caption(f"{title}: {labelled} / {len(of_split)} labelled")
    total = sum(i.id in done for i in items)
    st.progress(total / len(items), text=f"Round {round_}: {total} of {len(items)} labelled")


def _move(step: int) -> None:
    """Click callback: runs before the page is drawn, so buttons see the new position."""
    st.session_state["label_position"] = int(st.session_state.get("label_position", 0)) + step


def _navigate(count: int) -> int:
    position = max(0, min(int(st.session_state.get("label_position", 0)), count - 1))
    st.session_state["label_position"] = position
    left, middle, right = st.columns([1, 2, 1])
    left.button("◀ Previous", disabled=position == 0, width="stretch", on_click=_move, args=(-1,))
    right.button(
        "Next ▶", disabled=position >= count - 1, width="stretch", on_click=_move, args=(1,)
    )
    middle.markdown(
        f"<div style='text-align:center'>Item {position + 1} of {count}</div>",
        unsafe_allow_html=True,
    )
    return position


def _show_item(item: CalibrationItem, label: HumanLabel | None) -> None:
    st.subheader(literal_markdown(item.question), anchor=False)
    kind = "answerable" if item.answerable else "not answerable from the docs"
    status = "labelled" if label else "not labelled yet"
    st.caption(
        f"`{item.id}` · {item.question_type.replace('_', '-')} · {kind} · "
        f"{item.split.replace('heldout', 'held out')} · **{status}**"
    )
    st.markdown("**Answer to label**")
    with st.container(border=True):
        # The answer is shown as Markdown on purpose: it is what a user of the RAG
        # system would see, code blocks included.
        st.markdown(item.answer)
    st.markdown("**Reference answer** (for correctness)")
    st.info(literal_markdown(item.reference))
    st.markdown(f"**Passages the answer was given** ({len(item.passages)})")
    for number, passage in enumerate(item.passages, 1):
        with st.expander(f"{number}. {passage.chunk_id}", expanded=number == 1):
            st.code(passage.text, language=None, wrap_lines=True)


def _label_form(
    item: CalibrationItem,
    current: HumanLabel | None,
    log: LabelLog,
    paths: LabelPaths,
    labeller: str,
    round_: int,
) -> None:
    with st.form(f"label-{item.id}-{round_}"):
        faithfulness = st.radio(
            "Faithfulness: is every claim supported by the passages?",
            _FAITHFULNESS,
            index=_FAITHFULNESS.index(current.faithfulness) if current else None,
            horizontal=True,
            key=f"faithfulness-{item.id}-{round_}",
        )
        relevance = st.radio(
            "Relevance: does it address the question?",
            _RELEVANCE,
            index=_RELEVANCE.index(current.relevance) if current else None,
            format_func=lambda value: _RELEVANCE_TEXT[value],
            horizontal=True,
            key=f"relevance-{item.id}-{round_}",
        )
        correctness = st.radio(
            "Correctness: does it match the reference?",
            _CORRECTNESS,
            index=_CORRECTNESS.index(current.correctness) if current else None,
            horizontal=True,
            key=f"correctness-{item.id}-{round_}",
        )
        note = st.text_input(
            "Note (optional)",
            value=(current.note or "") if current else "",
            key=f"note-{item.id}-{round_}",
        )
        if st.form_submit_button("Save label", type="primary"):
            if not labeller:
                st.error("Enter your name in the sidebar before labelling.")
                return
            if faithfulness is None or relevance is None or correctness is None:
                st.error("Choose all three labels before saving.")
                return
            log.append(
                paths.labels,
                HumanLabel(
                    item_id=item.id,
                    question_id=item.question_id,
                    run_id=item.run_id,
                    faithfulness=faithfulness,
                    relevance=relevance,
                    correctness=correctness,
                    labeller=labeller,
                    round=round_,
                    note=note.strip() or None,
                ),
            )
            st.session_state["label_flash"] = f"Saved the label for {item.id}."
            # Under "unlabelled" the item leaves the queue, so the same position already
            # shows the next one; elsewhere, step forward.
            if st.session_state.get("label_show") != "unlabelled":
                st.session_state["label_position"] = (
                    int(st.session_state.get("label_position", 0)) + 1
                )
            st.rerun()
