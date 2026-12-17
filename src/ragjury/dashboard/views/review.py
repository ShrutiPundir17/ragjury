"""Review page: accept, edit or reject each golden-set candidate.

Each decision is appended to ``review_decisions.jsonl`` and ``golden_set.jsonl`` is
rebuilt straight away, so nothing is lost if the browser tab closes. The logic lives in
`ragjury.datagen.review`; this module only draws it.
"""

from __future__ import annotations

import html
from collections.abc import Callable, Mapping
from pathlib import Path

import streamlit as st

from ragjury.dashboard.components.text import literal_markdown
from ragjury.datagen.review import (
    GOLDEN_TARGETS,
    REJECT_REASONS,
    Decision,
    DecisionLog,
    ReviewPaths,
    ReviewStatus,
    accept,
    default_reviewer,
    filter_candidates,
    rebuild_golden_set,
    reject,
    span_context,
    summarize,
)
from ragjury.datagen.schema import (
    GENERATED_TYPES,
    Difficulty,
    GoldenQuestion,
    QuestionType,
    read_questions,
)
from ragjury.exceptions import RAGJuryError
from ragjury.pipeline.loaders import load_corpus

_DIFFICULTIES: tuple[Difficulty, ...] = ("easy", "medium", "hard")
_STATUSES: tuple[ReviewStatus, ...] = ("pending", "accepted", "rejected")
_REASON_LABELS = {
    "vague": "Vague",
    "keyword_matched": "Trivially keyword-matched",
    "wrong_answer": "Wrong or unsupported answer",
    "duplicate": "Duplicate of another question",
    "other": "Other",
}


@st.cache_data(show_spinner=False)
def _candidates(path: str, modified: float) -> list[GoldenQuestion]:
    del modified  # part of the cache key only: a regenerated file is read again
    return read_questions(Path(path))


@st.cache_resource(show_spinner="Loading the corpus…")
def _documents(path: str) -> Mapping[str, str]:
    return {document.doc_id: document.text for document in load_corpus(Path(path))}


def render() -> None:
    """Draw the Review page."""
    st.title("Review golden-set candidates")
    flash = st.session_state.pop("review_flash", None)
    if flash:
        st.success(flash)
    paths = ReviewPaths.from_env()
    if not paths.candidates.exists():
        st.error(
            f"No candidates at `{paths.candidates}`. Draft them first with "
            "`ragjury golden generate`."
        )
        return
    try:
        candidates = _candidates(str(paths.candidates), paths.candidates.stat().st_mtime)
        log = DecisionLog.read(paths.decisions)
    except RAGJuryError as error:
        st.error(str(error))
        return

    reviewer = _sidebar_reviewer()
    statuses, types, flagged_only = _sidebar_filters()
    _progress(candidates, log)

    queue = filter_candidates(
        candidates, log, statuses=statuses, types=types, flagged_only=flagged_only
    )
    if not queue:
        st.success("Nothing left to review with these filters.")
        return
    position = _navigate(len(queue))
    candidate = queue[position]
    _show_candidate(candidate, log, paths)
    _decide(candidate, candidates, log, paths, reviewer)


def _sidebar_reviewer() -> str:
    if "review_reviewer" not in st.session_state:
        st.session_state["review_reviewer"] = default_reviewer()
    name: str = st.sidebar.text_input("Reviewer", key="review_reviewer")
    if not name.strip():
        st.sidebar.warning("Enter your name: it is stored as reviewed_by.")
    return name


def _sidebar_filters() -> tuple[list[ReviewStatus], list[QuestionType], bool]:
    st.sidebar.header("Filters")
    statuses: list[ReviewStatus] = st.sidebar.multiselect(
        "Status", _STATUSES, default=["pending"], key="review_statuses"
    )
    types: list[QuestionType] = st.sidebar.multiselect(
        "Type", GENERATED_TYPES, default=list(GENERATED_TYPES), key="review_types"
    )
    flagged_only = st.sidebar.checkbox("Flagged only", key="review_flagged")
    return statuses, types, flagged_only


def _progress(candidates: list[GoldenQuestion], log: DecisionLog) -> None:
    summary = summarize(candidates, log)
    reviewed = summary.total - summary.by_status["pending"]
    columns = st.columns(4)
    columns[0].metric("Reviewed", f"{reviewed} / {summary.total}")
    columns[1].metric("Accepted", summary.by_status["accepted"])
    columns[2].metric("Rejected", summary.by_status["rejected"])
    columns[3].metric("Pending", summary.by_status["pending"])
    st.progress(reviewed / summary.total if summary.total else 0.0)
    with st.expander("Accepted per type, against the golden-set targets"):
        rows = [
            {
                "type": kind,
                "accepted": summary.accepted_by_type[kind],
                "target": GOLDEN_TARGETS[kind],
                "still needed": max(0, GOLDEN_TARGETS[kind] - summary.accepted_by_type[kind]),
            }
            for kind in GENERATED_TYPES
        ]
        st.dataframe(rows, hide_index=True, width="stretch")
        st.caption("Unanswerable and adversarial questions are written by hand.")


def _move(step: int) -> None:
    """Click callback: runs before the page is drawn, so buttons see the new position."""
    st.session_state["review_position"] = int(st.session_state.get("review_position", 0)) + step


def _navigate(count: int) -> int:
    position = max(0, min(int(st.session_state.get("review_position", 0)), count - 1))
    st.session_state["review_position"] = position
    left, middle, right = st.columns([1, 2, 1])
    left.button("◀ Previous", disabled=position == 0, width="stretch", on_click=_move, args=(-1,))
    right.button(
        "Next ▶", disabled=position >= count - 1, width="stretch", on_click=_move, args=(1,)
    )
    middle.markdown(
        f"<div style='text-align:center'>Candidate {position + 1} of {count}</div>",
        unsafe_allow_html=True,
    )
    return position


def _show_candidate(candidate: GoldenQuestion, log: DecisionLog, paths: ReviewPaths) -> None:
    status = log.status(candidate.id)
    st.subheader(literal_markdown(candidate.question), anchor=False)
    st.caption(
        f"`{candidate.id}` · {candidate.type.replace('_', '-')} · {candidate.difficulty} · "
        f"status: **{status}**"
    )
    flags = candidate.generation.flags if candidate.generation else ()
    for flag in flags:
        st.warning(_flag_text(flag))
    st.markdown("**Reference answer**")
    st.info(literal_markdown(candidate.expected_answer))
    st.markdown(f"**Gold evidence** ({len(candidate.gold_spans)} span(s))")
    try:
        documents = _documents(str(paths.corpus))
    except RAGJuryError as error:
        st.caption(f"Corpus not loaded, showing spans only: {error}")
        documents = {}
    for span in candidate.gold_spans:
        text = documents.get(span.doc_id)
        st.markdown(f"`{span.doc_id}` · characters {span.start} to {span.end}")
        if text is None:
            st.code(span.text, language=None)
            continue
        try:
            context = span_context(text, span)
        except RAGJuryError as error:
            st.error(str(error))
            continue
        st.html(
            "<div style='white-space:pre-wrap;font-family:monospace;font-size:0.85rem;"
            "border:1px solid rgba(128,128,128,.35);border-radius:6px;padding:.75rem;"
            "max-height:22rem;overflow:auto'>"
            f"…{html.escape(context.before)}"
            f"<mark>{html.escape(context.span)}</mark>"
            f"{html.escape(context.after)}…</div>"
        )
    if candidate.generation:
        st.caption(
            f"Drafted by {candidate.generation.model} with {candidate.generation.prompt_id} "
            f"from {', '.join(candidate.generation.source_chunk_ids)}"
        )


def _flag_text(flag: str) -> str:
    texts = {
        "copied_wording": "The question copies six or more words straight from the docs: "
        "check it is not trivially keyword-matched.",
        "dropped_quotes": "Some of the model's evidence quotes were not found in the docs "
        "and were dropped: check the remaining evidence supports the answer.",
    }
    return texts.get(flag, flag)


def _decide(
    candidate: GoldenQuestion,
    candidates: list[GoldenQuestion],
    log: DecisionLog,
    paths: ReviewPaths,
    reviewer: str,
) -> None:
    accept_tab, reject_tab = st.tabs(["Accept (with edits)", "Reject"])
    with accept_tab, st.form(f"accept-{candidate.id}"):
        question = st.text_area("Question", candidate.question, key=f"q-{candidate.id}")
        answer = st.text_area(
            "Reference answer", candidate.expected_answer, key=f"a-{candidate.id}"
        )
        difficulty: Difficulty = st.radio(
            "Difficulty",
            _DIFFICULTIES,
            index=_DIFFICULTIES.index(candidate.difficulty),
            horizontal=True,
            key=f"d-{candidate.id}",
        )
        if st.form_submit_button("Accept", type="primary"):
            _record(
                lambda: accept(
                    candidate,
                    log,
                    reviewer,
                    question=question,
                    expected_answer=answer,
                    difficulty=difficulty,
                ),
                candidates,
                log,
                paths,
            )
    with reject_tab, st.form(f"reject-{candidate.id}"):
        reason = st.radio(
            "Reason",
            REJECT_REASONS,
            format_func=lambda value: _REASON_LABELS[value],
            key=f"r-{candidate.id}",
        )
        note = st.text_input("Note (optional)", key=f"n-{candidate.id}")
        if st.form_submit_button("Reject"):
            _record(lambda: reject(candidate, reviewer, reason, note=note), candidates, log, paths)


def _record(
    make_decision: Callable[[], Decision],
    candidates: list[GoldenQuestion],
    log: DecisionLog,
    paths: ReviewPaths,
) -> None:
    try:
        decision = make_decision()
        log.append(paths.decisions, decision)
        size = rebuild_golden_set(paths, candidates)
    except RAGJuryError as error:
        st.error(str(error))
        return
    verb = "Accepted as " + str(decision.golden_id) if decision.status == "accepted" else "Rejected"
    st.session_state["review_flash"] = f"{verb}. The golden set now holds {size} question(s)."
    st.rerun()
