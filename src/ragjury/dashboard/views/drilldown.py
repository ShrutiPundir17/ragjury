"""Drill-down page: everything one run did with one question.

It shows the question and its reference answer, the run's answer, the judge's verdict and
reasoning on each metric, and the retrieved chunks in rank order with the gold evidence
highlighted. Gold passages that no chunk reached are listed under the chunks. Chunk text
is rebuilt from the corpus with the run's own config, so the corpus must be unchanged.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import streamlit as st

from ragjury.analysis.drilldown import ShownChunk, missed_spans, shown_chunks
from ragjury.analysis.regressions import Outcome, readings
from ragjury.dashboard.components.runs import describe
from ragjury.dashboard.components.text import highlighted_html, literal_markdown
from ragjury.dashboard.runs import (
    QuestionDetail,
    RunInfo,
    corpus_dir,
    db_path,
    file_stamp,
    load_chunks,
    load_detail,
    load_outcomes,
    load_questions,
    load_runs,
    store_stamp,
)
from ragjury.datagen.schema import GoldenQuestion, GoldSpan
from ragjury.pipeline.chunkers import Chunk

NAMES = {
    "recall": "Recall@k",
    "faithfulness": "Faithfulness",
    "correctness": "Correctness",
    "refusal": "Refusal",
}
"""Display names of the metrics with a pass rule."""

JUDGED = {
    "faithfulness": "Faithfulness",
    "relevance": "Relevance",
    "correctness": "Correctness",
    "refusal": "Refusal",
}
"""Display names of the judge's metrics, in display order."""

SHOW = {"all": "All questions", "failing": "Failing something"}
_QUESTION_CHARS = 80


def failing(outcome: Outcome) -> bool:
    """Whether the question fails the pass rule of any metric that applies to it."""
    return any(not passed for _, passed in readings(outcome).values())


def question_label(
    question_id: str, outcomes: Mapping[str, Outcome], questions: Mapping[str, GoldenQuestion]
) -> str:
    """One picker line: id, type, a ✗ when it fails something, and the question's start."""
    outcome = outcomes[question_id]
    mark = " ✗" if failing(outcome) else ""
    question = questions.get(question_id)
    text = question.question if question is not None else ""
    if len(text) > _QUESTION_CHARS:
        text = text[: _QUESTION_CHARS - 1].rstrip() + "…"
    return f"{question_id} · {outcome.question_type}{mark} · {text}".rstrip(" ·")


def latency_text(ms: float | None) -> str:
    """A latency for a tile: milliseconds under a second, else seconds."""
    if ms is None:
        return "n/a"
    return f"{ms:.0f} ms" if ms < 1000 else f"{ms / 1000:.1f} s"


def chunk_title(item: ShownChunk) -> str:
    """The expander title of a retrieved chunk."""
    marks = []
    if item.is_gold:
        marks.append(":green[gold]")
    if item.cited:
        marks.append(":blue[cited]")
    if item.chunk is None:
        marks.append(":orange[not in the corpus]")
    suffix = " · " + " · ".join(marks) if marks else ""
    return f"#{item.rank} · `{item.chunk_id}`{suffix}"


def chunks_caption(shown: Sequence[ShownChunk], *, has_gold: bool) -> str:
    """The line above the retrieved chunks."""
    count = f"{len(shown)} chunk{'s' if len(shown) != 1 else ''}, best first"
    if not has_gold:
        return f"{count}. This question has no gold evidence: the docs do not answer it."
    gold = sum(item.is_gold for item in shown)
    holds = "holds" if gold == 1 else "hold"
    return f"{count}; {gold} {holds} gold evidence, highlighted below."


def _answer(detail: QuestionDetail) -> str:
    if detail.error:
        return f"_Failed: {literal_markdown(detail.error)}_"
    if detail.answer is None:
        return "_No answer._"
    # Answers are the model's own Markdown (lists, code blocks), shown as the Label page does.
    prefix = "_Declined:_ " if detail.refused else ""
    return prefix + detail.answer


def _scores(outcome: Outcome, detail: QuestionDetail) -> None:
    values = readings(outcome)
    tiles = st.columns(len(values) + 1)
    for tile, (metric, (text, passed)) in zip(tiles, values.items(), strict=False):
        tile.metric(NAMES[metric], text, border=True)
        tile.caption(":green[passes]" if passed else ":red[fails]")
    tiles[-1].metric("Latency", latency_text(detail.latency_ms), border=True)
    notes = []
    if detail.tokens_in is not None and detail.tokens_out is not None:
        notes.append(f"{detail.tokens_in:,} tokens in · {detail.tokens_out:,} out")
    if detail.cached:
        notes.append("answer from the LLM cache")
    if notes:
        tiles[-1].caption(" · ".join(notes))


def _verdicts(detail: QuestionDetail) -> None:
    st.subheader("Judge reasoning")
    if not detail.verdicts:
        st.caption("This answer has not been judged.")
        return
    for metric, name in JUDGED.items():
        verdict = detail.verdicts.get(metric)
        if verdict is None:
            continue
        if verdict.error:
            st.markdown(f"**{name}** · :red[judge failed]")
            st.caption(literal_markdown(verdict.error))
            continue
        value = verdict.verdict or (f"{verdict.score:g}" if verdict.score is not None else "n/a")
        st.markdown(f"**{name}** · {value}")
        st.caption(literal_markdown(verdict.reasoning or "No reasoning given."))


def _chunks(
    detail: QuestionDetail, question: GoldenQuestion | None, chunks: Mapping[str, Chunk] | str
) -> None:
    st.subheader("Retrieved chunks")
    if isinstance(chunks, str):
        st.warning(f"Chunk text is unavailable: {chunks}", icon=":material/warning:")
        chunks = {}
    spans = question.gold_spans if question is not None else ()
    shown = shown_chunks(detail.retrieved_ids, chunks, spans, detail.citations)
    if not shown:
        st.caption("Nothing was retrieved.")
        return
    st.caption(chunks_caption(shown, has_gold=bool(spans)))
    for item in shown:
        with st.expander(chunk_title(item), expanded=item.is_gold or item.cited):
            if item.chunk is None:
                st.caption("The current corpus has no chunk with this id.")
                continue
            if item.chunk.heading_path:
                st.caption(" / ".join(item.chunk.heading_path))
            body = highlighted_html(item.chunk.text, item.gold)
            st.html(f'<pre style="white-space: pre-wrap; margin: 0">{body}</pre>')
    _missed(shown, spans)


def _missed(shown: Sequence[ShownChunk], spans: Sequence[GoldSpan]) -> None:
    # Without every chunk's text, a passage could look missed when it was retrieved.
    if not spans or any(item.chunk is None for item in shown):
        return
    missed = missed_spans(shown, spans)
    if not missed:
        return
    st.markdown(f"**{len(missed)} of {len(spans)} gold passages were not retrieved**")
    for span in missed:
        st.caption(f"`{span.doc_id}`")
        body = highlighted_html(span.text, [(0, len(span.text))])
        st.html(f'<pre style="white-space: pre-wrap; margin: 0">{body}</pre>')


def _pick(runs: Sequence[RunInfo]) -> tuple[RunInfo, str | None]:
    params = st.query_params
    ids = [run.id for run in runs]
    start = ids.index(params["run"]) if params.get("run") in ids else 0
    left, right = st.columns([2, 1])
    with left:
        run = st.selectbox(
            "Run", runs, index=start, format_func=lambda r: r.label, key="drilldown_run"
        )
        assert run is not None
        st.caption(describe(run))
    with right:
        show = st.radio(
            "Show",
            list(SHOW),
            format_func=SHOW.__getitem__,
            horizontal=True,
            key="drilldown_show",
        )
    path, stamp = str(db_path()), store_stamp(db_path())
    outcomes = load_outcomes(path, stamp, run.id)
    golden = run.dataset_path
    questions = load_questions(golden, file_stamp(Path(golden))) if golden else {}
    choices = sorted(qid for qid, o in outcomes.items() if show == "all" or failing(o))
    if not choices:
        st.info("No question fails anything in this run.", icon=":material/info:")
        return run, None
    wanted = params.get("question")
    question_id = st.selectbox(
        "Question",
        choices,
        index=choices.index(wanted) if wanted in choices else 0,
        format_func=lambda qid: question_label(qid, outcomes, questions),
        key="drilldown_question",
    )
    return run, question_id


def render() -> None:
    """Draw the page."""
    st.title("Drill-down")
    path = db_path()
    stamp = store_stamp(path)
    runs = load_runs(str(path), stamp)
    if not runs:
        st.info(
            f"No completed runs in `{path}` yet. Start one with `ragjury run --judge`.",
            icon=":material/info:",
        )
        return
    run, question_id = _pick(runs)
    if question_id is None:
        return
    detail = load_detail(str(path), stamp, run.id, question_id)
    outcome = load_outcomes(str(path), stamp, run.id)[question_id]
    golden = run.dataset_path
    questions = load_questions(golden, file_stamp(Path(golden))) if golden else {}
    question = questions.get(question_id)
    if detail is None:
        st.error(f"{question_id} is not in {run.id}.", icon=":material/error:")
        return

    with st.container(border=True):
        heading = f"#### `{question_id}` · {outcome.question_type}"
        if question is not None:
            heading += f" · {question.difficulty}"
        st.markdown(heading)
        if question is not None:
            st.markdown(literal_markdown(question.question))
        else:
            st.caption(f"The golden set `{golden}` no longer has this question.")
    _scores(outcome, detail)

    left, right = st.columns(2)
    with left:
        st.subheader("Answer")
        st.markdown(_answer(detail))
    with right:
        st.subheader("Reference answer")
        if question is not None:
            st.markdown(literal_markdown(question.expected_answer))
        else:
            st.caption("Not available.")
    _verdicts(detail)
    corpus = corpus_dir()
    chunks = load_chunks(str(corpus), file_stamp(corpus), run.config_json, run.corpus_hash)
    _chunks(detail, question, chunks)
