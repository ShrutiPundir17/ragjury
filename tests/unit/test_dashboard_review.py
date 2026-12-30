"""Drive the Review page with Streamlit's test harness: no browser, no server."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from ragjury.datagen.review import DecisionLog, ReviewPaths
from ragjury.datagen.schema import (
    GenerationInfo,
    GoldenQuestion,
    GoldSpan,
    QuestionType,
    read_questions,
    write_questions,
)
from ragjury.pipeline.loaders import load_corpus
from tests.apptest import open_page

DOC = "# CORS\n\nUse CORSMiddleware to allow requests from other origins.\n"
SPAN = "Use CORSMiddleware to allow requests from other origins."
APP = Path(__file__).parents[2] / "src" / "ragjury" / "dashboard" / "app.py"


def _page() -> None:
    from ragjury.dashboard.views.review import render

    render()


def _candidate(
    cid: str, kind: QuestionType, span: GoldSpan, flags: tuple[str, ...] = ()
) -> GoldenQuestion:
    return GoldenQuestion(
        id=cid,
        question=f"Question {cid}?",
        expected_answer=f"Answer {cid}.",
        type=kind,
        difficulty="easy",
        answerable=True,
        gold_doc_ids=(span.doc_id,),
        gold_chunk_ids=(f"{span.doc_id}#chunk_0",),
        gold_spans=(span,),
        source="synthetic",
        generation=GenerationInfo(
            model="qwen2.5:7b-instruct",
            prompt_id=f"{kind}_v2",
            prompt_sha256="0" * 64,
            source_chunk_ids=(f"{span.doc_id}#chunk_0",),
            flags=flags,
        ),
    )


@pytest.fixture
def paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ReviewPaths:
    corpus = tmp_path / "corpus"
    (corpus / "tutorial").mkdir(parents=True)
    (corpus / "tutorial" / "cors.md").write_text(DOC)
    text = load_corpus(corpus)[0].text
    start = text.index(SPAN)
    span = GoldSpan(doc_id="tutorial/cors.md", start=start, end=start + len(SPAN), text=SPAN)
    paths = ReviewPaths.in_dir(tmp_path / "golden", corpus)
    write_questions(
        paths.candidates,
        [
            _candidate("cand-a", "factual", span, flags=("copied_wording",)),
            _candidate("cand-b", "numeric", span),
            _candidate("cand-c", "factual", span),
        ],
    )
    monkeypatch.setenv("RAGJURY_GOLDEN_DIR", str(paths.candidates.parent))
    monkeypatch.setenv("RAGJURY_CORPUS_DIR", str(corpus))
    monkeypatch.setenv("RAGJURY_REVIEWER", "Tester")
    st.cache_data.clear()
    st.cache_resource.clear()
    return paths


def _run() -> AppTest:
    app = AppTest.from_function(_page, default_timeout=30)
    return app.run()


def _button(app: AppTest, label: str):  # type: ignore[no-untyped-def]
    return next(button for button in app.button if button.label == label)


def _question(app: AppTest) -> str:
    """The question as displayed: the Markdown source with its escapes removed."""
    return re.sub(r"\\(.)", r"\1", app.subheader[0].value)


def _metrics(app: AppTest) -> dict[str, str]:
    return {metric.label: metric.value for metric in app.metric}


def test_first_view_shows_progress_candidate_flag_and_evidence(paths: ReviewPaths) -> None:
    app = _run()
    assert not app.exception
    assert _metrics(app) == {"Reviewed": "0 / 3", "Accepted": "0", "Rejected": "0", "Pending": "3"}
    assert _question(app) == "Question cand-a?"
    assert any("copies six or more words" in w.value for w in app.warning)
    assert app.text_input(key="review_reviewer").value == "Tester"


def test_accept_with_edits_writes_log_and_golden_set(paths: ReviewPaths) -> None:
    app = _run()
    app.text_area(key="q-cand-a").input("How do I enable CORS?")
    app.radio(key="d-cand-a").set_value("medium")
    _button(app, "Accept").click().run()
    assert not app.exception
    assert "Accepted as q001" in app.success[0].value
    assert _metrics(app)["Accepted"] == "1"
    assert _question(app) == "Question cand-b?"  # moved on to the next pending one

    golden = read_questions(paths.golden)
    assert [(q.id, q.question, q.difficulty, q.reviewed_by) for q in golden] == [
        ("q001", "How do I enable CORS?", "medium", "Tester")
    ]
    decision = DecisionLog.read(paths.decisions).current()["cand-a"]
    assert decision.question == "How do I enable CORS?"
    assert decision.expected_answer is None


def test_reject_records_the_reason(paths: ReviewPaths) -> None:
    app = _run()
    app.radio(key="r-cand-a").set_value("keyword_matched")
    app.text_input(key="n-cand-a").input("copies the docs")
    _button(app, "Reject").click().run()
    assert not app.exception
    assert app.success[0].value.startswith("Rejected")
    decision = DecisionLog.read(paths.decisions).current()["cand-a"]
    assert (decision.reject_reason, decision.note) == ("keyword_matched", "copies the docs")
    assert read_questions(paths.golden) == []


def test_blank_reviewer_blocks_the_decision(paths: ReviewPaths) -> None:
    app = _run()
    app.text_input(key="review_reviewer").input("  ").run()
    _button(app, "Accept").click().run()
    assert any("reviewer name" in e.value for e in app.error)
    assert not paths.decisions.exists()


def test_navigation_and_filters(paths: ReviewPaths) -> None:
    app = _run()
    _button(app, "Next ▶").click().run()
    assert _question(app) == "Question cand-b?"
    _button(app, "◀ Previous").click().run()
    assert _question(app) == "Question cand-a?"

    app.multiselect(key="review_types").set_value(["numeric"]).run()
    assert _question(app) == "Question cand-b?"
    app.multiselect(key="review_types").set_value(["factual"]).run()
    app.checkbox(key="review_flagged").check().run()
    assert _question(app) == "Question cand-a?"
    app.multiselect(key="review_statuses").set_value(["rejected"]).run()
    assert "Nothing left to review" in app.success[0].value


def test_missing_candidates_explains_what_to_run(paths: ReviewPaths) -> None:
    paths.candidates.unlink()
    app = _run()
    assert "ragjury golden generate" in app.error[0].value


def test_corrupt_decision_log_is_reported(paths: ReviewPaths) -> None:
    paths.decisions.write_text("not json\n")
    app = _run()
    assert "invalid decision" in app.error[0].value


def test_missing_corpus_still_shows_the_span(
    paths: ReviewPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAGJURY_CORPUS_DIR", str(paths.corpus / "missing"))
    app = _run()
    assert not app.exception
    assert SPAN in app.code[0].value


def test_app_entry_point_runs(paths: ReviewPaths) -> None:
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception
    open_page(app, "review").run()
    assert not app.exception
    assert app.title[0].value == "Review golden-set candidates"


def test_entry_point_keeps_the_page_after_a_click(paths: ReviewPaths) -> None:
    # Regression: a `pages/` folder next to app.py made Streamlit's older multipage
    # system take over on the rerun after a click, leaving an empty page.
    app = open_page(AppTest.from_file(str(APP), default_timeout=30).run(), "review").run()
    _button(app, "Next ▶").click().run()
    assert not app.exception
    assert _question(app) == "Question cand-b?"
    assert not (APP.parent / "pages").exists()
