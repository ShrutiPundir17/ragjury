"""Tests for the Drill-down page."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from ragjury.analysis.drilldown import ShownChunk
from ragjury.analysis.regressions import Outcome
from ragjury.dashboard import runs as dashboard_runs
from ragjury.dashboard.runs import (
    load_chunks,
    load_detail,
    load_outcomes,
    load_questions,
    load_runs,
)
from ragjury.dashboard.views.drilldown import (
    chunk_title,
    chunks_caption,
    failing,
    latency_text,
    question_label,
)
from ragjury.datagen.schema import GoldenQuestion, GoldSpan, write_questions
from ragjury.exceptions import CorpusError
from ragjury.pipeline.chunkers import Chunk
from ragjury.store.db import RunStore
from tests.runstore import add_reasoning, add_run


def golden(qid: str) -> GoldenQuestion:
    return GoldenQuestion(
        id=qid,
        question=f"How does {qid} work?",
        expected_answer=f"Reference for {qid}.",
        type="factual",
        difficulty="easy",
        answerable=True,
        gold_doc_ids=("doc.md",),
        gold_spans=(GoldSpan(doc_id="doc.md", start=0, end=4, text="gold"),),
        source="human",
    )


def chunk(index: int) -> Chunk:
    text = "gold <evidence> here" if index == 0 else f"other text {index}"
    return Chunk(
        chunk_id=f"doc.md#chunk_{index}",
        doc_id="doc.md",
        index=index,
        text=text,
        start=100 * index,
        end=100 * index + len(text),
        heading_path=("Doc", "Part"),
        token_count=3,
    )


def fake_chunks(*_: object, **__: object) -> list[Chunk]:
    return [chunk(i) for i in range(10)]


@pytest.fixture
def db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    golden_path = tmp_path / "golden.jsonl"
    write_questions(golden_path, [golden(f"q{i:02d}") for i in range(10)])
    path = tmp_path / "runs.db"
    store = RunStore(path)
    add_run(store, "run-1", hour=8, dataset_path=str(golden_path))
    add_run(store, "run-2", hour=9, hit=0.0, recall=0.0, dataset_path=str(golden_path))
    add_reasoning(store, "run-1", "q00", "faithfulness", "Every claim is in chunk 0.")
    store.close()
    monkeypatch.setenv("RAGJURY_DB", str(path))
    monkeypatch.setenv("RAGJURY_CORPUS_DIR", str(tmp_path))
    monkeypatch.setattr(dashboard_runs, "stored_run_chunks", fake_chunks)
    for loader in (load_runs, load_outcomes, load_questions, load_detail, load_chunks):
        loader.clear()
    return path


def _page() -> None:
    from ragjury.dashboard.views.drilldown import render

    render()


def _app(**params: str) -> AppTest:
    app = AppTest.from_function(_page, default_timeout=30)
    for key, value in params.items():
        app.query_params[key] = value
    return app.run()


def _html(app: AppTest) -> str:
    return "".join(str(element.proto.body) for element in app.get("html"))


def test_pure_helpers() -> None:
    outcomes = {
        "q1": Outcome("q1", "factual", hit=1.0, recall=1.0, correctness="fail"),
        "q2": Outcome("q2", "factual", hit=1.0, recall=1.0, correctness="pass"),
    }
    assert failing(outcomes["q1"]) and not failing(outcomes["q2"])
    questions = {"q1": golden("q1").model_copy(update={"question": "z" * 200})}
    label = question_label("q1", outcomes, questions)
    assert label.startswith("q1 · factual ✗ · zzz") and label.endswith("…") and len(label) < 110
    assert question_label("q2", outcomes, {}) == "q2 · factual"
    assert (latency_text(None), latency_text(12.4), latency_text(2345)) == ("n/a", "12 ms", "2.3 s")
    gold = ShownChunk(1, "a#chunk_0", chunk(0), ((0, 4),), cited=True)
    gone = ShownChunk(2, "b#chunk_0", None, (), cited=False)
    assert chunk_title(gold) == "#1 · `a#chunk_0` · :green[gold] · :blue[cited]"
    assert chunk_title(gone) == "#2 · `b#chunk_0` · :orange[not in the corpus]"
    assert chunks_caption([gold], has_gold=True) == (
        "1 chunk, best first; 1 holds gold evidence, highlighted below."
    )
    assert chunks_caption([gold, gone], has_gold=False).startswith("2 chunks, best first. This")


def test_page_shows_the_first_question_of_the_newest_run(db: Path) -> None:
    app = _app()
    assert not app.exception
    run = app.selectbox(key="drilldown_run").value
    assert run is not None and run.id == "run-2"
    assert app.selectbox(key="drilldown_question").value == "q00"
    markdown = [m.value for m in app.markdown]
    assert "#### `q00` · factual · easy" in markdown
    assert "Reference for q00\\." in markdown
    # Run 2 retrieved other.md chunks, which the corpus does not hold.
    assert [e.label for e in app.expander] == [
        "#1 · `other.md#chunk_0` · :orange[not in the corpus]"
    ]
    assert "<mark>" not in _html(app)


def test_page_highlights_gold_evidence_and_shows_reasoning(db: Path) -> None:
    app = _app(run="run-1", question="q00")
    assert not app.exception
    assert [e.label for e in app.expander] == ["#1 · `doc.md#chunk_0` · :green[gold]"]
    html = _html(app)
    assert "<mark>gold</mark> &lt;evidence&gt; here" in html
    assert any(c.value == "Doc / Part" for c in app.caption)
    assert any(c.value == "Every claim is in chunk 0\\." for c in app.caption)
    assert [(m.label, m.value) for m in app.metric][:2] == [
        ("Recall@k", "1.00"),
        ("Faithfulness", "1.00"),
    ]
    # chunk_0 holds the only gold span, so nothing is missed.
    assert not any("were not retrieved" in m.value for m in app.markdown)


def test_page_lists_gold_passages_no_chunk_reached(db: Path) -> None:
    app = _app(run="run-1", question="q03")
    assert not app.exception
    assert "**1 of 1 gold passages were not retrieved**" in [m.value for m in app.markdown]
    assert "<mark>gold</mark>" in _html(app)


def test_failing_filter_keeps_only_questions_that_fail(db: Path) -> None:
    app = _app(run="run-1")
    assert len(app.selectbox(key="drilldown_question").options) == 12
    app.radio(key="drilldown_show").set_value("failing").run()
    # Every fifth answerable question fails correctness, and u1 answers when it should not.
    options = app.selectbox(key="drilldown_question").options
    assert [o.split(" · ")[0] for o in options] == ["q00", "q05", "u1"]


def test_page_without_chunk_text(db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_: object, **__: object) -> list[Chunk]:
        raise CorpusError("the corpus changed since the run")

    monkeypatch.setattr(dashboard_runs, "stored_run_chunks", broken)
    load_chunks.clear()
    app = _app(run="run-1", question="q00")
    assert not app.exception
    assert "the corpus changed since the run" in app.warning[0].value
    assert [e.label for e in app.expander] == ["#1 · `doc.md#chunk_0` · :orange[not in the corpus]"]
    assert not any("were not retrieved" in m.value for m in app.markdown)


def test_page_for_a_question_that_should_be_declined(db: Path) -> None:
    app = _app(run="run-1", question="u1")
    assert not app.exception
    assert next((m.label, m.value) for m in app.metric) == ("Refusal", "wrong")
    assert any(c.value == "Nothing was retrieved." for c in app.caption)
    assert any("no longer has this question" in c.value for c in app.caption)


def test_page_without_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAGJURY_DB", str(tmp_path / "none.db"))
    load_runs.clear()
    app = _app()
    assert not app.exception
    assert "No completed runs" in app.info[0].value
