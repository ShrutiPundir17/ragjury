"""Tests for the Regressions page."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from ragjury.analysis.regressions import Change
from ragjury.dashboard.runs import (
    load_detail,
    load_outcomes,
    load_questions,
    load_runs,
    load_snapshot,
)
from ragjury.dashboard.views.regressions import select_changes, table_rows
from ragjury.datagen.schema import GoldenQuestion, GoldSpan, write_questions
from ragjury.store.db import RunStore
from tests.runstore import add_reasoning, add_run


def golden(qid: str, question: str) -> GoldenQuestion:
    span = GoldSpan(doc_id="doc.md", start=0, end=4, text="text")
    return GoldenQuestion(
        id=qid,
        question=question,
        expected_answer=f"The answer to {qid}.",
        type="factual",
        difficulty="easy",
        answerable=True,
        gold_doc_ids=("doc.md",),
        gold_spans=(span,),
        source="human",
    )


@pytest.fixture
def db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Run 1 answers everything well; run 2 misses retrieval and fails correctness."""
    golden_path = tmp_path / "golden.jsonl"
    write_questions(golden_path, [golden("q00", "How do I add CORS?"), golden("q01", "x" * 200)])
    path = tmp_path / "runs.db"
    store = RunStore(path)
    dataset = str(golden_path)
    add_run(store, "run-1", hour=8, correctness="pass", answer="Good", dataset_path=dataset)
    add_run(
        store,
        "run-2",
        hour=9,
        correctness="fail",
        hit=0.0,
        recall=0.0,
        answer="Bad",
        dataset_path=dataset,
    )
    add_reasoning(store, "run-2", "q00", "correctness", "Contradicts the reference.")
    store.close()
    monkeypatch.setenv("RAGJURY_DB", str(path))
    for loader in (load_runs, load_snapshot, load_outcomes, load_detail, load_questions):
        loader.clear()
    return path


CHANGES = [
    Change("q1", "factual", "recall", "1.00", "0.00", 1.0, "pass → fail"),
    Change("q2", "factual", "faithfulness", "1.00", "0.90", 0.1, "lower"),
    Change("q3", "factual", "correctness", "fail", "partial", -0.5, "higher"),
    Change("q4", "factual", "correctness", "fail", "pass", -1.0, "fail → pass"),
    Change("q5", "factual", "refusal", "wrong", "correct", -1.0, "fail → pass"),
]


def test_select_changes() -> None:
    every = ["recall", "faithfulness", "correctness", "refusal"]
    assert [c.question_id for c in select_changes(CHANGES, "regressions", every)] == ["q1"]
    assert [c.question_id for c in select_changes(CHANGES, "drops", every)] == ["q1", "q2"]
    assert [c.question_id for c in select_changes(CHANGES, "fixes", every)] == ["q5", "q4"]
    assert select_changes(CHANGES, "regressions", ["faithfulness"]) == []


def test_table_rows_shorten_long_questions() -> None:
    questions = {"q1": golden("q1", "y" * 200)}
    rows = table_rows(CHANGES[:2], questions)
    assert rows[0] == {
        "question": "q1",
        "type": "factual",
        "metric": "Recall@k",
        "run A": "1.00",
        "run B": "0.00",
        "change": "-1.00",
        "text": "y" * 89 + "…",
    }
    assert rows[1]["text"] == ""
    assert rows[1]["change"] == "-0.10"


# --- the page ----------------------------------------------------------------------------


def _page() -> None:
    from ragjury.dashboard.views.regressions import render

    render()


def _app() -> AppTest:
    return AppTest.from_function(_page, default_timeout=30).run()


def test_page_lists_regressions_worst_first(db: Path) -> None:
    app = _app()
    assert not app.exception
    counts = {m.label: m.value for m in app.metric}
    # 10 answerable questions lose their hit and their pass verdict.
    assert counts == {"Pass → fail": "20", "Fail → pass": "0", "Other drops": "0"}
    table = app.dataframe[0].value
    assert len(table) == 20
    assert set(table["metric"]) == {"Recall@k", "Correctness"}
    assert table.iloc[0]["question"] == "q00"
    assert table.iloc[0]["text"] == "How do I add CORS?"
    assert any("Click a row" in c.value for c in app.caption)


def test_page_filters_by_metric_and_shows_fixes(db: Path) -> None:
    app = _app()
    app.multiselect[0].set_value(["correctness"]).run()
    assert len(app.dataframe[0].value) == 10
    app.radio[0].set_value("fixes").run()
    assert app.success[0].value == "No question went from fail to pass."
    app.selectbox[0].select_index(0).run()
    app.selectbox[1].select_index(1).run()  # swap: run 2 before, run 1 after
    assert {m.label: m.value for m in app.metric}["Fail → pass"] == "20"
    assert len(app.dataframe[0].value) == 10


def test_page_asks_for_two_different_runs(db: Path) -> None:
    app = _app()
    app.selectbox[0].select_index(0).run()
    assert app.info[0].value == "Pick two different runs."


def test_page_needs_two_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAGJURY_DB", str(tmp_path / "none.db"))
    load_runs.clear()
    app = _app()
    assert app.info[0].value.startswith("Finding regressions needs two completed runs")


def _detail_page() -> None:
    from pathlib import Path

    from ragjury.analysis.regressions import Change
    from ragjury.dashboard.runs import db_path, file_stamp, load_questions, load_runs, store_stamp
    from ragjury.dashboard.views.regressions import _detail

    runs = {r.id: r for r in load_runs(str(db_path()), store_stamp(db_path()))}
    a, b = runs["run-1"], runs["run-2"]
    questions = load_questions(a.dataset_path, file_stamp(Path(a.dataset_path)))
    for metric, before, after in (("correctness", "pass", "fail"), ("recall", "1.00", "0.00")):
        change = Change("q00", "factual", metric, before, after, 1.0, "pass → fail")
        _detail(change, a, b, questions.get("q00"))
    _detail(
        Change("u9", "unanswerable", "refusal", "correct", "wrong", 1.0, "pass → fail"), a, b, None
    )


def test_detail_shows_both_answers_and_the_judge(db: Path) -> None:
    app = AppTest.from_function(_detail_page, default_timeout=30).run()
    assert not app.exception
    markdown = [m.value for m in app.markdown]
    assert "How do I add CORS\\?" in markdown
    assert "**Run A** · Correctness: **pass**" in markdown
    assert "Good (0)" in markdown and "Bad (0)" in markdown
    captions = [c.value for c in app.caption]
    assert "Judge: Contradicts the reference\\." in captions
    assert "Gold documents: `doc.md`" in captions
    assert "Retrieved: `doc.md#chunk_0` :orange[(only here)]" in captions
    assert "Retrieved: `other.md#chunk_0` :orange[(only here)]" in captions
    assert markdown.count("_Not in this run._") == 2
