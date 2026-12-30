"""Tests for the Slices page."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from ragjury.analysis.slices import Cell, CellChange
from ragjury.dashboard.runs import load_outcomes, load_questions, load_runs
from ragjury.dashboard.views.slices import change_rows, heatmap, score_rows
from ragjury.datagen.schema import GoldenQuestion, GoldSpan, write_questions
from ragjury.store.db import RunStore
from tests.runstore import add_run


def golden(qid: str, difficulty: str) -> GoldenQuestion:
    span = GoldSpan(doc_id="doc.md", start=0, end=4, text="text")
    return GoldenQuestion(
        id=qid,
        question=f"Question {qid}?",
        expected_answer="An answer.",
        type="factual",
        difficulty=difficulty,  # type: ignore[arg-type]
        answerable=True,
        gold_doc_ids=("doc.md",),
        gold_spans=(span,),
        source="human",
    )


@pytest.fixture
def db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    golden_path = tmp_path / "golden.jsonl"
    write_questions(
        golden_path, [golden(f"q{i:02d}", "hard" if i < 4 else "easy") for i in range(10)]
    )
    path = tmp_path / "runs.db"
    store = RunStore(path)
    add_run(store, "run-1", hour=8, dataset_path=str(golden_path))
    add_run(store, "run-2", hour=9, recall=0.4, dataset_path=str(golden_path))
    store.close()
    monkeypatch.setenv("RAGJURY_DB", str(path))
    for loader in (load_runs, load_outcomes, load_questions):
        loader.clear()
    return path


def test_rows_label_slices_with_their_size() -> None:
    rows = score_rows(
        [Cell("factual", "recall", 0.5, 4), Cell("factual", "refusal", None, 0)], {"factual": 4}
    )
    assert rows == [
        {"slice": "factual (4)", "metric": "Recall@k", "value": 0.5, "label": "0.50", "n": 4},
        {"slice": "factual (4)", "metric": "Refusal accuracy", "value": None, "label": "—", "n": 0},
    ]
    changed = change_rows([CellChange("factual", "recall", 0.5, 0.25, -0.25, 4, 4)], {"factual": 4})
    assert changed[0]["label"] == "-0.25"
    assert (changed[0]["before"], changed[0]["after"]) == ("0.50", "0.25")


def test_heatmap_whitens_text_on_dark_cells() -> None:
    rows = score_rows(
        [
            Cell("a", "recall", 0.05, 3),
            Cell("a", "faithfulness", 0.5, 3),
            Cell("a", "refusal", None, 0),
        ],
        {"a": 3},
    )
    spec = heatmap(rows, diverging=False).to_dict()
    data = next(iter(spec["datasets"].values()))
    assert [row["dark"] for row in data] == [True, False, False]
    diverging = heatmap(
        change_rows([CellChange("a", "recall", 1.0, 0.0, -1.0, 3, 3)], {"a": 3}), diverging=True
    )
    assert next(iter(diverging.to_dict()["datasets"].values()))[0]["dark"] is True


def _page() -> None:
    from ragjury.dashboard.views.slices import render

    render()


def _app() -> AppTest:
    return AppTest.from_function(_page, default_timeout=30).run()


def test_page_shows_the_newest_run_and_its_weakest_slice(db: Path) -> None:
    app = _app()
    assert not app.exception
    assert app.info[0].value == "Weakest: **Recall@k** on **factual** questions, 0.40 over 10."
    assert len(app.get("vega_lite_chart")) == 1


def test_page_slices_by_difficulty(db: Path) -> None:
    app = _app()
    app.radio[0].set_value("difficulty").run()
    assert not app.exception
    assert app.info[0].value == "Weakest: **Recall@k** on **easy** questions, 0.40 over 6."


def test_page_compares_two_runs(db: Path) -> None:
    app = _app()
    app.selectbox[0].select_index(1).run()
    app.selectbox[1].select_index(1).run()
    assert not app.exception
    assert not app.info  # no weakest cell in change mode
    assert any("run B's mean minus run A's" in c.value for c in app.caption)


def test_page_without_a_readable_golden_set(db: Path, tmp_path: Path) -> None:
    (tmp_path / "golden.jsonl").write_text("not json\n")
    load_questions.clear()
    app = _app()
    app.radio[0].set_value("difficulty").run()
    assert app.warning[0].value.startswith("Slicing by difficulty needs the run's golden set")


def test_page_without_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAGJURY_DB", str(tmp_path / "none.db"))
    load_runs.clear()
    app = _app()
    assert "No completed runs" in app.info[0].value


def test_page_compares_two_runs_by_difficulty(db: Path) -> None:
    app = _app()
    app.radio[0].set_value("difficulty").run()
    app.selectbox[1].select_index(2).run()  # compare the newest run with the older one
    assert not app.exception
    assert len(app.get("vega_lite_chart")) == 1
    assert any("run B's mean minus run A's" in c.value for c in app.caption)
