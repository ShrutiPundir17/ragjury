"""Drive the Label page with Streamlit's test harness: no browser, no server."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from ragjury.dashboard.views.label import guide_text
from ragjury.datagen.labels import CalibrationItem, LabelLog, LabelPaths, Passage, write_items

APP = Path(__file__).parents[2] / "src" / "ragjury" / "dashboard" / "app.py"


def _page() -> None:
    from ragjury.dashboard.views.label import render

    render()


def item(number: int, split: str = "heldout", source: str = "weak") -> CalibrationItem:
    return CalibrationItem(
        id=f"c{number:02d}",
        question_id=f"q{number:03d}",
        question_type="factual",
        question=f"Question {number} about `__main__`?",
        reference=f"Reference {number}.",
        answerable=True,
        answer=f"Answer {number}: use `app.add_middleware`.",
        passages=(Passage(chunk_id=f"doc.md#chunk_{number}", text=f"Passage text {number}"),),
        run_id="run-xyz",
        config_name="weak-top1",
        source=source,  # type: ignore[arg-type]
        split=split,  # type: ignore[arg-type]
    )


@pytest.fixture
def paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> LabelPaths:
    paths = LabelPaths.in_dir(tmp_path / "labels")
    write_items(paths.calibration_set, [item(1, "tuning"), item(2), item(3)])
    monkeypatch.setenv("RAGJURY_LABELS_DIR", str(paths.calibration_set.parent))
    monkeypatch.setenv("RAGJURY_REVIEWER", "Tester")
    return paths


def _run() -> AppTest:
    return AppTest.from_function(_page, default_timeout=30).run()


def _button(app: AppTest, label: str):  # type: ignore[no-untyped-def]
    return next(button for button in app.button if button.label == label)


def _question(app: AppTest) -> str:
    return re.sub(r"\\(.)", r"\1", app.subheader[0].value)


def _form(app: AppTest, metric: str) -> str:
    """The key of the current item's radio for ``metric``."""
    return next(r.key for r in app.radio if r.key and r.key.startswith(f"{metric}-"))


def _label(app: AppTest, faithfulness: str, relevance: int, correctness: str) -> AppTest:
    app.radio(key=_form(app, "faithfulness")).set_value(faithfulness)
    app.radio(key=_form(app, "relevance")).set_value(relevance)
    app.radio(key=_form(app, "correctness")).set_value(correctness)
    result: AppTest = _button(app, "Save label").click().run()
    return result


def test_first_view_shows_the_item_and_progress(paths: LabelPaths) -> None:
    app = _run()
    assert not app.exception
    assert _question(app) == "Question 1 about `__main__`?"
    assert "Round 1: 0 of 3 labelled" in app.get("progress")[0].proto.text
    captions = " ".join(c.value for c in app.sidebar.caption)
    assert "Tuning: 0 / 1 labelled" in captions and "Held out: 0 / 2 labelled" in captions
    assert "Passage text 1" in app.code[0].value
    assert any(re.sub(r"\\(.)", r"\1", i.value) == "Reference 1." for i in app.info)
    assert app.text_input(key="label_labeller").value == "Tester"


def test_the_page_is_blind_to_the_judge_and_the_source(paths: LabelPaths) -> None:
    app = _run()
    shown = " ".join(
        str(element.value)
        for kind in ("markdown", "caption", "info", "subheader", "code")
        for element in getattr(app, kind)
        # The guide explains the judge; the item shown must not.
        if not str(element.value).startswith("# Labelling guide")
    ).lower()
    for hidden in ("weak", "baseline", "run-xyz", "score", "verdict", "judge"):
        assert hidden not in shown, hidden


def test_saving_appends_a_label_and_moves_on(paths: LabelPaths) -> None:
    app = _run()
    app = _label(app, "fail", 2, "partial")
    assert not app.exception
    assert "Saved the label for c01." in app.success[0].value
    assert _question(app) == "Question 2 about `__main__`?"  # c01 left the "unlabelled" queue
    [label] = LabelLog.read(paths.labels).history
    assert (label.item_id, label.faithfulness, label.relevance, label.correctness) == (
        "c01", "fail", 2, "partial"
    )  # fmt: skip
    assert (label.labeller, label.round, label.run_id, label.question_id) == (
        "Tester", 1, "run-xyz", "q001"
    )  # fmt: skip


def test_all_three_labels_and_a_name_are_required(paths: LabelPaths) -> None:
    app = _run()
    _button(app, "Save label").click().run()
    assert any("all three labels" in e.value for e in app.error)
    app.text_input(key="label_labeller").input("  ").run()
    _label(app, "pass", 3, "pass")
    assert any("Enter your name" in e.value for e in app.error)
    assert not paths.labels.exists()


def test_relabelling_shows_the_previous_label_and_keeps_history(paths: LabelPaths) -> None:
    app = _run()
    _label(app, "pass", 3, "pass")
    app.radio(key="label_show").set_value("labelled").run()
    assert _question(app) == "Question 1 about `__main__`?"
    assert app.radio(key=_form(app, "faithfulness")).value == "pass"
    assert app.radio(key=_form(app, "relevance")).value == 3
    app.text_input(key="note-c01-1").input("changed my mind")
    _label(app, "fail", 3, "pass")
    log = LabelLog.read(paths.labels)
    assert len(log.history) == 2
    assert log.current()["c01"].faithfulness == "fail"
    assert log.current()["c01"].note == "changed my mind"


def test_round_two_is_separate(paths: LabelPaths) -> None:
    app = _run()
    _label(app, "pass", 3, "pass")
    app.number_input(key="label_round").set_value(2).run()
    assert "Round 2: 0 of 3 labelled" in app.get("progress")[0].proto.text
    assert _question(app) == "Question 1 about `__main__`?"
    _label(app, "fail", 1, "fail")
    log = LabelLog.read(paths.labels)
    assert log.current(1)["c01"].faithfulness == "pass"
    assert log.current(2)["c01"].faithfulness == "fail"


def test_navigation_and_the_end_of_the_queue(paths: LabelPaths) -> None:
    app = _run()
    _button(app, "Next ▶").click().run()
    assert _question(app) == "Question 2 about `__main__`?"
    _button(app, "◀ Previous").click().run()
    assert _question(app) == "Question 1 about `__main__`?"
    for _ in range(3):
        app = _label(app, "pass", 3, "pass")
    assert "every item has a round 1 label" in app.success[-1].value


def test_missing_set_explains_what_to_run(paths: LabelPaths) -> None:
    paths.calibration_set.unlink()
    app = _run()
    assert "ragjury labels sample" in app.error[0].value


def test_corrupt_label_log_is_reported(paths: LabelPaths) -> None:
    paths.labels.write_text("not json\n")
    app = _run()
    assert "invalid HumanLabel" in app.error[0].value


def test_guide_ships_with_the_package() -> None:
    text = guide_text()
    assert text.startswith("# Labelling guide")
    for heading in ("Faithfulness: pass or fail", "Relevance: 1, 2 or 3", "Correctness"):
        assert heading in text


def test_entry_point_registers_the_label_page(monkeypatch: pytest.MonkeyPatch) -> None:
    from ragjury.dashboard import app as dashboard
    from ragjury.dashboard.views import (
        compare,
        drilldown,
        home,
        judge,
        label,
        pareto,
        regressions,
        review,
        slices,
    )

    pages: list[tuple[object, str, str]] = []
    defaults: list[bool] = []
    ran: list[bool] = []

    class Navigation:
        def run(self) -> None:
            ran.append(True)

    def page(
        target: object, *, title: str, url_path: str, icon: str, default: bool = False
    ) -> tuple[object, str, str]:
        del icon
        pages.append((target, title, url_path))
        defaults.append(default)
        return pages[-1]

    monkeypatch.setattr(st, "Page", page)
    monkeypatch.setattr(st, "navigation", lambda _pages: Navigation())
    monkeypatch.setattr(st, "set_page_config", lambda **_: None)
    dashboard.main()
    assert pages == [
        (home.render, "Home", "home"),
        (compare.render, "Compare", "compare"),
        (regressions.render, "Regressions", "regressions"),
        (slices.render, "Slices", "slices"),
        (drilldown.render, "Drill-down", "drilldown"),
        (pareto.render, "Pareto", "pareto"),
        (review.render, "Review", "review"),
        (label.render, "Label", "label"),
        (judge.render, "Judge", "judge"),
    ]
    assert defaults == [True] + [False] * 8
    assert ran == [True]


def test_entry_point_runs_with_both_pages(paths: LabelPaths) -> None:
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception


def test_split_filter_shows_one_split(paths: LabelPaths) -> None:
    app = _run()
    app.radio(key="label_split").set_value("held out").run()
    assert _question(app) == "Question 2 about `__main__`?"
    assert _button(app, "◀ Previous").disabled
    _button(app, "Next ▶").click().run()
    assert _question(app) == "Question 3 about `__main__`?"
    assert _button(app, "Next ▶").disabled  # c01 is tuning, so not in this queue

    app.radio(key="label_split").set_value("tuning").run()
    assert _question(app) == "Question 1 about `__main__`?"
    app = _label(app, "pass", 3, "pass")
    assert "every tuning item has a round 1 label" in app.success[-1].value
    assert [label.item_id for label in LabelLog.read(paths.labels).history] == ["c01"]

    app.radio(key="label_split").set_value("all").run()
    assert _question(app) in {"Question 2 about `__main__`?", "Question 3 about `__main__`?"}
