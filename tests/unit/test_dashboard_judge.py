"""Tests for the Judge page and for reloading saved calibration and bias reports."""

from __future__ import annotations

import dataclasses
import json
import shutil
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from ragjury.analysis.bias import BiasReport, MetricShift, ScoreChange, bias_report_from_dict
from ragjury.analysis.calibration import (
    CalibrationReport,
    Disagreement,
    MetricAgreement,
    report_from_dict,
)
from ragjury.dashboard.views.judge import load_reports, matrix_chart

DOCS = Path(__file__).parents[2] / "docs" / "calibration"

FAITH = MetricAgreement(
    metric="faithfulness",
    labels=("pass", "fail"),
    n=3,
    kappa=0.4,
    agreement=2 / 3,
    matrix=((1, 1), (0, 1)),
    disagreements=(Disagreement("c01", "q001", "pass", "fail", 0.5, "one claim unsupported"),),
    judge_errors=1,
)
REPORT = CalibrationReport(
    split="heldout",
    items=4,
    labelled=3,
    unlabelled=("c04",),
    labellers=("Tester",),
    judge_model="judge-model",
    prompt_versions={"faithfulness": "faithfulness_v1"},
    cutoff=0.8,
    metrics=(
        FAITH,
        dataclasses.replace(
            FAITH,
            metric="relevance",
            labels=("3", "2", "1"),
            matrix=((3, 0, 0), (0, 0, 0), (0, 0, 0)),
            kappa=None,
            agreement=1.0,
            disagreements=(),
            judge_errors=0,
        ),
    ),
)
BIAS = BiasReport(
    items=3,
    judge_model="judge-model",
    cutoff=0.8,
    shifts=(
        MetricShift("position", "faithfulness", 3, 0.0, 0, 0, 0, 0, ()),
        MetricShift(
            "length",
            "correctness",
            2,
            -0.5,
            1,
            0,
            1,
            1,
            (ScoreChange("c02", "q002", "pass", "fail"),),
        ),
    ),
)


def write(folder: Path, name: str, report: object) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(json.dumps(dataclasses.asdict(report)))  # type: ignore[call-overload]


# --- reloading reports -----------------------------------------------------------------------


def test_reports_survive_a_json_round_trip() -> None:
    again = report_from_dict(json.loads(json.dumps(dataclasses.asdict(REPORT))))
    assert again == REPORT
    assert bias_report_from_dict(json.loads(json.dumps(dataclasses.asdict(BIAS)))) == BIAS


def test_the_committed_reports_load() -> None:
    reports = load_reports(DOCS)
    assert reports.calibration["heldout-phi4.json"].split == "heldout"
    assert reports.calibration["heldout-phi4.json"].labelled == 30
    assert reports.bias["bias-phi4.json"].items == 50
    assert reports.unreadable == []


def test_broken_files_are_listed_not_raised(tmp_path: Path) -> None:
    (tmp_path / "notes.json").write_text('["not a report"]')
    (tmp_path / "broken.json").write_text("{")
    (tmp_path / "half.json").write_text('{"metrics": [{"metric": "relevance"}]}')
    (tmp_path / "readme.txt").write_text("ignored")
    reports = load_reports(tmp_path)
    assert sorted(reports.unreadable) == ["broken.json", "half.json", "notes.json"]
    assert load_reports(tmp_path / "missing").calibration == {}
    with pytest.raises(ValueError, match="not a calibration report"):
        report_from_dict({"metrics": []})
    with pytest.raises(ValueError, match="not a bias report"):
        bias_report_from_dict({"shifts": [{}]})


def test_matrix_chart_has_one_cell_per_label_pair() -> None:
    chart = matrix_chart(FAITH).to_dict()
    cells = next(iter(chart["datasets"].values()))
    assert [(c["human"], c["judge"], c["count"]) for c in cells] == [
        ("pass", "pass", 1),
        ("pass", "fail", 1),
        ("fail", "pass", 0),
        ("fail", "fail", 1),
    ]


# --- the page --------------------------------------------------------------------------------


def _page() -> None:
    from ragjury.dashboard.views.judge import render

    render()


def run(folder: Path, monkeypatch: pytest.MonkeyPatch) -> AppTest:
    monkeypatch.setenv("RAGJURY_CALIBRATION_DIR", str(folder))
    return AppTest.from_function(_page, default_timeout=30).run()


def test_page_shows_calibration_and_bias(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write(tmp_path, "heldout.json", REPORT)
    write(tmp_path, "bias.json", BIAS)
    app = run(tmp_path, monkeypatch)
    assert not app.exception
    assert [m.label for m in app.metric] == ["Faithfulness", "Relevance"]
    assert [m.value for m in app.metric] == ["κ 0.40", "κ n/a"]
    captions = " ".join(c.value for c in app.caption)
    assert "held-out split · 3 of 4 items labelled by Tester" in captions
    assert "Agreement 67% · n=3 · 1 judge error(s)" in captions
    assert "never tune the judge" in app.info[0].value
    assert "You and the judge agree on every item." in app.success[0].value
    disagreements, shifts, changed = (df.value for df in app.dataframe)
    assert disagreements.to_dict("records") == [
        {
            "item": "c01",
            "question": "q001",
            "you": "pass",
            "judge": "fail (0.50)",
            "judge's reasoning": "one claim unsupported",
        },
    ]
    assert list(shifts["change"]) == ["Passages reversed", "Answer padded"]
    assert list(shifts["verdicts changed"]) == ["0 of 3", "1 of 2"]
    assert list(shifts["mean change"]) == ["+0.000", "-0.500"]
    assert changed.to_dict("records") == [
        {
            "change": "Answer padded",
            "metric": "correctness",
            "item": "c02",
            "question": "q002",
            "before": "pass",
            "after": "fail",
        },
    ]


def test_page_picks_the_heldout_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write(tmp_path, "a-tuning.json", dataclasses.replace(REPORT, split="tuning"))
    write(tmp_path, "b-heldout.json", REPORT)
    app = run(tmp_path, monkeypatch)
    assert app.selectbox(key="judge_calibration").value == "b-heldout.json"
    app.selectbox(key="judge_calibration").set_value("a-tuning.json").run()
    assert "tuning split" in " ".join(c.value for c in app.caption)
    assert not any("never tune" in i.value for i in app.info)  # held-out warning gone


def test_page_without_reports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "junk.json").write_text("{")
    app = run(tmp_path, monkeypatch)
    assert not app.exception
    infos = [i.value for i in app.info]
    assert "No calibration report yet" in infos[0] and "No bias report yet" in infos[1]
    assert "junk.json" in app.warning[0].value


def test_page_on_the_committed_reports(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    shutil.copytree(DOCS, tmp_path / "reports")
    app = run(tmp_path / "reports", monkeypatch)
    assert not app.exception
    assert [m.value for m in app.metric] == ["κ 0.35", "κ 0.29", "κ 0.46"]


def test_page_invites_a_click_for_the_full_reasoning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(tmp_path, "heldout.json", REPORT)
    app = run(tmp_path, monkeypatch)
    assert any("Click a row" in c.value for c in app.caption)


def _detail() -> None:
    from ragjury.analysis.calibration import Disagreement
    from ragjury.dashboard.views.judge import _disagreement_detail

    _disagreement_detail(
        Disagreement("c07", "q007", "fail", "pass", 1.0, "Says `--port`; *all* claims $ok$. " * 20)
    )


def test_detail_shows_the_whole_reasoning_as_written() -> None:
    app = AppTest.from_function(_detail, default_timeout=30).run()
    assert not app.exception
    header, body = (m.value for m in app.markdown)
    assert header == "**c07 · q007** · you: **fail** · judge: **pass (1.00)**"
    assert body.count("`--port`") == 20  # all of it, code kept as code
    assert "\\*all\\*" in body and "\\$ok\\$" in body  # Markdown shown literally
