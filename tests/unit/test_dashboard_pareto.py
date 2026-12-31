"""Tests for the Pareto page."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from ragjury.dashboard.runs import (
    RunInfo,
    load_reference_price,
    load_runs,
    load_snapshot,
    load_tokens,
)
from ragjury.dashboard.views.pareto import (
    RunRow,
    chart_rows,
    front_ids,
    missing_note,
    scatter,
    significant,
    table_rows,
)
from ragjury.store.db import RunStore
from tests.runstore import add_run

PRICES = Path(__file__).parents[2] / "configs" / "prices.yaml"


def run(run_id: str, config: str = "c") -> RunInfo:
    return RunInfo(
        id=run_id,
        created_at=datetime(2026, 12, 30, tzinfo=UTC),
        config_name=config,
        config_hash="h",
        judge_model="j",
        n_questions=12,
        status="completed",
    )


def row(run_id: str, correctness: float | None, cost: float | None, p95: float | None) -> RunRow:
    return RunRow(run(run_id, config=f"cfg-{run_id}"), correctness, cost, p95)


ROWS = [
    row("cheap", 0.70, 0.010, 5.0),
    row("best", 0.95, 0.040, 2.0),
    row("beaten", 0.80, 0.050, None),
    # Three tokens cheaper than "best" but less correct: equal at 3 significant figures.
    row("noise", 0.93, 0.0399998, 9.0),
    row("unjudged", None, 0.001, 1.0),
]


def test_significant() -> None:
    assert significant(0.0399998) == 0.04
    assert significant(123456.0) == 123000.0
    assert significant(0.0) == 0.0


def test_fronts_ignore_tiny_differences_and_unjudged_runs() -> None:
    assert front_ids(ROWS, "cost") == {"cheap", "best"}
    assert front_ids(ROWS, "p95_s") == {"best"}


def test_chart_rows_are_cheapest_first_with_front_flags() -> None:
    points = chart_rows(ROWS, "cost")
    assert [(p["run"], p["front"]) for p in points] == [
        ("cheap", True),
        ("noise", False),
        ("best", True),
        ("beaten", False),
    ]
    assert points[0]["group"] == "Pareto front" and points[1]["group"] == "Beaten on both"
    spec = scatter(points, x_title="Cost", x_format="$.4f").to_dict()
    assert len(spec["layer"]) == 3
    assert spec["layer"][0]["mark"]["interpolate"] == "step-after"


def test_table_marks_each_front() -> None:
    table = {r["Config"]: r for r in table_rows(ROWS)}
    assert (table["cfg-best"]["Front (cost)"], table["cfg-best"]["Front (latency)"]) == ("✓", "✓")
    assert (table["cfg-cheap"]["Front (cost)"], table["cfg-cheap"]["Front (latency)"]) == ("✓", "")
    assert table["cfg-unjudged"]["Correctness"] is None


def test_missing_notes() -> None:
    assert missing_note(ROWS, "p95_s") == (
        "Not plotted: 1 not judged yet; 1 mostly answered from the LLM cache, so their "
        "latency was not measured."
    )
    assert missing_note(ROWS, "cost") == "Not plotted: 1 not judged yet."
    assert missing_note(ROWS[:2], "cost") is None
    assert missing_note([row("x", 0.5, None, 1.0)], "cost") == (
        "Not plotted: 1 without token counts."
    )
    retrieval = RunRow(replace(run("r"), mode="retrieval"), None, None, None)
    assert missing_note([retrieval], "cost") == (
        "Not plotted: 1 retrieval-only (no answers to score)."
    )


def test_describe_names_retrieval_only_runs() -> None:
    from ragjury.dashboard.components.runs import describe

    retrieval = replace(run("r"), mode="retrieval")
    assert describe(retrieval).endswith("retrieval only, no answers")
    assert describe(run("f")).endswith("judged by j")


@pytest.fixture
def db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "runs.db"
    store = RunStore(path)
    add_run(store, "run-1", hour=8, config="small", cached=False, tokens=(1000, 100))
    add_run(
        store, "run-2", hour=9, config="big", cached=False, tokens=(4000, 200), correctness="pass"
    )
    add_run(store, "run-3", hour=10, config="cached", cached=True, tokens=(4000, 200))
    store.close()
    monkeypatch.setenv("RAGJURY_DB", str(path))
    monkeypatch.setenv("RAGJURY_PRICES", str(PRICES))
    for loader in (load_runs, load_snapshot, load_tokens, load_reference_price):
        loader.clear()
    return path


def _page() -> None:
    from ragjury.dashboard.views.pareto import render

    render()


def _app() -> AppTest:
    return AppTest.from_function(_page, default_timeout=30).run()


def test_page_plots_both_planes(db: Path) -> None:
    app = _app()
    assert not app.exception
    assert len(app.get("vega_lite_chart")) == 2
    assert "Qwen3.5 9B" in app.caption[0].value
    table = app.dataframe[0].value
    assert list(table["Config"]) == ["cached", "big", "small"]
    assert list(table["Front (cost)"]) == ["", "✓", "✓"]
    # The cached run answered nothing live, so it has no latency and no latency front.
    assert list(table["Front (latency)"]) == ["", "✓", ""]
    assert any("latency was not measured" in c.value for c in app.caption)


def test_page_without_a_price(db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAGJURY_PRICES", str(tmp_path / "none.yaml"))
    load_reference_price.clear()
    app = _app()
    assert not app.exception
    assert "Costs are not shown" in app.warning[0].value
    assert any(i.value.startswith("No run has both") for i in app.info)
    assert len(app.get("vega_lite_chart")) == 1


def test_page_without_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAGJURY_DB", str(tmp_path / "none.db"))
    load_runs.clear()
    app = _app()
    assert not app.exception
    assert "No completed runs" in app.info[0].value
