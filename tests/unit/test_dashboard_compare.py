"""Tests for the Compare page."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from ragjury.analysis.compare import LatencyDelta, MetricDelta
from ragjury.analysis.stats import ConfidenceInterval
from ragjury.dashboard.runs import RunInfo, load_runs, load_snapshot
from ragjury.dashboard.views.compare import (
    change_chart,
    config_table,
    metrics_table,
    significance_level,
    summary,
)
from ragjury.store.db import RunStore
from tests.runstore import add_run

BASE = {"name": "baseline", "top_k": 5, "prompt_id": "grounded_v1", "reranker": None}
WEAK = {**BASE, "name": "weak", "top_k": 1}


@pytest.fixture
def db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "runs.db"
    store = RunStore(path)
    add_run(store, "run-1", hour=8, config_json=json.dumps(BASE))
    add_run(store, "run-2", hour=9, config_json=json.dumps(BASE))
    add_run(store, "run-3", hour=10, config="weak", recall=0.4, config_json=json.dumps(WEAK), k=1)
    store.close()
    monkeypatch.setenv("RAGJURY_DB", str(path))
    monkeypatch.setenv("RAGJURY_GATE_CONFIG", str(tmp_path / "no-gate.yaml"))
    load_runs.clear()
    load_snapshot.clear()
    return path


def ci(mean: float, low: float, high: float, n: int = 10) -> ConfidenceInterval:
    return ConfidenceInterval(mean, low, high, n, 0.95)


DELTAS = [
    MetricDelta(
        "recall", ci(0.8, 0.7, 0.9), ci(0.5, 0.4, 0.6), 10, ci(-0.3, -0.4, -0.2), 0.0004, "worse"
    ),
    MetricDelta(
        "faithfulness",
        ci(0.9, 0.8, 1.0),
        ci(0.95, 0.9, 1.0),
        10,
        ci(0.05, 0.0, 0.1),
        0.3,
        "no significant change",
    ),
    MetricDelta(
        "correctness", ci(0.5, 0.4, 0.6), ci(0.9, 0.8, 1.0), 10, ci(0.4, 0.3, 0.5), 0.01, "better"
    ),
    MetricDelta("refusal", None, ci(1.0, 1.0, 1.0, 2), 0, None, None, "not comparable"),
]


def test_metrics_table_colours_significant_changes() -> None:
    table = metrics_table(DELTAS, LatencyDelta(1000.0, 1500.0, 0.5), 5, 5)
    rows = table.splitlines()
    assert rows[2] == (
        "| Recall@5 | 0.800 | 0.500 | :red[-0.300 [-0.400, -0.200]] | <0.001 | 10 "
        "| :red[**worse**] |"
    )
    assert rows[3].endswith(
        "| +0.050 [+0.000, +0.100] | 0.300 | 10 | :gray[no significant change] |"
    )
    assert ":green[+0.400 [+0.300, +0.500]]" in rows[4]
    assert rows[5] == "| Refusal accuracy | n/a | 1.000 | n/a | n/a | 0 | :gray[not comparable] |"
    assert rows[6] == "| p95 latency | 1.0 s | 1.5 s | +50% | n/a | n/a | :gray[not tested] |"


def test_metrics_table_names_recall_at_k_when_cut_offs_differ() -> None:
    table = metrics_table(DELTAS[:1], LatencyDelta(None, None, None), 5, 1)
    assert "| Recall@k |" in table
    assert "not comparable: answers came from the LLM cache" in table


def test_summary() -> None:
    assert summary(DELTAS, 5, 5) == (
        "Run B is significantly better on Correctness (pass rate) and significantly worse "
        "on Recall@5.",
        "error",
    )
    assert summary(DELTAS[2:], 5, 5)[1] == "success"
    assert summary(DELTAS[1:2], 5, 5) == (
        "No metric changed significantly between run A and run B.",
        "info",
    )


def test_change_chart_has_one_bar_per_comparable_metric() -> None:
    spec = change_chart(DELTAS, 5, 5).to_dict()
    rows = spec["datasets"][spec["layer"][1]["data"]["name"]]
    assert [r["metric"] for r in rows] == ["Recall@5", "Faithfulness", "Correctness (pass rate)"]
    assert rows[0]["result"] == "worse"


def test_config_table_marks_missing_values() -> None:
    assert config_table([("top_k", 5, 1), ("reranker", None, "bge")]).splitlines()[2:] == [
        "| `top_k` | `5` | `1` |",
        "| `reranker` | — | `bge` |",
    ]


def test_significance_level_follows_the_gate(tmp_path: Path) -> None:
    gate = tmp_path / "gate.yaml"
    gate.write_text("baseline: b.json\nalpha: 0.01\nmetrics: {}\n")
    assert significance_level(gate) == 0.01
    assert significance_level(tmp_path / "missing.yaml") == 0.05


# --- the page ----------------------------------------------------------------------------


def _page() -> None:
    from ragjury.dashboard.views.compare import render

    render()


def _app() -> AppTest:
    return AppTest.from_function(_page, default_timeout=30).run()


def _ids(app: AppTest) -> tuple[str, str]:
    a, b = app.selectbox[0].value, app.selectbox[1].value
    assert isinstance(a, RunInfo) and isinstance(b, RunInfo)
    return a.id, b.id


def test_page_compares_the_two_newest_runs(db: Path) -> None:
    app = _app()
    assert not app.exception
    assert _ids(app) == ("run-2", "run-3")
    assert app.error[0].value == "Run B is significantly worse on Recall@k."
    assert app.warning[0].value == "Recall is at k = 5 in run A and k = 1 in run B."
    markdown = [m.value for m in app.markdown]
    assert any(":red[-0.600 [-0.600, -0.600]]" in m for m in markdown)
    assert "1 setting differs:" in markdown
    diff = markdown[markdown.index("1 setting differs:") + 1]
    assert "| `top_k` | `5` | `1` |" in diff
    assert "`name`" not in diff
    assert app.expander[0].label == "All settings"
    assert len(app.get("vega_lite_chart")) == 1


def test_page_on_identical_configs(db: Path) -> None:
    app = _app()
    app.selectbox[1].select_index(2).run()
    assert _ids(app) == ("run-2", "run-1")
    assert app.info[0].value == "No metric changed significantly between run A and run B."
    assert app.success[0].value.startswith("Same pipeline settings")


def test_page_asks_for_two_different_runs(db: Path) -> None:
    app = _app()
    app.selectbox[0].select_index(0).run()
    assert app.info[0].value == "Pick two different runs."
    assert not app.markdown


def test_page_needs_two_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "one.db"
    store = RunStore(path)
    add_run(store, "run-1", hour=8)
    store.close()
    monkeypatch.setenv("RAGJURY_DB", str(path))
    load_runs.clear()
    app = _app()
    assert not app.exception
    assert app.info[0].value.startswith("Comparing needs two completed runs")
