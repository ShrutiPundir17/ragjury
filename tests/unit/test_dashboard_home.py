"""Tests for the Home page and the dashboard's run-store access."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from ragjury.dashboard.runs import (
    RunInfo,
    load_runs,
    load_snapshot,
    metric_mean,
    metric_values,
    p95_latency,
    store_stamp,
)
from ragjury.dashboard.views.home import config_history, gate_report, trend
from ragjury.gate.check import GateReport
from ragjury.gate.snapshot import QuestionScores, RunSnapshot, snapshot_from_store, write_snapshot
from ragjury.store.db import RunStore
from ragjury.store.models import Result, Run

GATE_YAML = """\
baseline: baseline.json
alpha: 0.05
min_questions_for_test: 50
metrics:
  recall: { floor: 0.5, max_drop: 0.05 }
  faithfulness: { floor: 0.8, max_drop: 0.05 }
  correctness: { floor: 0.5, max_drop: 0.07 }
  refusal: { floor: 0.5, max_drop: 0.10 }
latency:
  max_increase: 0.30
"""


def add_run(
    store: RunStore,
    run_id: str,
    *,
    hour: int,
    config: str = "baseline",
    recall: float = 1.0,
    faithfulness: float | None = 1.0,
    status: str = "completed",
    cached: bool = True,
) -> None:
    """A run of 10 answerable questions and 2 that should be declined."""
    judged = faithfulness is not None
    store.add_run(
        Run(
            id=run_id,
            created_at=datetime(2026, 12, 30, hour, tzinfo=UTC),
            config_name=config,
            config_hash=f"hash-{config}",
            config_json="{}",
            dataset_path="golden.jsonl",
            dataset_hash="d",
            corpus_hash="c",
            k=5,
            n_questions=12,
            judge_model="judge-model" if judged else None,
            status=status,
        )
    )
    results = [
        Result(
            run_id=run_id,
            question_id=f"q{i:02d}",
            question_type="factual",
            hit=1.0,
            recall=recall,
            faithfulness=faithfulness,
            correctness=("pass" if i % 5 else "fail") if judged else None,
            latency_ms=1000.0 + 100 * i,
            cached=cached,
        )
        for i in range(10)
    ]
    results += [
        Result(
            run_id=run_id,
            question_id=f"u{i}",
            question_type="unanswerable",
            correctness="fail" if judged else None,
            refusal_correct=(i == 0) if judged else None,
            latency_ms=900.0,
            cached=cached,
        )
        for i in range(2)
    ]
    store.add_results(results)


@pytest.fixture
def db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A store with two baseline runs and one weaker run, and a gate on the first run."""
    path = tmp_path / "runs.db"
    store = RunStore(path)
    add_run(store, "run-1", hour=8)
    add_run(store, "run-2", hour=9, recall=0.9)
    add_run(store, "run-3", hour=10, config="weak", recall=0.4, faithfulness=0.5)
    add_run(store, "run-x", hour=11, status="failed")
    write_snapshot(tmp_path / "baseline.json", snapshot_from_store(store, "run-1"))
    store.close()
    (tmp_path / "gate.yaml").write_text(GATE_YAML)
    monkeypatch.setenv("RAGJURY_DB", str(path))
    monkeypatch.setenv("RAGJURY_GATE_CONFIG", str(tmp_path / "gate.yaml"))
    load_runs.clear()
    load_snapshot.clear()
    return path


def info(run_id: str, hour: int, config: str = "baseline") -> RunInfo:
    return RunInfo(
        run_id, datetime(2026, 12, 30, hour, tzinfo=UTC), config, "h", None, 1, "completed"
    )


# --- run store access --------------------------------------------------------------------


def test_load_runs_lists_completed_runs_newest_first(db: Path) -> None:
    runs = load_runs(str(db), store_stamp(db))
    assert [r.id for r in runs] == ["run-3", "run-2", "run-1"]
    assert runs[0].label == "run-3 · weak · 2026-12-30 10:00"


def test_a_missing_store_is_not_created(tmp_path: Path) -> None:
    path = tmp_path / "none.db"
    assert load_runs(str(path), store_stamp(path)) == []
    assert not path.exists()
    assert store_stamp(path) == 0.0


def test_the_stamp_changes_when_the_store_is_written(db: Path) -> None:
    before = store_stamp(db)
    store = RunStore(db)
    add_run(store, "run-4", hour=12)
    store.close()
    assert store_stamp(db) > before
    assert load_runs(str(db), store_stamp(db))[0].id == "run-4"


def test_metric_helpers() -> None:
    snapshot = RunSnapshot(
        "r",
        "c",
        "h",
        "d",
        "c",
        5,
        None,
        {
            "a": QuestionScores(recall=1.0, latency_ms=100.0, cached=False),
            "b": QuestionScores(recall=0.0, latency_ms=300.0, cached=False),
            "c": QuestionScores(latency_ms=200.0, cached=False),
        },
    )
    assert metric_values(snapshot, "recall") == [1.0, 0.0]
    assert metric_mean(snapshot, "recall") == 0.5
    assert metric_mean(snapshot, "faithfulness") is None
    assert p95_latency(snapshot) is None  # fewer than 5 live answers
    many = {f"q{i}": QuestionScores(latency_ms=float(i), cached=False) for i in range(1, 101)}
    assert p95_latency(RunSnapshot("r", "c", "h", "d", "c", 5, None, many)) == pytest.approx(95.05)


# --- page logic --------------------------------------------------------------------------


def test_config_history_keeps_the_same_config_up_to_the_run() -> None:
    runs = [info("a", 8), info("b", 9, "other"), info("c", 10), info("d", 11)]
    assert [r.id for r in config_history(runs, runs[2])] == ["a", "c"]
    assert [r.id for r in config_history(runs, runs[3], limit=2)] == ["c", "d"]


def test_trend_skips_runs_without_a_value() -> None:
    values = {"a": 0.5, "b": None, "c": 0.7}
    snapshots = {k: RunSnapshot(k, "c", "h", "d", "c", 5, None) for k in values}
    points = trend(
        [info("a", 8), info("b", 9), info("c", 10)],
        snapshots.__getitem__,
        lambda s: values[s.run_id],
    )
    assert points == [0.5, 0.7]


def test_gate_report_explains_a_missing_config(db: Path, tmp_path: Path) -> None:
    snapshot = load_snapshot(str(db), store_stamp(db), "run-2")
    outcome = gate_report(snapshot, tmp_path / "missing.yaml")
    assert isinstance(outcome, str)
    assert "missing.yaml" in outcome
    report = gate_report(snapshot, tmp_path / "gate.yaml")
    assert isinstance(report, GateReport)
    assert report.baseline.run_id == "run-1"


# --- the page ----------------------------------------------------------------------------


def _page() -> None:
    from ragjury.dashboard.views.home import render

    render()


def _app() -> AppTest:
    return AppTest.from_function(_page, default_timeout=30).run()


def _selected(app: AppTest) -> str:
    run = app.selectbox[0].value
    assert isinstance(run, RunInfo)
    return run.id


def _metrics(app: AppTest) -> dict[str, tuple[str, str]]:
    return {m.label: (m.value, m.delta) for m in app.metric}


def test_page_shows_the_newest_run_and_its_gate_verdict(db: Path) -> None:
    app = _app()
    assert not app.exception
    assert _selected(app) == "run-3"
    assert app.error[0].value.startswith("Fails the quality gate against baseline")
    assert "Recall@5" in app.error[0].value
    metrics = _metrics(app)
    assert metrics["Recall@5"] == ("0.400", "-0.600")
    assert metrics["Faithfulness"] == ("0.500", "-0.500")
    assert metrics["p95 latency"] == ("n/a", "")
    captions = [c.value for c in app.caption]
    assert "95% CI [0.400, 0.400] · n=10 · floor 0.5 · :red[fail]" in captions
    assert any("came from the LLM cache" in c for c in captions)


def test_page_shows_a_passing_run_with_its_trend(db: Path) -> None:
    app = _app()
    app.selectbox[0].select_index(1).run()
    assert _selected(app) == "run-2"
    assert app.success[0].value.startswith("Passes the quality gate against baseline `run-1`")
    assert "floors only" in app.success[0].value
    recall = next(m for m in app.metric if m.label == "Recall@5")
    assert (recall.value, recall.delta) == ("0.900", "-0.100")
    assert recall.proto.chart_data == [1.0, 0.9]


def test_page_marks_the_baseline_run(db: Path) -> None:
    app = _app()
    app.selectbox[0].select_index(2).run()
    assert app.info[0].value == "This run is the gate baseline (`run-1`)."
    assert not app.error


def test_page_on_an_unjudged_run(db: Path) -> None:
    store = RunStore(db)
    add_run(store, "run-new", hour=13, faithfulness=None, cached=False)
    store.close()
    app = _app()
    assert _selected(app) == "run-new"
    assert any(i.value == "Not judged yet: run `ragjury judge run-new`." for i in app.info)
    metrics = _metrics(app)
    assert metrics["Faithfulness"] == ("n/a", "")
    assert metrics["p95 latency"][0] == "1.8 s"
    assert "No scores: the run is not judged." in [c.value for c in app.caption]


def test_page_without_a_gate_config(
    db: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("RAGJURY_GATE_CONFIG", str(tmp_path / "nope.yaml"))
    app = _app()
    assert not app.exception
    assert app.warning[0].value.startswith("Gate not checked:")
    assert _metrics(app)["Recall@5"] == ("0.400", "")


def test_page_without_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAGJURY_DB", str(tmp_path / "empty.db"))
    load_runs.clear()
    app = _app()
    assert not app.exception
    assert "No completed runs" in app.info[0].value
    assert not (tmp_path / "empty.db").exists()


def test_page_on_the_real_gate_config(db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "RAGJURY_GATE_CONFIG", str(Path(__file__).parents[2] / "configs" / "gate.yaml")
    )
    app = _app()
    assert not app.exception
    assert app.error  # 12 shared-nothing questions against the committed baseline: floors fail
    assert app.expander[0].label == "Full gate report"
