"""Tests for the quality gate: config, snapshots, the checks, the report and the CLI."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner
from typer.testing import Result as CliResult

from ragjury import cli
from ragjury.gate.check import check_gate, check_latency, check_metric, render_markdown
from ragjury.gate.config import GateConfig, GateConfigError, LatencyRule, load_gate_config
from ragjury.gate.snapshot import (
    QuestionScores,
    RunSnapshot,
    SnapshotError,
    read_snapshot,
    snapshot_from_store,
    write_snapshot,
)
from ragjury.store.db import RunStore
from ragjury.store.models import Result, Run

REPO_CONFIG = Path(__file__).parents[2] / "configs" / "gate.yaml"


def snap(
    n: int = 60,
    *,
    recall: float = 0.9,
    faith: float = 0.95,
    corr: float = 1.0,
    run_id: str = "run-base",
    latency: float | None = None,
    cached: bool = True,
    shift: float = 0.0,
) -> RunSnapshot:
    """``n`` answerable questions plus 10 that should be declined, with mild variation."""
    questions = {
        f"q{i:03d}": QuestionScores(
            recall=min(1.0, max(0.0, recall + (0.1 if i % 2 else -0.1) - shift)),
            faithfulness=min(1.0, max(0.0, faith + (0.05 if i % 3 else -0.05) - shift)),
            correctness=corr if i % 4 else 1.0 - corr,
            latency_ms=latency,
            cached=cached,
        )
        for i in range(n)
    }
    for i in range(10):
        questions[f"u{i:02d}"] = QuestionScores(
            refusal=float(i != 0), latency_ms=latency, cached=cached
        )
    return RunSnapshot(run_id, "baseline", "hash-a", "data-a", "corpus-a", 5, "phi4:14b", questions)


CONFIG = GateConfig.model_validate(
    {
        "baseline": "gate_baseline.json",
        "metrics": {
            "recall": {"floor": 0.75, "max_drop": 0.05},
            "faithfulness": {"floor": 0.80, "max_drop": 0.05},
            "correctness": {"floor": 0.65, "max_drop": 0.07},
            "refusal": {"floor": 0.70, "max_drop": 0.10},
        },
        "latency": {"max_increase": 0.30},
    }
)


# --- config ----------------------------------------------------------------------------------


def test_repo_config_loads_with_the_plan_thresholds() -> None:
    config = load_gate_config(REPO_CONFIG)
    assert config.baseline == REPO_CONFIG.parent / "gate_baseline.json"
    assert (config.alpha, config.min_questions_for_test) == (0.05, 50)
    assert {m: (t.floor, t.max_drop) for m, t in config.metrics.items()} == {
        "recall": (0.75, 0.05),
        "faithfulness": (0.80, 0.05),
        "correctness": (0.65, 0.07),
        "refusal": (0.70, 0.10),
    }
    assert config.latency == LatencyRule(max_increase=0.30)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("- a list", "must be a YAML mapping"),
        ("baseline: [", "invalid YAML"),
        ("baseline: b.json\nmetrics: {recall: {floor: 2, max_drop: 0.1}}", "invalid gate config"),
        ("baseline: b.json\nmetrics: {mrr: {floor: 0.5, max_drop: 0.1}}", "invalid gate config"),
    ],
)
def test_bad_configs_are_rejected(tmp_path: Path, text: str, message: str) -> None:
    path = tmp_path / "gate.yaml"
    path.write_text(text)
    with pytest.raises(GateConfigError, match=message):
        load_gate_config(path)
    with pytest.raises(GateConfigError, match="cannot read"):
        load_gate_config(tmp_path / "missing.yaml")


# --- snapshots -------------------------------------------------------------------------------


def stored_run(store: RunStore, run_id: str = "run-a", judged: bool = True, hour: int = 9) -> None:
    store.add_run(
        Run(
            id=run_id,
            created_at=datetime(2026, 12, 29, hour, tzinfo=UTC),
            config_name="baseline",
            config_hash="h",
            config_json="{}",
            dataset_path="g",
            dataset_hash="d",
            corpus_hash="c",
            k=5,
            n_questions=4,
            judge_model="phi4:14b" if judged else None,
        )
    )
    store.add_results(
        [
            Result(
                run_id=run_id,
                question_id="q1",
                question_type="factual",
                hit=1.0,
                recall=0.5,
                faithfulness=0.9 if judged else None,
                correctness="pass" if judged else None,
                latency_ms=120.0,
                cached=False,
            ),
            Result(
                run_id=run_id,
                question_id="q2",
                question_type="factual",
                hit=0.0,
                recall=0.0,
                correctness="partial" if judged else None,
                latency_ms=80.0,
                cached=True,
            ),
            # No gold spans: no recall, even though the column defaults would allow one.
            Result(run_id=run_id, question_id="q3", question_type="multi_hop", recall=0.0),
            Result(
                run_id=run_id,
                question_id="u1",
                question_type="unanswerable",
                correctness="fail" if judged else None,
                refusal_correct=True if judged else None,
            ),
            Result(
                run_id=run_id,
                question_id="q4",
                question_type="factual",
                hit=1.0,
                recall=1.0,
                latency_ms=99.0,
                error="timeout",
            ),
        ]
    )


def test_snapshot_reads_each_metric_from_the_store(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "runs.db")
    stored_run(store)
    snapshot = snapshot_from_store(store, "run-a")
    q = snapshot.questions
    assert (snapshot.k, snapshot.judge_model, snapshot.config_hash) == (5, "phi4:14b", "h")
    assert (q["q1"].recall, q["q1"].faithfulness, q["q1"].correctness) == (0.5, 0.9, 1.0)
    assert q["q2"].correctness == 0.0  # partial is not a pass
    assert q["q3"].recall is None  # no gold spans
    # A should-decline question counts for refusal, never for correctness.
    assert (q["u1"].correctness, q["u1"].refusal) == (None, 1.0)
    assert q["q4"].latency_ms is None  # a failed answer's time is not a latency
    with pytest.raises(SnapshotError, match="no run run-x"):
        snapshot_from_store(store, "run-x")
    store.close()


def test_snapshot_round_trip(tmp_path: Path) -> None:
    original = snap(3, latency=100.0)
    write_snapshot(tmp_path / "b" / "base.json", original)
    assert read_snapshot(tmp_path / "b" / "base.json") == original
    (tmp_path / "bad.json").write_text('{"run_id": "x"}')
    with pytest.raises(SnapshotError, match="not a run snapshot"):
        read_snapshot(tmp_path / "bad.json")
    with pytest.raises(SnapshotError, match="cannot read baseline"):
        read_snapshot(tmp_path / "missing.json")


# --- the checks ------------------------------------------------------------------------------


def test_identical_run_passes_every_check() -> None:
    base = snap()
    report = check_gate(replace(base, run_id="run-again"), base, CONFIG)
    assert report.passed and report.rule == "full"
    assert [c.status for c in report.checks] == ["pass"] * 4 + ["skip"]
    assert all(c.change == 0 for c in report.checks[:4])
    assert "Same pipeline config as the baseline." in report.notes


def test_below_the_floor_fails_even_on_the_smoke_set() -> None:
    base = snap(20)
    report = check_gate(snap(20, recall=0.6, run_id="run-bad"), base, CONFIG)
    assert report.rule == "floors only" and not report.passed
    recall = report.checks[0]
    assert recall.status == "fail" and "below the floor 0.75" in recall.reason
    # The comparison with the baseline is still reported.
    assert recall.baseline == pytest.approx(0.9) and recall.candidate == pytest.approx(0.6)
    assert recall.change == pytest.approx(-0.3) and recall.paired == 20
    assert recall.p_value is not None and recall.p_value < 0.001


def test_significant_drop_fails_on_the_full_set() -> None:
    report = check_gate(snap(shift=0.1, run_id="run-worse"), snap(), CONFIG)
    recall, faith = report.checks[0], report.checks[1]
    assert recall.status == "fail" and "significant regression" in recall.reason
    assert recall.change == pytest.approx(-0.1) and recall.p_value is not None
    assert recall.p_value < 0.05 and recall.paired == 60
    assert faith.status == "fail" and not report.passed


def test_the_same_drop_is_a_warning_on_the_smoke_set() -> None:
    report = check_gate(snap(20, shift=0.1, run_id="run-worse"), snap(20), CONFIG)
    recall = report.checks[0]
    assert recall.status == "warn" and "too few shared questions" in recall.reason
    assert report.passed  # still above the floors


def test_a_small_or_insignificant_drop_does_not_fail() -> None:
    base = snap()
    small = check_metric(
        "recall", snap(shift=0.03), base, floor=0.5, max_drop=0.05, rule="full", alpha=0.05
    )
    assert small.status == "pass"
    # One question falls a lot: the mean drops 0.08 but the paired test cannot rule out chance.
    questions = dict(base.questions)
    questions["q000"] = replace(questions["q000"], recall=0.0)
    questions["q001"] = replace(questions["q001"], recall=0.0)
    questions["q003"] = replace(questions["q003"], recall=0.0)
    lucky = replace(base, questions=questions)
    check = check_metric("recall", lucky, base, floor=0.5, max_drop=0.02, rule="full", alpha=0.01)
    assert check.status == "warn" and "not significant" in check.reason


def test_an_unjudged_run_fails_the_judge_metrics() -> None:
    base = snap()
    unjudged = replace(
        base,
        judge_model=None,
        questions={
            q: replace(s, faithfulness=None, correctness=None, refusal=None)
            for q, s in base.questions.items()
        },
    )
    report = check_gate(unjudged, base, CONFIG)
    statuses = {c.metric: c.status for c in report.checks}
    assert statuses == {
        "recall": "pass",
        "faithfulness": "fail",
        "correctness": "fail",
        "refusal": "fail",
        "latency_p95": "skip",
    }
    assert "judge the run first" in report.checks[1].reason
    assert any("Judged by nobody" in note for note in report.notes)


def test_no_shared_questions_checks_floors_only() -> None:
    base = snap(5)
    other = replace(
        snap(5), run_id="run-x", questions={f"z{k}": v for k, v in snap(5).questions.items()}
    )
    check = check_metric("recall", other, base, floor=0.5, max_drop=0.05, rule="full", alpha=0.05)
    assert check.status == "pass" and "no shared scored questions" in check.reason


def test_latency_rules() -> None:
    rule = LatencyRule(max_increase=0.3)
    base = snap(latency=100.0, cached=False)
    assert check_latency(snap(latency=120.0, cached=False), base, rule, "full").status == "pass"
    slow = check_latency(snap(latency=200.0, cached=False), base, rule, "full")
    assert slow.status == "fail" and slow.change == pytest.approx(1.0)
    assert "rose +100%" in slow.reason
    assert (
        check_latency(snap(latency=200.0, cached=False), base, rule, "floors only").status == "warn"
    )
    cached = check_latency(snap(latency=1.0, cached=True), base, rule, "full")
    assert cached.status == "skip" and "the run came from the LLM cache" in cached.reason
    assert check_latency(base, snap(latency=1.0), rule, "full").reason.startswith(
        "most answers in the baseline"
    )


def test_notes_flag_incomparable_runs() -> None:
    base = snap()
    run = replace(
        base,
        run_id="run-x",
        judge_model="llama3.1:8b",
        corpus_hash="other",
        k=1,
        dataset_hash="smoke",
        config_hash="hash-b",
    )
    notes = check_gate(run, base, CONFIG).notes
    assert len(notes) == 4
    assert "Recall is at k = 1, the baseline's at k = 5." in notes


# --- the report ------------------------------------------------------------------------------


def test_markdown_report() -> None:
    report = check_gate(snap(shift=0.1, run_id="run-worse"), snap(), CONFIG)
    text = render_markdown(report)
    assert text.startswith("## RAGJury quality gate: ❌ failed\n")
    assert "Run `run-worse` (config `baseline`) against baseline `run-base`" in text
    assert "full rule: 70 shared questions, drops tested at alpha 0.05" in text
    assert "| Recall@5 | 0.800 [" in text and "| 0.9 → 0.800 (n=60) | -0.100 |" not in text
    assert "| 0.900 → 0.800 (n=60) | -0.100 |" in text and "❌ fail |" in text
    assert "| p95 latency | n/a | n/a | n/a | n/a | n/a | ⚪ skipped |" in text
    assert "- **Recall@5:** dropped 0.100 (allowed 0.05), p <0.001" in text
    assert "| -0.100 | <0.001 | ❌ fail |" in text
    passed = render_markdown(check_gate(snap(20, run_id="x"), snap(20), CONFIG))
    assert "✅ passed" in passed and "floors only: 30 shared questions" in passed


# --- the CLI ---------------------------------------------------------------------------------


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "gate.yaml").write_text(REPO_CONFIG.read_text())
    store = RunStore(tmp_path / "runs.db")
    stored_run(store, "run-a")
    stored_run(store, "run-b", judged=False, hour=10)
    store.close()
    return tmp_path


def invoke(*args: str) -> CliResult:
    return CliRunner().invoke(cli.app, list(args))


def test_cli_baseline_then_gate(repo: Path) -> None:
    result = invoke("baseline", "run-a")
    assert result.exit_code == 0, result.output
    assert "Baseline run-a (baseline, 5 questions, judged by phi4:14b)" in result.output
    assert read_snapshot(repo / "configs" / "gate_baseline.json").run_id == "run-a"

    # The tiny run is below the recall floor (0.5), so the gate fails with exit code 1.
    result = invoke("gate", "run-a", "--report", "out/gate_report.md")
    assert result.exit_code == 1
    report = (repo / "out" / "gate_report.md").read_text()
    assert "❌ failed" in report and "below the floor 0.75" in report
    assert "Report written to out/gate_report.md" in result.output

    # The newest run (run-b, unjudged) is checked by default.
    result = invoke("gate")
    assert result.exit_code == 1 and "Run `run-b`" in result.output


def test_cli_gate_passes_with_lenient_floors(repo: Path) -> None:
    invoke("baseline", "run-a")
    lenient = (repo / "configs" / "gate.yaml").read_text().replace("floor: 0.", "floor: 0.0")
    (repo / "configs" / "lenient.yaml").write_text(lenient)
    result = invoke("gate", "run-a", "--config", "configs/lenient.yaml")
    assert result.exit_code == 0, result.output
    assert "✅ passed" in result.output


def test_cli_gate_errors(repo: Path, tmp_path: Path) -> None:
    result = invoke("gate", "run-a")
    assert result.exit_code == 1 and "cannot read baseline" in result.output
    result = invoke("gate", "--db", str(tmp_path / "none.db"))
    assert result.exit_code == 1 and "no run store" in result.output
    invoke("baseline", "run-a")
    result = invoke("gate", "run-zzz")
    assert result.exit_code == 1 and "no run run-zzz" in result.output
    empty = RunStore(tmp_path / "empty.db")
    empty.close()
    result = invoke("gate", "--db", str(tmp_path / "empty.db"))
    assert result.exit_code == 1 and "has no runs" in result.output
