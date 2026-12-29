"""Tests for the judge bias tests: perturbations, comparison, the full run and the CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ragjury import cli
from ragjury.analysis.bias import (
    COMPARED,
    PADDING,
    bias_tests,
    compare,
    pad_answer,
    reverse_passages,
)
from ragjury.analysis.calibration import JudgeVerdicts
from ragjury.datagen.labels import CalibrationItem, LabelPaths, Passage, write_items
from ragjury.providers.client import LLMClient
from tests.unit.test_analysis_calibration import item
from tests.unit.test_judge import FAIL, JudgeProvider, make_judge

ALL_SUPPORTED = json.dumps(
    {"reasoning": "all supported", "claims": [{"claim": "a", "supported": True}]}
)
TWO = '{"reasoning": "padded", "score": 2}'


def two_passages(number: int = 1) -> CalibrationItem:
    return item(number).model_copy(
        update={
            "passages": (
                Passage(chunk_id="a.md#chunk_0", text="first"),
                Passage(chunk_id="b.md#chunk_1", text="second"),
            )
        }
    )


# --- perturbations ---------------------------------------------------------------------------


def test_reverse_passages_only_reorders() -> None:
    original = two_passages()
    reversed_ = reverse_passages(original)
    assert [p.chunk_id for p in reversed_.passages] == ["b.md#chunk_1", "a.md#chunk_0"]
    assert reversed_.answer == original.answer
    assert [p.chunk_id for p in original.passages] == ["a.md#chunk_0", "b.md#chunk_1"]


def test_pad_answer_appends_a_claim_free_paragraph() -> None:
    padded = pad_answer(item(1))
    assert padded.answer == "Answer 1." + PADDING
    assert padded.passages == item(1).passages
    assert "FastAPI" not in PADDING and len(PADDING.split()) > 20


# --- comparison ------------------------------------------------------------------------------


def verdict(item_id: str, faith: float | None = 1.0, rel: int | None = 3,
            corr: str | None = "pass") -> JudgeVerdicts:  # fmt: skip
    return JudgeVerdicts(item_id, faith, rel, corr, {}, {})


def test_compare_counts_flips_rises_and_falls() -> None:
    items = [item(1), item(2), item(3)]
    before = [verdict("c01", 1.0), verdict("c02", 0.9), verdict("c03", 0.5)]
    after = [verdict("c01", 0.5), verdict("c02", 0.85), verdict("c03", 0.5)]
    [shift] = compare(items, before, after, "position")
    assert (shift.metric, shift.n, shift.flips, shift.rises, shift.falls) == (
        "faithfulness", 3, 1, 0, 2,
    )  # fmt: skip
    assert shift.mean_change == pytest.approx((-0.5 - 0.05 + 0) / 3)
    # 0.9 -> 0.85 stays a pass at the 0.8 cut-off, so only c01 counts as a flip.
    [change] = shift.changes
    assert (change.item_id, change.before, change.after) == ("c01", "pass (1.00)", "fail (0.50)")


def test_compare_length_checks_every_metric_and_skips_errors() -> None:
    items = [item(1), item(2)]
    before = [verdict("c01"), verdict("c02", rel=None)]
    after = [verdict("c01", rel=2, corr="partial"), verdict("c02")]
    shifts = {s.metric: s for s in compare(items, before, after, "length")}
    assert tuple(shifts) == COMPARED["length"]
    assert shifts["faithfulness"].flips == 0 and shifts["faithfulness"].mean_change == 0
    assert (shifts["relevance"].n, shifts["relevance"].judge_errors) == (1, 1)
    assert [(c.before, c.after) for c in shifts["relevance"].changes] == [("3", "2")]
    assert shifts["correctness"].mean_change == pytest.approx(-0.25)
    assert [(c.before, c.after) for c in shifts["correctness"].changes] == [("pass", "partial")]


def test_compare_with_no_usable_items() -> None:
    [shift] = compare([item(1)], [verdict("c01", None)], [verdict("c01")], "position")
    assert (shift.n, shift.mean_change, shift.judge_errors) == (0, None, 1)


def test_compare_rejects_misaligned_verdicts() -> None:
    with pytest.raises(ValueError, match="same length"):
        compare([item(1)], [], [], "position")
    with pytest.raises(ValueError, match="out of order"):
        compare([item(1)], [verdict("c02")], [verdict("c01")], "position")


# --- the full run ----------------------------------------------------------------------------


def test_bias_tests_judge_each_version_through_the_production_path() -> None:
    # One item, one worker: faithfulness is asked as is, reversed, then padded.
    judge, provider = make_judge(
        {
            "faithfulness": [ALL_SUPPORTED, ALL_SUPPORTED, ALL_SUPPORTED],
            "relevance": ['{"reasoning": "x", "score": 3}'] * 2 + [TWO],
        }
    )
    seen: list[str] = []
    report = bias_tests(
        judge,
        [two_passages()],
        workers=1,
        progress=lambda step, *_: seen.append(step),
    )
    first, reversed_, padded = (r.prompt for r in provider.calls("faithfulness"))
    assert first.index("first") < first.index("second")
    assert reversed_.index("second") < reversed_.index("first")
    assert PADDING.strip() in padded and PADDING.strip() not in first
    shifts = {(s.perturbation, s.metric): s for s in report.shifts}
    assert set(shifts) == {("position", "faithfulness"), ("length", "faithfulness"),
                           ("length", "relevance"), ("length", "correctness")}  # fmt: skip
    assert shifts["position", "faithfulness"].flips == 0
    assert shifts["length", "relevance"].falls == 1
    assert (report.items, report.judge_model, report.cutoff) == (1, "judge-model", 0.8)
    assert seen == ["original", "position", "length"]
    # Without a progress callback it runs the same.
    assert bias_tests(judge, [two_passages()], workers=1).items == 1


# --- the CLI ---------------------------------------------------------------------------------


@pytest.fixture
def calibration_set(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_items(LabelPaths.in_dir(tmp_path / "labels").calibration_set,
                [item(1), item(2, "heldout")])  # fmt: skip
    # Correctness: pass for both originals, then fail for the first padded answer.
    provider = JudgeProvider({"correctness": ['{"reasoning": "ok", "score": "pass"}'] * 2
                                             + [FAIL]})  # fmt: skip
    monkeypatch.setattr(
        cli, "LLMClient", lambda cache: LLMClient({"ollama": provider}, cache=cache)
    )
    monkeypatch.chdir(tmp_path)


def invoke(*args: str) -> object:
    return CliRunner().invoke(cli.app, ["bias", "--labels-dir", "labels", "--workers", "1",
                                        "--cache-dir", "cache", *args])  # fmt: skip


@pytest.mark.usefixtures("calibration_set")
def test_cli_bias_prints_and_writes_the_report() -> None:
    result = invoke("--out", "reports/bias.json")
    output = result.output  # type: ignore[attr-defined]
    assert result.exit_code == 0, output  # type: ignore[attr-defined]
    assert "Bias tests on 2 items" in output
    assert "position → faithfulness: 0 of 2 labels changed · mean change +0.000" in output
    assert (
        "length → correctness: 1 of 2 labels changed · mean change -0.500 · 0 up, 1 down" in output
    )
    assert "c01 q001: pass → fail" in output
    report = json.loads(Path("reports/bias.json").read_text())
    assert [s["perturbation"] for s in report["shifts"]] == ["position"] + ["length"] * 3


@pytest.mark.usefixtures("calibration_set")
def test_cli_bias_split_and_checks() -> None:
    result = invoke("--split", "heldout")
    assert result.exit_code == 0 and "Bias tests on 1 items" in result.output  # type: ignore[attr-defined]
    result = invoke("--split", "everything")
    assert result.exit_code == 1 and "--split must be" in result.output  # type: ignore[attr-defined]


def test_cli_bias_without_a_calibration_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    write_items(LabelPaths.in_dir(tmp_path / "labels").calibration_set, [])
    result = invoke()
    assert result.exit_code == 0 and "No calibration items" in result.output  # type: ignore[attr-defined]
