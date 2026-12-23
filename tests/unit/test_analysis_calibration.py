"""Tests for judge calibration: agreement statistics, judging items, the report, the CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st
from typer.testing import CliRunner

from ragjury import cli
from ragjury.analysis.calibration import (
    CalibratedMetric,
    JudgeVerdicts,
    calibrate,
    cohen_kappa,
    confusion_matrix,
    faithfulness_label,
    judge_item,
    judge_items,
    percent_agreement,
)
from ragjury.datagen.labels import (
    CalibrationItem,
    HumanLabel,
    LabelLog,
    LabelPaths,
    Passage,
    write_items,
)
from ragjury.judge.judge import DEFAULT_JUDGE_MODEL
from ragjury.providers.client import LLMClient
from tests.unit.test_judge import FAIL, JudgeProvider, make_judge

VERSIONS: dict[CalibratedMetric, str] = {
    "faithfulness": "faithfulness_v1",
    "relevance": "relevance_v1",
    "correctness": "correctness_v1",
}


# --- statistics ------------------------------------------------------------------------------


def test_kappa_hand_computed() -> None:
    # Observed 3/4; chance: human a,a,b,b and judge a,b,b,b -> (2*1 + 2*3) / 16 = 0.5.
    assert cohen_kappa("aabb", "abbb") == pytest.approx(0.5)
    assert cohen_kappa("aabb", "aabb") == pytest.approx(1.0)
    assert cohen_kappa("aabb", "bbaa") == pytest.approx(-1.0)
    # Agreeing exactly as often as chance gives 0.
    assert cohen_kappa("abab", "aabb") == pytest.approx(0.0)


def test_kappa_is_undefined_when_both_use_one_label() -> None:
    assert cohen_kappa(["pass"] * 4, ["pass"] * 4) is None
    # One side constant but not the other: defined, and 0 (no better than chance).
    assert cohen_kappa(["pass"] * 4, ["pass", "pass", "fail", "pass"]) == pytest.approx(0.0)


def test_agreement_and_matrix() -> None:
    human = ["pass", "pass", "fail", "fail", "pass"]
    judge = ["pass", "fail", "fail", "pass", "pass"]
    assert percent_agreement(human, judge) == pytest.approx(3 / 5)
    assert confusion_matrix(human, judge, ("pass", "fail")) == ((2, 1), (1, 1))


@pytest.mark.parametrize(
    ("human", "judge", "message"),
    [([], [], "no labelled items"), (["a"], ["a", "b"], "differ in length")],
)
def test_invalid_sequences(human: list[str], judge: list[str], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        cohen_kappa(human, judge)
    with pytest.raises(ValueError, match=message):
        percent_agreement(human, judge)


def test_matrix_rejects_unknown_labels() -> None:
    with pytest.raises(ValueError, match="labels not in"):
        confusion_matrix(["pass"], ["maybe"], ("pass", "fail"))
    with pytest.raises(ValueError, match="differ in length"):
        confusion_matrix(["pass"], [], ("pass", "fail"))
    assert confusion_matrix([], [], ("pass", "fail")) == ((0, 0), (0, 0))


def test_faithfulness_cutoff_is_inclusive() -> None:
    assert faithfulness_label(0.8) == "pass"
    assert faithfulness_label(0.79) == "fail"
    assert faithfulness_label(0.6, cutoff=0.5) == "pass"


@given(st.lists(st.sampled_from("pqr"), min_size=1, max_size=40), st.data())
def test_kappa_and_agreement_bounds(human: list[str], data: st.DataObject) -> None:
    judge = data.draw(st.lists(st.sampled_from("pqr"), min_size=len(human), max_size=len(human)))
    kappa = cohen_kappa(human, judge)
    assert kappa is None or -1 - 1e-9 <= kappa <= 1 + 1e-9
    assert kappa == cohen_kappa(judge, human)
    matrix = confusion_matrix(human, judge, ("p", "q", "r"))
    assert sum(map(sum, matrix)) == len(human)
    assert sum(matrix[i][i] for i in range(3)) / len(human) == pytest.approx(
        percent_agreement(human, judge)
    )


# --- judging items ---------------------------------------------------------------------------


def item(number: int, split: str = "tuning", qtype: str = "factual") -> CalibrationItem:
    return CalibrationItem(
        id=f"c{number:02d}",
        question_id=f"q{number:03d}",
        question_type=qtype,  # type: ignore[arg-type]
        question=f"Question {number}?",
        reference="Reference.",
        answerable=qtype not in ("unanswerable", "adversarial"),
        answer=f"Answer {number}.",
        passages=(Passage(chunk_id="a.md#chunk_0", text="passage text"),),
        run_id="run-x",
        config_name="baseline",
        source="baseline",
        split=split,  # type: ignore[arg-type]
    )


def test_judge_item_uses_the_production_path() -> None:
    judge, provider = make_judge()
    verdict = judge_item(judge, item(1))
    assert verdict.faithfulness == pytest.approx(2 / 3)
    assert (verdict.relevance, verdict.correctness) == (3, "pass")
    assert verdict.errors == {} and verdict.reasoning["relevance"] == "on topic"
    [request] = provider.calls("faithfulness")
    assert "[a.md#chunk_0]\npassage text" in request.prompt  # same passage format as a run


def test_unanswerable_items_get_the_rule_based_correctness() -> None:
    judge, provider = make_judge()
    verdict = judge_item(judge, item(1, qtype="unanswerable"))
    assert verdict.correctness == "fail" and not provider.calls("correctness")


def test_judge_errors_are_kept_per_metric() -> None:
    judge, _ = make_judge({"relevance": ["bad"] * 3})
    verdict = judge_item(judge, item(1))
    assert verdict.relevance is None and "relevance" in verdict.errors


def test_judge_items_keeps_order_and_reports_progress() -> None:
    judge, _ = make_judge()
    seen: list[tuple[int, int]] = []
    items = [item(n) for n in (3, 1, 2)]
    verdicts = judge_items(judge, items, workers=3, progress=lambda *a: seen.append(a))
    assert [v.item_id for v in verdicts] == ["c03", "c01", "c02"]
    assert seen[-1] == (3, 3)
    with pytest.raises(ValueError, match="workers"):
        judge_items(judge, items, workers=0)


# --- the report ------------------------------------------------------------------------------


def label(item_id: str, faith: str = "pass", rel: int = 3, corr: str = "pass") -> HumanLabel:
    return HumanLabel(item_id=item_id, question_id="q", run_id="run-x", faithfulness=faith,  # type: ignore[arg-type]
                      relevance=rel, correctness=corr, labeller="Shruti")  # type: ignore[arg-type]  # fmt: skip


def verdict(item_id: str, faith: float | None = 1.0, rel: int | None = 3,
            corr: str | None = "pass") -> JudgeVerdicts:  # fmt: skip
    return JudgeVerdicts(item_id, faith, rel, corr, {"faithfulness": f"why {item_id}"}, {})


def test_report_on_a_split() -> None:
    items = [item(1), item(2), item(3), item(4, "heldout")]
    labels = {"c01": label("c01"), "c02": label("c02", faith="fail"), "c04": label("c04")}
    verdicts = [verdict("c01", 0.9), verdict("c02", 0.85), verdict("c04", 0.1)]
    report = calibrate(items, labels, verdicts, split="tuning", judge_model="llama",
                       prompt_versions=VERSIONS)  # fmt: skip
    assert (report.items, report.labelled, report.unlabelled) == (3, 2, ("c03",))
    assert report.labellers == ("Shruti",) and report.cutoff == 0.8
    faith, rel, corr = report.metrics
    assert (faith.n, faith.agreement, faith.matrix) == (2, 0.5, ((1, 0), (1, 0)))
    [d] = faith.disagreements
    assert (d.item_id, d.human, d.judge, d.judge_score, d.reasoning) == (
        "c02", "fail", "pass", 0.85, "why c02"
    )  # fmt: skip
    assert rel.kappa is None and rel.agreement == 1.0  # both always say 3: kappa undefined
    assert corr.matrix == ((2, 0, 0), (0, 0, 0), (0, 0, 0))


def test_report_cutoff_changes_faithfulness_labels() -> None:
    items = [item(1), item(2)]
    labels = {"c01": label("c01"), "c02": label("c02", faith="fail")}
    verdicts = [verdict("c01", 0.9), verdict("c02", 0.85)]
    report = calibrate(items, labels, verdicts, split="all", judge_model="llama",
                       prompt_versions=VERSIONS, cutoff=0.88)  # fmt: skip
    assert report.metrics[0].kappa == pytest.approx(1.0)
    with pytest.raises(ValueError, match="cut-off"):
        calibrate(items, labels, verdicts, split="all", judge_model="l",
                  prompt_versions=VERSIONS, cutoff=1.5)  # fmt: skip


def test_report_leaves_out_judge_errors_and_missing_verdicts() -> None:
    items = [item(1), item(2), item(3)]
    labels = {i.id: label(i.id) for i in items}
    verdicts = [verdict("c01"), verdict("c02", faith=None, corr=None)]
    report = calibrate(items, labels, verdicts, split="all", judge_model="l",
                       prompt_versions=VERSIONS)  # fmt: skip
    faith, rel, corr = report.metrics
    assert (faith.n, faith.judge_errors) == (1, 2)
    assert (rel.n, rel.judge_errors) == (2, 1)
    assert (corr.n, corr.judge_errors) == (1, 2)


def test_report_with_no_labels() -> None:
    report = calibrate([item(1)], {}, [], split="tuning", judge_model="l",
                       prompt_versions=VERSIONS)  # fmt: skip
    assert report.labelled == 0 and report.labellers == ()
    assert all(m.n == 0 and m.kappa is None and m.agreement is None for m in report.metrics)


# --- ragjury calibrate -----------------------------------------------------------------------


@pytest.fixture
def labelled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> LabelPaths:
    paths = LabelPaths.in_dir(tmp_path / "labels")
    write_items(paths.calibration_set,
                [item(1), item(2), item(3), item(4, "heldout"), item(5, "heldout")])  # fmt: skip
    log = LabelLog()
    for item_id, corr in (("c01", "pass"), ("c02", "fail"), ("c04", "pass")):
        log.append(paths.labels, label(item_id, corr=corr))
    # The fake judge: faithfulness 2/3 (fail at 0.8), relevance 3; correctness pass, then fail.
    provider = JudgeProvider({"correctness": [FAIL, FAIL]})
    monkeypatch.setattr(
        cli, "LLMClient", lambda cache: LLMClient({"ollama": provider}, cache=cache)
    )
    monkeypatch.chdir(tmp_path)
    return paths


def invoke(*args: str) -> object:
    return CliRunner().invoke(cli.app, ["calibrate", "--labels-dir", "labels", "--workers", "1",
                                        "--cache-dir", "cache", *args])  # fmt: skip


@pytest.mark.usefixtures("labelled")
def test_cli_calibrate_tuning_by_default() -> None:
    result = invoke()
    output = result.output  # type: ignore[attr-defined]
    assert result.exit_code == 0, output  # type: ignore[attr-defined]
    assert "Calibration on the tuning split: 2 of 3 items labelled (by Shruti)" in output
    assert (
        f"Judge {DEFAULT_JUDGE_MODEL} · prompts faithfulness_v1, relevance_v1, correctness_v1"
        in output
    )
    # You always say pass, the judge always fail: chance-level agreement, so kappa 0.
    assert "faithfulness: kappa 0.00 · agreement 0% (n=2)" in output
    matrix = output.split("faithfulness: kappa")[1].splitlines()[1:5]
    assert matrix == [
        "             judge:",
        "               pass  fail",
        "  human pass      0     2",
        "  human fail      0     0",
    ]
    assert "c01 q001: you pass, judge fail (0.67): two of three" in output
    assert "relevance: kappa n/a · agreement 100% (n=2)" in output
    assert "correctness: kappa 0.00 · agreement 50% (n=2)" in output
    assert "c01 q001: you pass, judge fail: contradicts" in output
    assert "1 item(s) not labelled yet: c03" in output
    assert "never tune" not in output


@pytest.mark.usefixtures("labelled")
def test_cli_calibrate_heldout_warns_and_writes_json() -> None:
    result = invoke("--split", "heldout", "--out", "reports/heldout.json")
    output = result.output  # type: ignore[attr-defined]
    assert result.exit_code == 0, output  # type: ignore[attr-defined]
    assert "1 of 2 items labelled" in output and "never tune the judge" in output
    report = json.loads(Path("reports/heldout.json").read_text())
    assert report["split"] == "heldout" and report["cutoff"] == 0.8
    assert [m["metric"] for m in report["metrics"]] == ["faithfulness", "relevance", "correctness"]


@pytest.mark.usefixtures("labelled")
def test_cli_calibrate_options_are_checked() -> None:
    result = invoke("--split", "everything")
    assert result.exit_code == 1 and "--split must be" in result.output  # type: ignore[attr-defined]
    result = invoke("--prompt", "faithfulness")
    assert result.exit_code == 1 and "--prompt must look like" in result.output  # type: ignore[attr-defined]
    result = invoke("--prompt", "faithfulness=faithfulness_v9")
    assert result.exit_code == 1 and "faithfulness_v9" in result.output  # type: ignore[attr-defined]
    result = invoke("--cutoff", "2")
    assert result.exit_code == 1 and "cut-off" in result.output  # type: ignore[attr-defined]


def test_cli_calibrate_without_labels(labelled: LabelPaths) -> None:
    labelled.labels.unlink()
    result = invoke()
    assert result.exit_code == 0 and "No tuning item has a round 1 label yet" in result.output  # type: ignore[attr-defined]
    result = invoke("--round", "2")
    assert "round 2 label" in result.output  # type: ignore[attr-defined]
    labelled.calibration_set.unlink()
    result = invoke()
    assert result.exit_code == 1 and "not found" in result.output  # type: ignore[attr-defined]
