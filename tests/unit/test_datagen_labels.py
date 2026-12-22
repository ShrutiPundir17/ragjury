"""Tests for the calibration set, the label log and `ragjury labels sample`."""

from __future__ import annotations

import sqlite3
from collections import Counter
from pathlib import Path

import pytest
from pydantic import ValidationError

from ragjury.datagen.labels import (
    CalibrationItem,
    Candidate,
    HumanLabel,
    LabelLog,
    LabelPaths,
    Passage,
    candidates_from_run,
    read_items,
    sample_calibration_set,
    write_items,
)
from ragjury.datagen.schema import QuestionType
from ragjury.exceptions import DatasetError
from ragjury.store.db import RunStore
from tests.unit.test_judge_run import (
    RUN_ARGS,
    invoke,
    project,  # noqa: F401 - pytest fixture used by the CLI tests
    run_id,
)
from tests.unit.test_runner import QUESTIONS, FakePipeline

TEXTS = {"a.md#chunk_0": "miss text", "a.md#chunk_2": "hit text"}
MIX: dict[QuestionType, int] = {"factual": 20, "multi_hop": 10, "numeric": 6, "unanswerable": 2}


def candidate(qid: str, kind: QuestionType, run: str = "run-base") -> Candidate:
    return Candidate(
        question_id=qid,
        question_type=kind,
        question=f"question {qid}?",
        reference="reference",
        answerable=kind != "unanswerable",
        answer=f"answer {qid}",
        passages=(Passage(chunk_id="a.md#chunk_0", text="passage"),),
        run_id=run,
        config_name="baseline" if run == "run-base" else "weak-top1",
    )


def pool(run: str, prefix: str = "q") -> list[Candidate]:
    return [
        candidate(f"{prefix}{kind[:3]}{n:02d}", kind, run)
        for kind, count in MIX.items()
        for n in range(count)
    ]


def sample(**kwargs: int) -> list[CalibrationItem]:
    # The weak run answered the same questions as the baseline, as in a real sweep.
    return sample_calibration_set(pool("run-base"), pool("run-weak"), size=20, weak_count=6,
                                  tuning_count=8, **kwargs)  # fmt: skip


# --- sampling --------------------------------------------------------------------------------


def test_sample_sizes_sources_and_splits() -> None:
    items = sample()
    assert [i.id for i in sorted(items, key=lambda i: i.id)] == [f"c{n:02d}" for n in range(1, 21)]
    assert Counter(i.source for i in items) == {"baseline": 14, "weak": 6}
    assert Counter(i.split for i in items) == {"heldout": 12, "tuning": 8}
    # Tuning keeps the weak share: round(8 * 6 / 20) = 2 weak items.
    assert sum(i.split == "tuning" and i.source == "weak" for i in items) == 2
    assert {i.run_id for i in items if i.source == "weak"} == {"run-weak"}


def test_no_question_is_labelled_twice() -> None:
    items = sample()
    assert len({i.question_id for i in items}) == 20


def test_each_draw_is_stratified_by_type() -> None:
    items = sample()
    weak = Counter(i.question_type for i in items if i.source == "weak")
    base = Counter(i.question_type for i in items if i.source == "baseline")
    # 6 of 38 in proportion, at least one per type present: factual 3, multi-hop 1 or 2...
    assert set(weak) == set(MIX) and sum(weak.values()) == 6
    assert set(base) == set(MIX) and sum(base.values()) == 14
    assert base["factual"] > base["numeric"] >= 1


def test_ids_hide_the_source_order() -> None:
    sources = [i.source for i in sorted(sample(), key=lambda i: i.id)]
    assert sources != sorted(sources) and sources != sorted(sources, reverse=True)


def test_same_seed_same_set_other_seed_other_set() -> None:
    assert sample(seed=7) == sample(seed=7)
    assert sample(seed=7) != sample(seed=8)


def test_fewer_seats_than_types_draws_plainly() -> None:
    items = sample_calibration_set(pool("run-base"), pool("run-weak"), size=6, weak_count=2,
                                   tuning_count=2)  # fmt: skip
    assert Counter(i.source for i in items) == {"baseline": 4, "weak": 2}


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"size": 20, "weak_count": 21, "tuning_count": 8}, "need 0 <= weak"),
        ({"size": 20, "weak_count": 6, "tuning_count": 20}, "0 < tuning < size"),
        ({"size": 20, "weak_count": 6, "tuning_count": 0}, "0 < tuning < size"),
        ({"size": 60, "weak_count": 6, "tuning_count": 8}, "baseline has 32 usable"),
        ({"size": 50, "weak_count": 45, "tuning_count": 8}, "weak run has 38 usable"),
    ],
)
def test_impossible_samples_are_refused(kwargs: dict[str, int], message: str) -> None:
    with pytest.raises(DatasetError, match=message):
        sample_calibration_set(pool("run-base"), pool("run-weak"), **kwargs)


def test_no_weak_answers_is_allowed() -> None:
    items = sample_calibration_set(pool("run-base"), [], size=10, weak_count=0, tuning_count=4)
    assert {i.source for i in items} == {"baseline"}
    assert Counter(i.split for i in items) == {"heldout": 6, "tuning": 4}


# --- files -----------------------------------------------------------------------------------


def test_items_round_trip_and_reject_repeated_ids(tmp_path: Path) -> None:
    path = tmp_path / "set.jsonl"
    items = sample()
    write_items(path, items)
    assert read_items(path) == items
    path.write_text(path.read_text() + items[0].model_dump_json() + "\n")
    with pytest.raises(DatasetError, match="repeated item ids: c"):
        read_items(path)


def test_invalid_lines_name_the_line(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    good = HumanLabel(item_id="c01", question_id="q1", run_id="r", faithfulness="pass",
                      relevance=3, correctness="pass", labeller="Me")  # fmt: skip
    path.write_text(good.model_dump_json() + "\n\n" + '{"item_id": "c02"}\n')
    with pytest.raises(DatasetError, match=r"labels.jsonl:3: invalid HumanLabel"):
        LabelLog.read(path)
    with pytest.raises(DatasetError, match="not found"):
        read_items(tmp_path / "missing.jsonl")


def test_label_values_are_checked() -> None:
    with pytest.raises(ValidationError):
        HumanLabel(item_id="c01", question_id="q1", run_id="r", faithfulness="partial",  # type: ignore[arg-type]
                   relevance=3, correctness="pass", labeller="Me")  # fmt: skip
    with pytest.raises(ValidationError):
        HumanLabel(item_id="c01", question_id="q1", run_id="r", faithfulness="pass",
                   relevance=4, correctness="pass", labeller="Me")  # type: ignore[arg-type]  # fmt: skip
    with pytest.raises(ValidationError):
        HumanLabel(item_id="c01", question_id="q1", run_id="r", faithfulness="pass",
                   relevance=3, correctness="pass", labeller="")  # fmt: skip


def test_log_keeps_history_and_latest_label_per_round(tmp_path: Path) -> None:
    path = tmp_path / "labels" / "human_labels.jsonl"
    log = LabelLog.read(path)
    assert log.current() == {}

    def label(item: str, correctness: str, round_: int = 1) -> HumanLabel:
        return HumanLabel(item_id=item, question_id="q1", run_id="r", faithfulness="pass",
                          relevance=3, correctness=correctness, labeller="Me",  # type: ignore[arg-type]
                          round=round_)  # fmt: skip

    log.append(path, label("c01", "pass"))
    log.append(path, label("c01", "fail"))
    log.append(path, label("c02", "partial"))
    log.append(path, label("c01", "partial", round_=2))
    reread = LabelLog.read(path)
    assert len(reread.history) == 4
    assert {k: v.correctness for k, v in reread.current().items()} == {
        "c01": "fail",
        "c02": "partial",
    }
    assert {k: v.correctness for k, v in reread.current(2).items()} == {"c01": "partial"}
    assert reread.history[0].created_at.tzinfo is not None


def test_label_paths() -> None:
    paths = LabelPaths.in_dir(Path("x"))
    assert paths == LabelPaths(Path("x/calibration_set.jsonl"), Path("x/human_labels.jsonl"))


# --- candidates from a stored run ------------------------------------------------------------


@pytest.fixture
def store(tmp_path: Path) -> RunStore:
    return RunStore(tmp_path / "runs.db")


def test_candidates_skip_refusals_and_errors(store: RunStore) -> None:
    rid = run_id(store, FakePipeline(fail={"q002"}))
    found = candidates_from_run(store, rid, QUESTIONS, TEXTS)
    # q002 failed, q004 was refused: only q001 and q003 can be labelled.
    assert [c.question_id for c in found] == ["q001", "q003"]
    first = found[0]
    assert [p.text for p in first.passages] == ["hit text", "miss text"]
    assert (first.answer, first.reference, first.run_id) == ("answer q001", "answer", rid)
    assert first.config_name == "test"


def test_candidates_report_missing_inputs(store: RunStore) -> None:
    rid = run_id(store)
    with pytest.raises(KeyError):
        candidates_from_run(store, "run-nope", QUESTIONS, TEXTS)
    with pytest.raises(DatasetError, match="q003, not in the golden set"):
        candidates_from_run(store, rid, QUESTIONS[:2], TEXTS)
    with pytest.raises(DatasetError, match=r"not in the corpus: a\.md#chunk_2"):
        candidates_from_run(store, rid, QUESTIONS, {"a.md#chunk_0": "x"})


# --- ragjury labels sample -------------------------------------------------------------------


def test_cli_labels_sample(project: Path) -> None:  # noqa: F811
    assert invoke(*RUN_ARGS).exit_code == 0  # type: ignore[attr-defined]
    assert invoke(*RUN_ARGS).exit_code == 0  # type: ignore[attr-defined]
    newer, older = (r.id for r in RunStore(project / "runs.db").list_runs())
    args = ["labels", "sample", "--baseline", older, "--weak", newer, "--db", "runs.db",
            "--corpus", "corpus", "--out", "labels", "--size", "1", "--weak-count", "0",
            "--tuning", "0"]  # fmt: skip
    result = invoke(*args)
    assert result.exit_code == 1 and "0 < tuning < size" in result.output  # type: ignore[attr-defined]
    # The project golden set has one answerable question, so one item is all there is.
    with sqlite3.connect(project / "runs.db") as db:
        db.execute("UPDATE results SET refused = 0, answer = 'yes' WHERE question_id = 'q002'")
    args[args.index("--size") + 1] = "2"
    args[args.index("--tuning") + 1] = "1"
    result = invoke(*args)
    output = result.output  # type: ignore[attr-defined]
    assert result.exit_code == 0, output  # type: ignore[attr-defined]
    assert "Wrote 2 items to labels/calibration_set.jsonl" in output
    assert "tuning: 1 (0 from the weak run)" in output and "heldout: 1" in output
    assert len(read_items(project / "labels" / "calibration_set.jsonl")) == 2
    result = invoke(*args)
    assert result.exit_code == 1 and "use --force" in result.output  # type: ignore[attr-defined]
    assert invoke(*args, "--force").exit_code == 0  # type: ignore[attr-defined]


@pytest.mark.usefixtures("project")
def test_cli_labels_sample_needs_runs() -> None:
    args = ["labels", "sample", "--baseline", "run-a", "--weak", "run-b", "--out", "labels"]
    result = invoke(*args, "--db", "none.db")
    assert result.exit_code == 1 and "ragjury run" in result.output  # type: ignore[attr-defined]
    RunStore(Path("empty.db")).close()
    result = invoke(*args, "--db", "empty.db")
    assert result.exit_code == 1 and "no run run-a" in result.output  # type: ignore[attr-defined]
