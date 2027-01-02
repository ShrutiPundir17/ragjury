"""Tests for the fine-tuning data helpers and commands (no model is trained here)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ragjury import cli
from ragjury.pipeline.embedders import default_prefixes
from ragjury.training.data import Passage, TrainingPair, write_pairs
from ragjury.training.trainers import (
    TRAINING_REPORT,
    TrainingResult,
    TrainSettings,
    _metric,
    embedder_rows,
    reranker_eval_samples,
    reranker_rows,
    retrieval_eval_data,
    shuffled,
    write_result,
)


def pair(pid: str, negatives: int, split: str = "train") -> TrainingPair:
    return TrainingPair(
        id=pid,
        question=f"question {pid}?",
        positive=Passage(chunk_id=f"{pid}#pos", text=f"positive {pid}"),
        negatives=[Passage(chunk_id=f"n{i}", text=f"negative {i}") for i in range(negatives)],
        quote="q",
        split=split,  # type: ignore[arg-type]
    )


def test_embedder_rows_need_enough_negatives() -> None:
    rows, skipped = embedder_rows([pair("a", 4), pair("b", 1), pair("c", 2)], 2, "Q: ")
    assert skipped == 1
    assert rows["anchor"] == ["Q: question a?", "Q: question c?"]
    assert rows["positive"] == ["positive a", "positive c"]
    assert rows["negative_1"] == ["negative 0", "negative 0"]
    assert rows["negative_2"] == ["negative 1", "negative 1"]
    assert "negative_3" not in rows
    rows, skipped = embedder_rows([pair("a", 0)], 0)
    assert skipped == 0 and set(rows) == {"anchor", "positive"}


def test_retrieval_eval_data_uses_every_passage_as_corpus() -> None:
    train, val = pair("a", 2), pair("v", 1, "val")
    queries, corpus, relevant = retrieval_eval_data([val], [train, val])
    assert queries == {"v": "question v?"}
    assert relevant == {"v": {"v#pos"}}
    assert set(corpus) == {"a#pos", "v#pos", "n0", "n1"}


def test_reranker_rows_and_samples() -> None:
    rows = reranker_rows([pair("a", 3)], 2)
    assert rows["label"] == [1.0, 0.0, 0.0]
    assert rows["passage"] == ["positive a", "negative 0", "negative 1"]
    assert rows["query"] == ["question a?"] * 3
    samples = reranker_eval_samples([pair("v", 2, "val"), pair("w", 0, "val")])
    assert samples == [
        {
            "query": "question v?",
            "positive": ["positive v"],
            "negative": ["negative 0", "negative 1"],
        }
    ]


def test_shuffle_is_seeded() -> None:
    pairs = [pair(str(i), 0) for i in range(20)]
    assert shuffled(pairs, 1) == shuffled(pairs, 1) != pairs
    assert sorted(p.id for p in shuffled(pairs, 1)) == sorted(p.id for p in pairs)


def test_metric_picks_by_suffix() -> None:
    scores = {"val_cosine_recall@5": 0.81234, "val_cosine_mrr@10": 0.7, "val_cosine_map@100": 0.5}
    assert _metric(scores, "recall@5", "mrr@10") == {"recall@5": 0.8123, "mrr@10": 0.7}


def test_result_is_saved_next_to_the_model(tmp_path: Path) -> None:
    result = TrainingResult("embedder", "base", str(tmp_path), 10, 2, {"epochs": 1},
                            before={"mrr@10": 0.5}, after={"mrr@10": 0.6})  # fmt: skip
    write_result(result)
    saved = json.loads((tmp_path / TRAINING_REPORT).read_text())
    assert saved["after"] == {"mrr@10": 0.6} and saved["kind"] == "embedder"


def test_saved_prefixes_come_from_a_local_model_folder(tmp_path: Path) -> None:
    config = tmp_path / "config_sentence_transformers.json"
    config.write_text(json.dumps({"prompts": {"query": "Q: ", "document": "D: "}}))
    assert default_prefixes(str(tmp_path)) == ("Q: ", "D: ")
    config.write_text(json.dumps({"prompts": {"query": "Q: "}}))
    assert default_prefixes(str(tmp_path)) == ("Q: ", "")
    config.write_text(json.dumps({"prompts": {}}))
    assert default_prefixes(str(tmp_path)) == ("", "")
    config.write_text("not json")
    assert default_prefixes(str(tmp_path)) == ("", "")
    # Model ids that are not local folders still use the built-in table.
    assert default_prefixes("BAAI/bge-small-en-v1.5")[0].startswith("Represent")


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    write_pairs(tmp_path / "train.jsonl", [pair("a", 3)])
    write_pairs(tmp_path / "val.jsonl", [pair("v", 3, "val")])
    return tmp_path


@pytest.mark.parametrize("kind", ["embedder", "reranker"])
def test_cli_train_passes_settings_and_prints_scores(
    kind: str, data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, object] = {}

    def fake(
        train: list[TrainingPair], val: list[TrainingPair], out: Path, **kwargs: object
    ) -> TrainingResult:
        seen.update(kwargs, train=len(train), val=len(val), out=out)
        return TrainingResult(kind, str(kwargs["base_model"]), str(out), 1, 1, {},
                              before={"mrr@10": 0.5}, after={"mrr@10": 0.625})  # fmt: skip

    monkeypatch.setattr(cli, f"train_{kind}", fake)
    out = data_dir / "model"
    result = CliRunner().invoke(
        cli.app,
        ["train", kind, "--data", str(data_dir), "--out", str(out), "--epochs", "2",
         "--batch-size", "4", "--device", "cpu"],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "val mrr@10: 0.5 -> 0.625 (+0.1250)" in result.output
    settings = seen["settings"]
    assert isinstance(settings, TrainSettings)
    assert (settings.epochs, settings.batch_size, settings.device) == (2, 4, "cpu")
    assert seen["train"] == 1 and seen["val"] == 1 and seen["out"] == out


def test_cli_train_needs_the_data(tmp_path: Path) -> None:
    result = CliRunner().invoke(cli.app, ["train", "embedder", "--data", str(tmp_path)])
    assert result.exit_code == 1 and "run `ragjury train data` first" in result.output
    write_pairs(tmp_path / "train.jsonl", [])
    write_pairs(tmp_path / "val.jsonl", [])
    result = CliRunner().invoke(cli.app, ["train", "reranker", "--data", str(tmp_path)])
    assert result.exit_code == 1 and "needs training and validation pairs" in result.output


def test_cli_train_explains_the_missing_extra(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    monkeypatch.setitem(sys.modules, "accelerate", None)  # makes the import fail
    result = CliRunner().invoke(cli.app, ["train", "embedder", "--data", str(data_dir)])
    assert result.exit_code == 1 and "uv sync --extra train" in result.output
