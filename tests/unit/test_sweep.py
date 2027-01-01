"""Tests for sweep files and `ragjury sweep`."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from ragjury import cli
from ragjury.config import PipelineConfig
from ragjury.datagen.schema import write_questions
from ragjury.exceptions import ConfigError
from ragjury.providers.client import LLMClient
from ragjury.store.db import RunStore
from ragjury.sweep import expand, load_sweep
from tests.fakes import FakeProvider
from tests.unit.test_runner import DOC, question, span

BASE = PipelineConfig(name="base", chunk_size=512, top_k=5)


def names(configs: list[PipelineConfig]) -> list[str]:
    return [c.name for c in configs]


def test_one_at_a_time_changes_one_setting_per_config() -> None:
    configs = expand(BASE, {"chunk_size": [256, 512], "top_k": [3]}, "one-at-a-time")
    # 512 is the base's own value, so it is skipped.
    assert names(configs) == ["base+chunk_size=256", "base+top_k=3"]
    assert (configs[0].chunk_size, configs[0].top_k) == (256, 5)
    assert (configs[1].chunk_size, configs[1].top_k) == (512, 3)


def test_grid_makes_every_combination_without_repeats() -> None:
    configs = expand(BASE, {"chunk_size": [256, 512], "top_k": [3, 5]}, "grid")
    # (512, 5) is the base itself.
    assert names(configs) == [
        "base+chunk_size=256+top_k=3",
        "base+chunk_size=256",
        "base+top_k=3",
    ]


def test_names_shorten_model_ids_and_none() -> None:
    reranked = expand(BASE, {"reranker": ["BAAI/bge-reranker-base"]}, "one-at-a-time")
    assert names(reranked) == ["base+reranker=bge-reranker-base"]
    back = expand(reranked[0], {"reranker": [None]}, "one-at-a-time")
    assert back[0].name.endswith("+reranker=none") and back[0].reranker is None


@pytest.mark.parametrize(
    ("vary", "match"),
    [
        ({"name": ["x"]}, "cannot vary 'name'"),
        ({"chunk_sz": [1]}, "cannot vary 'chunk_sz'"),
        ({"top_k": []}, "lists no values"),
        ({"top_k": [0]}, "invalid sweep value"),
    ],
)
def test_bad_vary(vary: dict[str, list[object]], match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        expand(BASE, vary, "one-at-a-time")


def write_sweep(tmp_path: Path, body: str) -> Path:
    (tmp_path / "pipelines").mkdir(exist_ok=True)
    (tmp_path / "pipelines" / "base.yaml").write_text(
        "name: base\nretriever: bm25\nchunker: heading\ntop_k: 2\n"
    )
    (tmp_path / "sweeps").mkdir(exist_ok=True)
    path = tmp_path / "sweeps" / "s.yaml"
    path.write_text(body)
    return path


def test_load_sweep_resolves_the_base_next_to_the_file(tmp_path: Path) -> None:
    path = write_sweep(tmp_path, "name: s\nbase: ../pipelines/base.yaml\nvary:\n  top_k: [1, 3]\n")
    sweep = load_sweep(path)
    assert sweep.spec.mode == "one-at-a-time" and sweep.base.name == "base"
    assert names(list(sweep.configs)) == ["base+top_k=1", "base+top_k=3"]


@pytest.mark.parametrize(
    ("body", "match"),
    [
        ("- a list", "must be a YAML mapping"),
        ("name: [", "invalid YAML"),
        ("name: s\nbase: ../pipelines/base.yaml\nvary: {}\n", "invalid sweep"),
        ("name: s\nbase: ../pipelines/base.yaml\nmode: random\nvary: {top_k: [1]}\n", "invalid"),
        ("name: s\nbase: ../pipelines/none.yaml\nvary: {top_k: [1]}\n", "none.yaml"),
    ],
)
def test_bad_sweep_files(tmp_path: Path, body: str, match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        load_sweep(write_sweep(tmp_path, body))


def test_missing_sweep_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="cannot read sweep"):
        load_sweep(tmp_path / "nope.yaml")


def test_the_repository_sweeps_load() -> None:
    root = Path(__file__).parents[2] / "configs" / "sweeps"
    for path in sorted(root.glob("*.yaml")):
        sweep = load_sweep(path)
        assert sweep.configs, path


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "cors.md").write_text(DOC)
    start = DOC.index("Add CORSMiddleware")
    gold = span("cors.md", start, start + len("Add CORSMiddleware"))
    golden = tmp_path / "golden.jsonl"
    cors = question("q001", [gold]).model_copy(update={"question": "Add CORSMiddleware?"})
    write_questions(golden, [cors, question("q002")])
    sweep = write_sweep(tmp_path, "name: s\nbase: ../pipelines/base.yaml\nvary:\n  top_k: [1, 3]\n")
    fake = FakeProvider("ollama", [])
    monkeypatch.setattr(cli, "LLMClient", lambda cache: LLMClient({"ollama": fake}, cache=cache))
    return {"corpus": corpus, "golden": golden, "sweep": sweep, "db": tmp_path / "runs.db",
            "cache": tmp_path / "cache"}  # fmt: skip


def invoke(project: dict[str, Path], *extra: str) -> str:
    result = CliRunner().invoke(
        cli.app,
        ["sweep", str(project["sweep"]), "--golden", str(project["golden"]),
         "--corpus", str(project["corpus"]), "--db", str(project["db"]),
         "--cache-dir", str(project["cache"]), "--retrieval-only", *extra],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    return result.output


def test_cli_sweep_runs_every_config_then_resumes(project: dict[str, Path]) -> None:
    listed = invoke(project, "--dry-run")
    assert "3 configs, the base first" in listed and "base+top_k=1" in listed
    assert not project["db"].exists()

    first = invoke(project)
    assert "[3/3] base+top_k=3" in first and "Sweep s finished" in first
    runs = RunStore(project["db"]).list_runs()
    assert len(runs) == 3 and {r.mode for r in runs} == {"retrieval"}
    assert "base+top_k=1" in first and "recall@1 1.000" in first

    # A second sweep skips what is done, and still reports its scores.
    second = invoke(project)
    assert second.count("Already completed as") == 3
    assert "recall@1 1.000" in second
    assert len(RunStore(project["db"]).list_runs()) == 3

    # --rerun runs everything again.
    invoke(project, "--rerun")
    assert len(RunStore(project["db"]).list_runs()) == 6


def test_cli_sweep_refuses_judging_retrieval_runs(project: dict[str, Path]) -> None:
    result = CliRunner().invoke(
        cli.app, ["sweep", str(project["sweep"]), "--retrieval-only", "--judge"]
    )
    assert result.exit_code == 1 and "drop --judge" in result.output


def test_cli_sweep_keeps_going_after_a_failed_config(
    project: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    real = cli._run_config

    def flaky(config: PipelineConfig, *args: object, **kwargs: object) -> object:
        if config.top_k == 1:
            cli._fail(ConfigError("boom"))
        return real(config, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(cli, "_run_config", flaky)
    output = invoke(project)
    assert "Error: boom" in output
    assert "base+top_k=1" in output.split("finished")[1] and "failed" in output
    assert len(RunStore(project["db"]).list_runs()) == 2
