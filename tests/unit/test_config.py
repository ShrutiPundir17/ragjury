"""Tests for ragjury.config: validation, hashing and YAML loading."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from ragjury.config import PipelineConfig, load_config
from ragjury.exceptions import ConfigError

REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINE_YAML = REPO_ROOT / "configs" / "pipelines" / "baseline.yaml"

# Hash of the default config. Stored runs are keyed by this value, so a change here means
# every earlier run hash changes too: only update it on purpose, with a changelog entry.
DEFAULT_HASH = "5dc371a89d5f297dafd77aa5e9dfb7d7884098d34932c509f024ec5f95a61f4f"

# One changed value per setting that affects results.
CHANGES: dict[str, Any] = {
    "chunker": "fixed",
    "chunk_size": 256,
    "overlap": 32,
    "embedder": "BAAI/bge-base-en-v1.5",
    "retriever": "hybrid",
    "top_k": 10,
    "reranker": "BAAI/bge-reranker-base",
    "generator_model": "llama3.1:8b",
    "prompt_id": "grounded_v1",
    "temperature": 0.7,
    "seed": 7,
}


def write_yaml(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    return path


class TestDefaults:
    def test_defaults_match_the_plan_baseline(self) -> None:
        config = PipelineConfig()
        assert (config.chunk_size, config.overlap, config.top_k) == (512, 64, 5)
        assert config.embedder == "BAAI/bge-small-en-v1.5"
        assert config.reranker is None
        assert config.temperature == 0.0

    def test_baseline_yaml_equals_defaults(self) -> None:
        assert load_config(BASELINE_YAML) == PipelineConfig()


class TestConfigHash:
    def test_is_sha256_hex(self) -> None:
        assert re.fullmatch(r"[0-9a-f]{64}", PipelineConfig().config_hash())

    def test_same_config_gives_same_hash(self) -> None:
        assert PipelineConfig(top_k=3).config_hash() == PipelineConfig(top_k=3).config_hash()

    def test_default_hash_is_pinned(self) -> None:
        assert PipelineConfig().config_hash() == DEFAULT_HASH

    def test_name_does_not_change_hash(self) -> None:
        assert PipelineConfig(name="a").config_hash() == PipelineConfig(name="b").config_hash()

    def test_int_and_float_temperature_hash_equal(self) -> None:
        assert PipelineConfig(temperature=0).config_hash() == PipelineConfig().config_hash()

    @pytest.mark.parametrize(("field", "value"), CHANGES.items())
    def test_every_setting_changes_hash(self, field: str, value: Any) -> None:
        changed = PipelineConfig.model_validate({field: value})
        assert changed.config_hash() != PipelineConfig().config_hash()

    @given(st.permutations(list(CHANGES)))
    def test_key_order_does_not_change_hash(self, order: list[str]) -> None:
        reordered = PipelineConfig.model_validate({key: CHANGES[key] for key in order})
        assert reordered.config_hash() == PipelineConfig.model_validate(CHANGES).config_hash()

    def test_canonical_json_is_sorted_and_compact(self) -> None:
        text = PipelineConfig().canonical_json()
        assert text.startswith('{"chunk_size":512,"chunker":"recursive",')
        assert " " not in text
        assert '"name"' not in text


class TestValidation:
    @pytest.mark.parametrize(
        "bad",
        [
            {"chunk_size": 0},
            {"overlap": -1},
            {"overlap": 512},
            {"chunk_size": 100, "overlap": 200},
            {"top_k": 0},
            {"top_k": 101},
            {"temperature": -0.1},
            {"temperature": 2.5},
            {"chunker": "semantic"},
            {"retriever": "colbert"},
            {"embedder": ""},
            {"reranker": ""},
            {"name": "  "},
            {"unknown_field": 1},
        ],
    )
    def test_rejects_invalid_settings(self, bad: dict[str, Any]) -> None:
        with pytest.raises(ValidationError):
            PipelineConfig.model_validate(bad)

    def test_is_immutable(self) -> None:
        config = PipelineConfig()
        with pytest.raises(ValidationError):
            setattr(config, "top_k", 10)  # noqa: B010

    def test_strips_whitespace(self) -> None:
        assert PipelineConfig(prompt_id=" grounded_v2 ").config_hash() == DEFAULT_HASH


class TestLoadConfig:
    def test_yaml_key_order_does_not_change_hash(self, tmp_path: Path) -> None:
        text = "top_k: 5\nseed: 42\nchunk_size: 512\nname: reordered\n"
        assert load_config(write_yaml(tmp_path, text)).config_hash() == DEFAULT_HASH

    def test_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="cannot read"):
            load_config(tmp_path / "missing.yaml")

    def test_malformed_yaml(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="invalid YAML"):
            load_config(write_yaml(tmp_path, "top_k: [5\n"))

    @pytest.mark.parametrize("text", ["", "- a\n- b\n", "just text\n"])
    def test_not_a_mapping(self, tmp_path: Path, text: str) -> None:
        with pytest.raises(ConfigError, match="must be a YAML mapping"):
            load_config(write_yaml(tmp_path, text))

    def test_invalid_values(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="invalid config") as info:
            load_config(write_yaml(tmp_path, "top_k: 0\n"))
        assert isinstance(info.value.__cause__, ValidationError)
