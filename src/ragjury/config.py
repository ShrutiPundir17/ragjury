"""Pipeline configuration: every setting that can change a RAG run's results.

A `PipelineConfig` is immutable and validated. Its `config_hash` identifies the settings,
so two runs with the same hash used the same pipeline, whatever the config was called and
however its YAML keys were ordered.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from ragjury.exceptions import ConfigError

ChunkerName = Literal["fixed", "recursive", "heading"]
"""Chunking strategies: fixed-token windows, recursive splitting, or heading-aware."""

RetrieverName = Literal["dense", "bm25", "hybrid"]
"""Retrieval strategies: Chroma dense vectors, BM25, or both fused with reciprocal rank."""

_HASH_EXCLUDE = frozenset({"name"})
"""Fields that label a config without changing its results, so they stay out of the hash."""


class PipelineConfig(BaseModel):
    """Settings of the RAG pipeline under test.

    Attributes:
        name: Human-readable label, e.g. ``baseline``. Not part of the hash.
        chunker: Chunking strategy.
        chunk_size: Chunk length in tokens.
        overlap: Tokens shared by consecutive chunks; must be smaller than ``chunk_size``.
        embedder: Sentence-transformers model id or local path.
        retriever: Retrieval strategy.
        top_k: Number of chunks passed to the generator.
        reranker: Cross-encoder model id or local path, or ``None`` for no reranking.
        generator_model: Model that writes the answer, e.g. an Ollama tag.
        prompt_id: Id of the versioned answer prompt, e.g. ``grounded_v1``.
        temperature: Sampling temperature of the generator; 0 for reproducible runs.
        seed: Random seed passed to every component that samples.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    name: str = Field(default="baseline", min_length=1)
    chunker: ChunkerName = "recursive"
    chunk_size: int = Field(default=512, gt=0)
    overlap: int = Field(default=64, ge=0)
    embedder: str = Field(default="BAAI/bge-small-en-v1.5", min_length=1)
    retriever: RetrieverName = "dense"
    top_k: int = Field(default=5, ge=1, le=100)
    reranker: str | None = Field(default=None, min_length=1)
    generator_model: str = Field(default="qwen2.5:7b-instruct", min_length=1)
    prompt_id: str = Field(default="grounded_v1", min_length=1)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    seed: int = 42

    @model_validator(mode="after")
    def _overlap_below_chunk_size(self) -> Self:
        if self.overlap >= self.chunk_size:
            msg = f"overlap ({self.overlap}) must be smaller than chunk_size ({self.chunk_size})"
            raise ValueError(msg)
        return self

    def canonical_json(self) -> str:
        """Return the settings that affect results as compact JSON with sorted keys."""
        data = self.model_dump(mode="json", exclude=set(_HASH_EXCLUDE))
        return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    def config_hash(self) -> str:
        """Return the SHA-256 hex digest of `canonical_json`.

        The hash ignores ``name`` and key order, so it changes only when a setting does.
        """
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


def load_config(path: Path) -> PipelineConfig:
    """Load and validate a pipeline config from a YAML file.

    Args:
        path: Path to a YAML mapping of `PipelineConfig` fields.

    Returns:
        The validated config.

    Raises:
        ConfigError: If the file is missing, is not a YAML mapping, or fails validation.
    """
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        msg = f"cannot read config {path}: {exc}"
        raise ConfigError(msg) from exc
    except yaml.YAMLError as exc:
        msg = f"invalid YAML in {path}: {exc}"
        raise ConfigError(msg) from exc
    if not isinstance(raw, dict):
        msg = f"config {path} must be a YAML mapping, got {type(raw).__name__}"
        raise ConfigError(msg)
    try:
        return PipelineConfig.model_validate(raw)
    except ValidationError as exc:
        msg = f"invalid config {path}:\n{exc}"
        raise ConfigError(msg) from exc
