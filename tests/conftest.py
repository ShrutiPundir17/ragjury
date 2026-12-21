"""Shared pytest fixtures.

Unit tests never call a real LLM or the network: fakes live in `tests.fakes`, and the
fixtures here switch the pipeline over to them where a test needs it.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from ragjury.pipeline import base as pipeline_base
from ragjury.pipeline.embedders import ModelTokenizer
from tests.fakes import FakeHFTokenizer


@pytest.fixture
def offline_tokenizer(monkeypatch: pytest.MonkeyPatch) -> Callable[[str], ModelTokenizer]:
    """Make the pipeline count tokens with a fake tokenizer instead of downloading one."""

    def make(model_name: str) -> ModelTokenizer:
        return ModelTokenizer(model_name, tokenizer=FakeHFTokenizer())

    monkeypatch.setattr(pipeline_base, "ModelTokenizer", make)
    return make
