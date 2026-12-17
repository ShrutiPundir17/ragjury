"""Unit-test fixtures: keep every test offline."""

from __future__ import annotations

import pytest

from ragjury.pipeline.embedders import ModelTokenizer
from tests.fakes import FakeHFTokenizer


@pytest.fixture(autouse=True)
def offline_model_tokenizer(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Give every `ModelTokenizer` a fake tokenizer instead of downloading the real one.

    Tests marked ``real_tokenizer_loader`` keep the real loader, to test it with its own
    patches.
    """
    if request.node.get_closest_marker("real_tokenizer_loader"):
        return
    original = ModelTokenizer._load

    def fake_load(self: ModelTokenizer) -> object:
        if self._tokenizer is None:
            self._tokenizer = FakeHFTokenizer()
        return original(self)

    monkeypatch.setattr(ModelTokenizer, "_load", fake_load)
