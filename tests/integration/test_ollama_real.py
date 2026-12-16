"""Integration test against a local Ollama server. Skipped if Ollama is not running."""

from __future__ import annotations

import os
from pathlib import Path

import httpx
import pytest

from ragjury.providers import LLMCache, LLMClient

pytestmark = pytest.mark.integration

MODEL = os.environ.get("RAGJURY_TEST_MODEL", "qwen2.5:7b-instruct")
HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")


def ollama_running() -> bool:
    try:
        return httpx.get(f"{HOST}/api/version", timeout=2).status_code == 200
    except httpx.HTTPError:
        return False


@pytest.mark.skipif(not ollama_running(), reason="Ollama is not running")
def test_real_completion_is_cached(tmp_path: Path) -> None:
    with LLMClient(cache=LLMCache(tmp_path / "llm.sqlite")) as client:
        first = client.complete(
            "In three words or fewer: what does RAG stand for in AI?", MODEL, max_tokens=20
        )
        second = client.complete(
            "In three words or fewer: what does RAG stand for in AI?", MODEL, max_tokens=20
        )
    assert "retrieval" in first.text.lower()
    assert first.prompt_tokens > 0
    assert first.completion_tokens > 0
    assert not first.cached
    assert second.cached
    assert second.text == first.text


@pytest.mark.skipif(not ollama_running(), reason="Ollama is not running")
def test_real_json_mode() -> None:
    with LLMClient() as client:
        completion = client.complete(
            'Reply with a JSON object {"answer": <the number>}: what is 2 + 2?',
            MODEL,
            json_mode=True,
        )
    assert '"answer"' in completion.text
