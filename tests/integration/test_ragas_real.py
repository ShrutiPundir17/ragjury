"""The RAGAS cross-check on the real local judge: obvious high and low cases per metric.

Skipped if Ollama is not running or the ``ragas`` extra is not installed.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Awaitable, Callable

import httpx
import pytest

from ragjury.judge.judge import DEFAULT_JUDGE_MODEL

pytest.importorskip("ragas")

from ragjury.judge.ragas_adapter import OllamaRagasScorer

MODEL = os.environ.get("RAGJURY_JUDGE_MODEL", DEFAULT_JUDGE_MODEL)
HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
CONTEXTS = (
    "To enable CORS, import CORSMiddleware from fastapi.middleware.cors and add it with "
    "app.add_middleware(CORSMiddleware, allow_origins=origins).",
    "allow_credentials indicates that cookies should be supported for cross-origin "
    "requests. It defaults to False.",
)
QUESTION = "How do I enable CORS in FastAPI?"


def ollama_running() -> bool:
    try:
        return httpx.get(f"{HOST}/api/version", timeout=2).status_code == 200
    except httpx.HTTPError:
        return False


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not ollama_running(), reason="Ollama is not running"),
]


# Known RAGAS misses per judge model, keyed by test. Each is a strict expected failure, so
# a fix in RAGAS or the model shows up as an unexpected pass.
KNOWN_MISSES: dict[str, dict[str, str]] = {
    "llama3.1:8b": {
        "uncovered_recall": (
            "the context-recall prompt makes the model list the passages' own sentences as "
            "statements and credit them, so an uncovered reference scores 2/3"
        ),
    },
    "phi4:14b": {
        "supported_faithfulness": (
            "the verdict step rejects 'listing the allowed origins in allow_origins' because "
            "the passage shows allow_origins=origins without the words 'allowed origins', so a "
            "supported answer scores 2/3"
        ),
    },
}


def known_miss(key: str) -> pytest.MarkDecorator:
    """Mark a test as a strict expected failure for the models where RAGAS misses it."""
    reason = KNOWN_MISSES.get(MODEL, {}).get(key)
    return pytest.mark.xfail(
        reason is not None, reason=f"Known RAGAS 0.4 + {MODEL} weakness: {reason}", strict=True
    )


def faithfulness(answer: str) -> float:
    return asyncio.run(_score(lambda s: s.faithfulness(QUESTION, answer, CONTEXTS)))


def recall(reference: str) -> float:
    return asyncio.run(_score(lambda s: s.context_recall(QUESTION, CONTEXTS, reference)))


async def _score(call: Callable[[OllamaRagasScorer], Awaitable[float]]) -> float:
    scorer = OllamaRagasScorer(MODEL, base_url=f"{HOST}/v1")
    try:
        return await call(scorer)
    finally:
        await scorer.aclose()


SUPPORTED = (
    "Import CORSMiddleware from fastapi.middleware.cors and add it with "
    "app.add_middleware, listing the allowed origins in allow_origins."
)
COVERED = "Add CORSMiddleware with app.add_middleware and pass the origins in allow_origins."
UNSUPPORTED = "Install the flask-cors package and decorate each route with @cross_origin."
# Nothing here is in the passages: a reference that mentions "the list of origins" is a
# partial case, and RAGAS rightly credits that part.
UNCOVERED = "Store sessions in Redis and set its eviction policy to allkeys-lru."


@known_miss("supported_faithfulness")
def test_supported_answer_scores_high() -> None:
    assert faithfulness(SUPPORTED) >= 0.8


def test_covered_reference_scores_high() -> None:
    assert recall(COVERED) >= 0.8


def test_unsupported_answer_scores_low() -> None:
    assert faithfulness(UNSUPPORTED) <= 0.2


@known_miss("uncovered_recall")
def test_uncovered_reference_scores_low() -> None:
    assert recall(UNCOVERED) <= 0.2
