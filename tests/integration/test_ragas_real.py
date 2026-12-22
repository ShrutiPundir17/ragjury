"""The RAGAS cross-check on the real local judge: obvious high and low cases per metric.

Skipped if Ollama is not running or the ``ragas`` extra is not installed.
"""

from __future__ import annotations

import asyncio
import os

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


def scores(answer: str, reference: str) -> tuple[float, float]:
    scorer = OllamaRagasScorer(MODEL, base_url=f"{HOST}/v1")

    async def both() -> tuple[float, float]:
        try:
            return (
                await scorer.faithfulness(QUESTION, answer, CONTEXTS),
                await scorer.context_recall(QUESTION, CONTEXTS, reference),
            )
        finally:
            await scorer.aclose()

    return asyncio.run(both())


def test_supported_answer_and_covered_reference_score_high() -> None:
    faithfulness, recall = scores(
        "Import CORSMiddleware from fastapi.middleware.cors and add it with "
        "app.add_middleware, listing the allowed origins in allow_origins.",
        "Add CORSMiddleware with app.add_middleware and pass the origins in allow_origins.",
    )
    assert faithfulness >= 0.8
    assert recall >= 0.8


UNSUPPORTED = "Install the flask-cors package and decorate each route with @cross_origin."
# Nothing here is in the passages: a reference that mentions "the list of origins" is a
# partial case, and RAGAS rightly credits that part.
UNCOVERED = "Store sessions in Redis and set its eviction policy to allkeys-lru."


def test_unsupported_answer_scores_low() -> None:
    faithfulness, _ = scores(UNSUPPORTED, UNCOVERED)
    assert faithfulness <= 0.2


@pytest.mark.xfail(
    strict=True,
    reason=(
        "Known RAGAS 0.4 + llama3.1:8b weakness: the context-recall prompt makes the model "
        "list the passages' own sentences as statements and credit them, so an uncovered "
        "reference scores 2/3. Strict, so a fix in RAGAS or the model shows up here."
    ),
)
def test_uncovered_reference_scores_low() -> None:
    _, recall = scores(UNSUPPORTED, UNCOVERED)
    assert recall <= 0.2
