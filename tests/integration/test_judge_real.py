"""Phase 4 "Done when": the real judge gives the expected verdict on 10 fixture cases.

Runs the default judge (``llama3.1:8b``) on obvious pass, obvious fail and partial cases
for every metric. Skipped if Ollama is not running.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from ragjury.judge.judge import DEFAULT_JUDGE_MODEL, LLMJudge, MetricJudgment
from ragjury.providers import LLMCache, LLMClient

pytestmark = pytest.mark.integration

MODEL = os.environ.get("RAGJURY_JUDGE_MODEL", DEFAULT_JUDGE_MODEL)
HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
CASES = [
    json.loads(line)
    for line in (Path(__file__).parents[1] / "fixtures" / "judge_cases.jsonl")
    .read_text()
    .splitlines()
]


def ollama_running() -> bool:
    try:
        return httpx.get(f"{HOST}/api/version", timeout=2).status_code == 200
    except httpx.HTTPError:
        return False


def faithfulness_band(score: float) -> str:
    """Map a faithfulness score to the fixture's expected band."""
    if score >= 0.8:
        return "pass"
    if score <= 0.2:
        return "fail"
    return "partial"


def run_case(judge: LLMJudge, case: dict[str, Any]) -> MetricJudgment:
    if case["metric"] == "faithfulness":
        return judge.faithfulness(case["question"], case["answer"], case["contexts"])
    if case["metric"] == "relevance":
        return judge.relevance(case["question"], case["answer"])
    return judge.correctness(case["question"], case["answer"], case["reference"])


@pytest.fixture(scope="module")
def judge(tmp_path_factory: pytest.TempPathFactory) -> Iterator[LLMJudge]:
    cache = LLMCache(tmp_path_factory.mktemp("judge") / "llm.sqlite")
    with LLMClient(cache=cache) as client:
        yield LLMJudge(client, MODEL)


@pytest.mark.skipif(not ollama_running(), reason="Ollama is not running")
@pytest.mark.parametrize("case", CASES, ids=[case["id"] for case in CASES])
def test_judge_gives_expected_verdict(judge: LLMJudge, case: dict[str, Any]) -> None:
    judgment = run_case(judge, case)
    assert judgment.error is None
    assert judgment.reasoning
    if case["metric"] == "faithfulness":
        assert judgment.score is not None
        got: object = faithfulness_band(judgment.score)
    elif case["metric"] == "relevance":
        got = judgment.score
    else:
        got = judgment.verdict
    assert got == case["expect"], f"{case['id']}: {judgment.reasoning} ({judgment.details})"
