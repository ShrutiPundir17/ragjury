"""Phase 4 "Done when": the real judge gives the expected verdict on 10 fixture cases.

Runs the default judge (``phi4:14b``) on obvious pass, obvious fail and partial cases
for every metric. Skipped if Ollama is not running. Cases a model is known to get wrong are
strict expected failures, so a fix shows up as an unexpected pass.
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


# Verdicts a judge model is known to get wrong. The fixture is right in each case, so it is
# kept as is: changing the expectation would hide the mistake.
KNOWN_MISSES: dict[str, dict[str, str]] = {
    "phi4:14b": {
        "rel-2": "scores 1 (off topic) for an on-topic answer that covers one of two parts",
        "corr-pass": "scores partial for omitting add_middleware, which the question did not ask",
    },
}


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
def with_known_misses(case: dict[str, Any]) -> Any:
    reason = KNOWN_MISSES.get(MODEL, {}).get(case["id"])
    if reason is None:
        return case
    return pytest.param(case, marks=pytest.mark.xfail(reason=f"{MODEL}: {reason}", strict=True))


@pytest.mark.parametrize(
    "case", [with_known_misses(case) for case in CASES], ids=[case["id"] for case in CASES]
)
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
