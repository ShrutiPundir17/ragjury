"""Tests for the LLM judge with a scripted fake model: prompts, retries, errors, rules."""

from __future__ import annotations

import json
import threading
from collections.abc import Mapping, Sequence
from typing import ClassVar

import pytest

from ragjury.datagen.schema import GoldenQuestion, GoldSpan
from ragjury.exceptions import ConfigError, JudgeError, ProviderError
from ragjury.judge.judge import (
    JUDGE_METRICS,
    MAX_REPLY_TOKENS,
    RULE,
    LLMJudge,
    MetricJudgment,
    judge_answer,
    judgment_details,
    load_judge_prompt,
)
from ragjury.judge.parsing import Claim, claim_key, supported_ratio
from ragjury.metrics.refusal import false_refusal_rate, refusal_accuracy, refusal_correct
from ragjury.providers.base import Completion, CompletionRequest
from ragjury.providers.client import LLMClient

FAITH = json.dumps(
    {
        "reasoning": "two of three",
        "claims": [
            {"claim": "a", "supported": True},
            {"claim": "b", "supported": True},
            {"claim": "c", "supported": False},
        ],
    }
)
RELEVANT = '{"reasoning": "on topic", "score": 3}'
PASS = '{"reasoning": "matches", "score": "pass"}'
FAIL = '{"reasoning": "contradicts", "score": "fail"}'


def metric_of(request: CompletionRequest) -> str:
    system = request.system or ""
    if "fact-checker" in system:
        return "faithfulness"
    if "how well an answer addresses" in system:
        return "relevance"
    if "grade an answer against a reference" in system:
        return "correctness"
    return "generator"


class JudgeProvider:
    """A fake model that replies per metric from a script, then with a valid default."""

    name = "ollama"
    defaults: ClassVar[dict[str, str]] = {
        "faithfulness": FAITH,
        "relevance": RELEVANT,
        "correctness": PASS,
        "generator": "Use CORSMiddleware [cors.md#chunk_0].",
    }

    def __init__(
        self, script: Mapping[str, Sequence[str | BaseException | Completion]] | None = None
    ) -> None:
        self.script = {metric: list(replies) for metric, replies in (script or {}).items()}
        self.requests: list[CompletionRequest] = []
        self._lock = threading.Lock()

    def calls(self, metric: str) -> list[CompletionRequest]:
        return [request for request in self.requests if metric_of(request) == metric]

    def complete(self, request: CompletionRequest) -> Completion:
        metric = metric_of(request)
        with self._lock:
            self.requests.append(request)
            replies = self.script.get(metric, [])
            reply = replies.pop(0) if replies else self.defaults[metric]
        if isinstance(reply, BaseException):
            raise reply
        if isinstance(reply, Completion):
            return reply
        return Completion(text=reply, provider=self.name, model=request.model, latency_ms=10.0)

    def close(self) -> None:
        pass


def make_judge(
    script: dict[str, Sequence[str | Exception | Completion]] | None = None, **kwargs: object
) -> tuple[LLMJudge, JudgeProvider]:
    provider = JudgeProvider(script)
    return LLMJudge(LLMClient({"ollama": provider}), "judge-model", **kwargs), provider  # type: ignore[arg-type]


def golden(type_: str = "factual") -> GoldenQuestion:
    answerable = type_ not in ("unanswerable", "adversarial")
    spans = (GoldSpan(doc_id="a.md", start=0, end=4, text="text"),) if answerable else ()
    return GoldenQuestion(
        id="q001",
        question="How do I enable CORS?",
        expected_answer="Use CORSMiddleware.",
        type=type_,  # type: ignore[arg-type]
        difficulty="easy",
        answerable=answerable,
        gold_doc_ids=("a.md",) if answerable else (),
        gold_spans=spans,
        source="human",
        reviewed_by="Tester",
    )


# --- prompts ---------------------------------------------------------------------------


@pytest.mark.parametrize("metric", JUDGE_METRICS)
def test_every_metric_has_a_v1_prompt(metric: str) -> None:
    prompt = load_judge_prompt(f"{metric}_v1")
    assert prompt.metric == metric
    assert '"reasoning"' in prompt.system
    assert prompt.system.index('"reasoning"') < prompt.system.index(
        '"claims"' if metric == "faithfulness" else '"score"'
    )
    assert prompt.system.count("Example ") == 2
    assert len(prompt.sha256) == 64


def test_prompt_render_fills_values_and_keeps_json_braces() -> None:
    _, user = load_judge_prompt("correctness_v1").render(question="Q?", reference="R.", answer="A.")
    assert "Q?" in user and "R." in user and "A." in user
    assert "$" not in user


@pytest.mark.parametrize("version", ["faithfulness_v9", "toxicity_v1", "../x", "relevance"])
def test_unknown_prompt_is_a_config_error(version: str) -> None:
    with pytest.raises(ConfigError, match="unknown judge prompt"):
        load_judge_prompt(version)


def test_prompt_for_the_wrong_metric_is_refused() -> None:
    provider = JudgeProvider()
    with pytest.raises(ConfigError, match="scores relevance, not faithfulness"):
        LLMJudge(LLMClient({"ollama": provider}), prompt_versions={"faithfulness": "relevance_v1"})


def test_max_attempts_must_be_positive() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        make_judge(max_attempts=0)


# --- one metric ------------------------------------------------------------------------


def test_faithfulness_score_is_computed_from_the_claims() -> None:
    judge, provider = make_judge()
    judgment = judge.faithfulness("Q?", "answer", ["[a.md#chunk_0]\npassage one", "two"])
    assert judgment.score == pytest.approx(2 / 3)
    assert judgment.details["claims"][2] == {"claim": "c", "supported": False}
    assert judgment.judge_model == "judge-model"
    assert judgment.prompt_version == "faithfulness_v1"
    assert judgment.attempts == 1
    [request] = provider.requests
    assert request.json_mode and request.temperature == 0
    assert "passage one" in request.prompt and "answer" in request.prompt


def test_faithfulness_without_passages_says_so() -> None:
    judge, provider = make_judge()
    judge.faithfulness("Q?", "answer", [])
    assert "(no passages)" in provider.requests[0].prompt


def test_relevance_and_correctness() -> None:
    judge, _ = make_judge()
    assert judge.relevance("Q?", "A").score == 3
    correctness = judge.correctness("Q?", "A", "R")
    assert correctness.verdict == "pass" and correctness.score is None
    assert correctness.reasoning == "matches"


def test_unusable_reply_is_retried_with_a_note() -> None:
    judge, provider = make_judge({"relevance": ["no json", '{"reasoning": "r", "score": 9}']})
    judgment = judge.relevance("Q?", "A")
    assert judgment.score == 3 and judgment.attempts == 3
    first, second, third = provider.requests
    assert "could not be used" not in first.prompt
    assert "no JSON object" in second.prompt
    assert "1, 2 or 3" in third.prompt


def test_faithfulness_with_no_claims_is_retried() -> None:
    judge, _ = make_judge({"faithfulness": ['{"reasoning": "r", "claims": []}']})
    assert judge.faithfulness("Q?", "A", ["p"]).attempts == 2


def test_judge_error_after_all_attempts_never_a_zero() -> None:
    judge, provider = make_judge({"correctness": ["bad", "bad", "bad"]})
    with pytest.raises(JudgeError, match="correctness: no usable judge reply after 3 attempts"):
        judge.correctness("Q?", "A", "R")
    assert len(provider.requests) == 3


def test_provider_errors_propagate() -> None:
    judge, _ = make_judge({"relevance": [ProviderError("down")]})
    with pytest.raises(ProviderError, match="down"):
        judge.relevance("Q?", "A")


def test_judging_again_uses_the_cache(tmp_path: object) -> None:
    from pathlib import Path

    from ragjury.providers import LLMCache

    provider = JudgeProvider()
    cache = LLMCache(Path(str(tmp_path)) / "llm.sqlite")
    judge = LLMJudge(LLMClient({"ollama": provider}, cache=cache), "judge-model")
    assert not judge.relevance("Q?", "A").cached
    assert judge.relevance("Q?", "A").cached
    assert len(provider.requests) == 1


# --- judge_answer: which checks run --------------------------------------------------------


def test_answered_answerable_question_gets_three_verdicts() -> None:
    judge, provider = make_judge()
    judged = judge_answer(judge, golden(), "Use CORSMiddleware.", False, ["passage"])
    assert judged.faithfulness == pytest.approx(2 / 3)
    assert judged.relevance == 3
    assert judged.correctness == "pass"
    assert judged.refusal_correct is None
    assert [j.metric for j in judged.judgments] == ["faithfulness", "relevance", "correctness"]
    assert len(provider.requests) == 3
    assert "Use CORSMiddleware." in provider.calls("correctness")[0].prompt


def test_declined_answerable_question_fails_by_rule_without_calls() -> None:
    judge, provider = make_judge()
    judged = judge_answer(judge, golden(), "I don't know.", True, ["passage"])
    assert judged.correctness == "fail"
    assert judged.faithfulness is None and judged.relevance is None
    assert judged.refusal_correct is None
    [rule] = judged.judgments
    assert rule.judge_model == RULE and rule.prompt_version == RULE and rule.attempts == 0
    assert provider.requests == []


@pytest.mark.parametrize("type_", ["unanswerable", "adversarial"])
def test_declining_a_should_decline_question_is_correct(type_: str) -> None:
    judge, provider = make_judge()
    judged = judge_answer(judge, golden(type_), "I don't know.", True, [])
    assert judged.refusal_correct is True
    assert judged.correctness is None
    [refusal] = judged.judgments
    assert refusal.metric == "refusal" and refusal.score == 1.0
    assert provider.requests == []


def test_answering_an_unanswerable_question_is_a_hallucination() -> None:
    judge, provider = make_judge()
    judged = judge_answer(judge, golden("unanswerable"), "Use the rate_limit flag.", False, ["p"])
    assert judged.refusal_correct is False
    assert judged.correctness == "fail"
    assert judged.faithfulness is not None and judged.relevance == 3
    assert provider.calls("correctness") == []
    refusal = judged.judgments[-1]
    assert refusal.metric == "refusal" and refusal.score == 0.0
    assert "hallucination" in refusal.reasoning


@pytest.mark.parametrize(("reply", "expected"), [(PASS, True), (FAIL, False)])
def test_false_premise_is_handled_when_the_answer_corrects_it(reply: str, expected: bool) -> None:
    judge, provider = make_judge({"correctness": [reply]})
    judged = judge_answer(judge, golden("adversarial"), "Actually it uses Pydantic.", False, ["p"])
    assert judged.refusal_correct is expected
    assert judged.judgments[-1].score == float(expected)
    assert "Use CORSMiddleware." in provider.calls("correctness")[0].prompt


def test_failed_correctness_leaves_the_refusal_undecided() -> None:
    judge, _ = make_judge({"correctness": ["bad", "bad", "bad"]})
    judged = judge_answer(judge, golden("adversarial"), "An answer.", False, ["p"])
    assert judged.refusal_correct is None and judged.correctness is None
    assert {j.metric for j in judged.errors} == {"correctness", "refusal"}


def test_judge_failures_are_recorded_as_errors_not_zeros() -> None:
    judge, _ = make_judge(
        {"faithfulness": ["x", "x", "x"], "relevance": [ProviderError("timeout")]}
    )
    judged = judge_answer(judge, golden(), "Use CORSMiddleware.", False, ["p"])
    assert judged.faithfulness is None and judged.relevance is None
    assert judged.correctness == "pass"
    errors = {j.metric: j.error for j in judged.errors}
    assert errors["faithfulness"] is not None and "JudgeError" in errors["faithfulness"]
    assert errors["relevance"] == "ProviderError: timeout"
    assert all(j.score is None for j in judged.errors)


def test_judgment_details_are_json() -> None:
    judgment = MetricJudgment("faithfulness", details={"claims": [{"claim": "a"}]})
    assert json.loads(judgment_details(judgment)) == {"claims": [{"claim": "a"}]}


# --- refusal metrics ---------------------------------------------------------------------


def test_refusal_metrics() -> None:
    assert refusal_correct(refused=True) is True
    assert refusal_correct(refused=False, corrected=True) is True
    assert refusal_correct(refused=False) is False
    assert refusal_accuracy([True, True, False, True]) == 0.75
    assert false_refusal_rate([False, True, False, False]) == 0.25
    with pytest.raises(ValueError, match="should be declined"):
        refusal_accuracy([])
    with pytest.raises(ValueError, match="answerable"):
        false_refusal_rate([])


RELEASED_PROMPTS = {
    "faithfulness_v1": "5d28fcc2524ca543fcb485218829dec7ab50bf1de1d1bb6e8799a420b6ca2849",
    "relevance_v1": "5d57bddd75bcdefd69e80c238d41128bb5feee051fc0ed132e012cd84304ce9c",
    "correctness_v1": "9ed7dfdd8b20c693a255a96a3016daf7843b7b78c2b769e53385c0a9649ac349",
}


@pytest.mark.parametrize(("version", "sha256"), RELEASED_PROMPTS.items())
def test_released_prompts_never_change(version: str, sha256: str) -> None:
    # Stored judgments name their prompt version; editing a released prompt would make
    # old and new scores look comparable when they are not. Add a _v2 file instead.
    assert load_judge_prompt(version).sha256 == sha256


# --- runaway replies and repeated claims -----------------------------------------------


def test_a_cut_off_reply_is_retried_with_a_note_and_never_parsed() -> None:
    # A reply cut off at the cap can still hold a complete inner object (one claim);
    # it must not be mistaken for the reply.
    claim = '{"claim": "x", "supported": true}'
    cut_off = Completion(
        text='{"reasoning": "r", "claims": [' + ", ".join([claim] * 60),
        provider="ollama",
        model="judge-model",
        latency_ms=10.0,
        completion_tokens=MAX_REPLY_TOKENS,
    )
    judge, provider = make_judge({"faithfulness": [cut_off]})
    judgment = judge.faithfulness("Q?", "answer", ["passage"])
    assert judgment.attempts == 2 and judgment.score == pytest.approx(2 / 3)
    retry = provider.calls("faithfulness")[1].prompt
    assert "too long and was cut off" in retry and "stating each point once" in retry


def test_replies_cut_off_every_time_are_a_judge_error() -> None:
    cut_off = Completion(
        text='{"reasoning": "r", "claims": [{"claim": "x", "supported": true}',
        provider="ollama",
        model="judge-model",
        latency_ms=10.0,
        completion_tokens=MAX_REPLY_TOKENS + 5,
    )
    judge, _ = make_judge({"faithfulness": [cut_off] * 3})
    with pytest.raises(JudgeError, match="cut off at the 1024-token limit"):
        judge.faithfulness("Q?", "answer", ["passage"])


def test_repeated_claims_count_once() -> None:
    claims = (
        Claim("FastAPI uses Starlette.", True),
        Claim("fastapi  uses starlette", True),  # same claim: case, spacing, full stop
        Claim("It listens on port 9000", False),
    )
    assert supported_ratio(claims) == pytest.approx(1 / 2)
    assert claim_key(" A  b. ") == "a b"


def test_a_repeated_claim_is_supported_only_if_every_copy_is() -> None:
    claims = (Claim("x", True), Claim("X.", False), Claim("y", True))
    assert supported_ratio(claims) == pytest.approx(1 / 2)
