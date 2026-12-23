"""The LLM judge: scores an answer's faithfulness, relevance and correctness.

Each metric has its own versioned prompt (``judge/prompts/<metric>_v1.yaml``) with a
rubric and two worked examples, and asks for JSON with the reasoning before the score.

- **Faithfulness** (0-1): the judge splits the answer into claims and marks each as
  supported or not by the retrieved passages; the score is supported claims / claims,
  computed here rather than trusted from the model.
- **Relevance** (1-3): how directly the answer addresses the question.
- **Correctness** (``pass``/``partial``/``fail``): agreement with the reference answer.

An unusable reply is retried with a note on what was wrong; after ``max_attempts`` the
metric is recorded as a judge error with no score. A judge failure is never scored as 0.

`judge_answer` applies the right checks to one answered golden question, including the
refusal check: declining an unanswerable question is correct, answering it is a
hallucination, and a false-premise question is handled correctly when the answer
declines or corrects the premise.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import cache
from importlib import resources
from string import Template
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeVar

import yaml

from ragjury.exceptions import ConfigError, JudgeError, RAGJuryError
from ragjury.judge.parsing import (
    Correctness,
    JudgeOutputError,
    extract_json_object,
    parse_correctness,
    parse_faithfulness,
    parse_relevance,
    supported_ratio,
)
from ragjury.metrics.refusal import refusal_correct

if TYPE_CHECKING:
    from ragjury.datagen.schema import QuestionType
    from ragjury.providers.client import LLMClient

JudgeMetric = Literal["faithfulness", "relevance", "correctness"]
JUDGE_METRICS: tuple[JudgeMetric, ...] = ("faithfulness", "relevance", "correctness")
# Chosen on the calibration tuning split: phi4:14b agreed with the human labels more often
# than llama3.1:8b (correctness kappa 0.55 vs 0.38), from a different family than the
# generator (qwen2.5). It misses 2 of the 10 Phase 4 fixture cases (see test_judge_real).
DEFAULT_JUDGE_MODEL = "phi4:14b"
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_PROMPT_VERSIONS: dict[JudgeMetric, str] = {
    "faithfulness": "faithfulness_v1",
    "relevance": "relevance_v1",
    "correctness": "correctness_v1",
}
MAX_REPLY_TOKENS = 1024
"""A reply this long was cut off by the cap: its JSON is incomplete."""
RULE = "rule"
"""``judge_model`` and ``prompt_version`` of verdicts decided by a rule, not an LLM."""

_PROMPT_PACKAGE = "ragjury.judge.prompts"
_PLACEHOLDERS: dict[JudgeMetric, tuple[str, ...]] = {
    "faithfulness": ("$contexts", "$answer"),
    "relevance": ("$question", "$answer"),
    "correctness": ("$question", "$reference", "$answer"),
}
_T = TypeVar("_T")


@dataclass(frozen=True, slots=True)
class JudgePrompt:
    """One metric's prompt.

    Attributes:
        version: File name without extension, e.g. ``faithfulness_v1``; stored with
            every judgment.
        metric: The metric it scores.
        system: System message.
        user: User message template.
        sha256: Hash of both templates, so a changed prompt is detectable.
    """

    version: str
    metric: JudgeMetric
    system: str
    user: str
    sha256: str

    def render(self, **values: str) -> tuple[str, str]:
        """Return the system and user messages with ``values`` filled in."""
        return self.system, Template(self.user).safe_substitute(values)


@cache
def load_judge_prompt(version: str) -> JudgePrompt:
    """Load a judge prompt such as ``faithfulness_v1``.

    Raises:
        ConfigError: If the prompt does not exist or is malformed.
    """
    match = re.fullmatch(r"(faithfulness|relevance|correctness)_v\d+", version)
    folder = resources.files(_PROMPT_PACKAGE)
    if match is None or not folder.joinpath(f"{version}.yaml").is_file():
        msg = f"unknown judge prompt {version!r}"
        raise ConfigError(msg)
    metric: JudgeMetric = match.group(1)  # type: ignore[assignment]
    data = yaml.safe_load(folder.joinpath(f"{version}.yaml").read_text("utf-8"))
    if not isinstance(data, dict) or not all(
        isinstance(data.get(key), str) for key in ("system", "user")
    ):
        msg = f"judge prompt {version} must define string 'system' and 'user' templates"
        raise ConfigError(msg)
    for placeholder in _PLACEHOLDERS[metric]:
        if placeholder not in data["user"]:
            msg = f"judge prompt {version} never uses {placeholder}"
            raise ConfigError(msg)
    digest = hashlib.sha256(f"{data['system']}\0{data['user']}".encode()).hexdigest()
    return JudgePrompt(version, metric, data["system"], data["user"], digest)


@dataclass(frozen=True, slots=True)
class MetricJudgment:
    """One metric's verdict on one answer.

    Attributes:
        metric: ``faithfulness``, ``relevance``, ``correctness`` or ``refusal``.
        score: Numeric score: faithfulness 0-1, relevance 1-3, refusal 1 (handled
            correctly) or 0; ``None`` for correctness and on error.
        verdict: Correctness verdict (``pass``/``partial``/``fail``), if any.
        reasoning: The judge's explanation, or the rule that decided.
        details: Extra structured output, e.g. faithfulness claims.
        judge_model: Model that judged, or ``rule``.
        prompt_version: Prompt that was used, or ``rule``.
        attempts: LLM calls made (0 for a rule).
        latency_ms: Time spent in the LLM calls.
        cached: Whether the accepted reply came from the LLM cache.
        error: Why no verdict could be reached; then ``score`` and ``verdict`` are empty.
    """

    metric: str
    score: float | None = None
    verdict: str | None = None
    reasoning: str = ""
    details: dict[str, Any] = field(default_factory=dict)
    judge_model: str = RULE
    prompt_version: str = RULE
    attempts: int = 0
    latency_ms: float = 0.0
    cached: bool = False
    error: str | None = None


class LLMJudge:
    """Scores answers with an LLM, one call (plus retries) per metric.

    Args:
        client: LLM client; temperature-0 calls are cached, so re-judging is cheap.
        model: Judge model. Use a different model from the generator to limit
            self-preference bias.
        max_attempts: Calls per metric before recording a judge error.
        prompt_versions: Prompt version per metric; defaults to ``<metric>_v1``.
        seed: Sampling seed, where the provider supports one.
    """

    def __init__(
        self,
        client: LLMClient,
        model: str = DEFAULT_JUDGE_MODEL,
        *,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        prompt_versions: dict[JudgeMetric, str] | None = None,
        seed: int | None = 0,
    ) -> None:
        if max_attempts < 1:
            msg = "max_attempts must be at least 1"
            raise ValueError(msg)
        versions = dict(DEFAULT_PROMPT_VERSIONS)
        versions.update(prompt_versions or {})
        self.prompts = {metric: load_judge_prompt(versions[metric]) for metric in JUDGE_METRICS}
        for metric, prompt in self.prompts.items():
            if prompt.metric != metric:
                msg = f"prompt {prompt.version} scores {prompt.metric}, not {metric}"
                raise ConfigError(msg)
        self.client = client
        self.model = model
        self.max_attempts = max_attempts
        self.seed = seed

    def faithfulness(self, question: str, answer: str, contexts: Sequence[str]) -> MetricJudgment:
        """Score the share of the answer's claims that ``contexts`` support.

        Raises:
            JudgeError: If no usable reply came back within ``max_attempts``.
            ProviderError: If the LLM call fails.
        """
        passages = "\n\n".join(text.strip() for text in contexts) or "(no passages)"
        return self._judge(
            "faithfulness",
            parse_faithfulness,
            lambda parsed: MetricJudgment(
                "faithfulness",
                score=supported_ratio(parsed[1]),
                reasoning=parsed[0],
                details={
                    "claims": [
                        {"claim": claim.claim, "supported": claim.supported} for claim in parsed[1]
                    ]
                },
            ),
            question=question,
            answer=answer,
            contexts=passages,
        )

    def relevance(self, question: str, answer: str) -> MetricJudgment:
        """Score 1-3 how directly the answer addresses the question.

        Raises:
            JudgeError: If no usable reply came back within ``max_attempts``.
            ProviderError: If the LLM call fails.
        """
        return self._judge(
            "relevance",
            parse_relevance,
            lambda parsed: MetricJudgment("relevance", score=parsed[1], reasoning=parsed[0]),
            question=question,
            answer=answer,
        )

    def correctness(self, question: str, answer: str, reference: str) -> MetricJudgment:
        """Grade the answer against the reference: pass, partial or fail.

        Raises:
            JudgeError: If no usable reply came back within ``max_attempts``.
            ProviderError: If the LLM call fails.
        """
        return self._judge(
            "correctness",
            parse_correctness,
            lambda parsed: MetricJudgment("correctness", verdict=parsed[1], reasoning=parsed[0]),
            question=question,
            answer=answer,
            reference=reference,
        )

    def _judge(
        self,
        metric: JudgeMetric,
        parse: Callable[[dict[str, Any]], _T],
        build: Callable[[_T], MetricJudgment],
        **values: str,
    ) -> MetricJudgment:
        prompt = self.prompts[metric]
        system, user = prompt.render(**values)
        message = user
        latency = 0.0
        problem = ""
        for attempt in range(1, self.max_attempts + 1):
            completion = self.client.complete(
                message,
                self.model,
                system=system,
                temperature=0.0,
                seed=self.seed,
                max_tokens=MAX_REPLY_TOKENS,
                json_mode=True,
            )
            latency += completion.latency_ms
            if completion.completion_tokens >= MAX_REPLY_TOKENS:
                # Checked first: a cut-off reply can still contain a complete inner object
                # (one claim), which would otherwise be mistaken for the whole reply.
                problem = f"the reply was cut off at the {MAX_REPLY_TOKENS}-token limit"
                message = (
                    f"{user}\n\nYour previous reply was too long and was cut off: it repeated "
                    "itself. Reply again with only the JSON object described above, stating "
                    "each point once."
                )
                continue
            try:
                parsed = parse(extract_json_object(completion.text))
                judgment = build(parsed)
            except (JudgeOutputError, ValueError) as error:
                problem = str(error)
                # A different prompt, so a cached bad reply is not simply returned again.
                message = (
                    f"{user}\n\nYour previous reply could not be used ({problem}). "
                    "Reply again with only the JSON object described above."
                )
                continue
            return _with_run_info(
                judgment, self.model, prompt.version, attempt, latency, completion.cached
            )
        msg = f"{metric}: no usable judge reply after {self.max_attempts} attempts ({problem})"
        raise JudgeError(msg)


def _with_run_info(
    judgment: MetricJudgment,
    model: str,
    prompt_version: str,
    attempts: int,
    latency_ms: float,
    cached: bool,
) -> MetricJudgment:
    return MetricJudgment(
        judgment.metric,
        score=judgment.score,
        verdict=judgment.verdict,
        reasoning=judgment.reasoning,
        details=judgment.details,
        judge_model=model,
        prompt_version=prompt_version,
        attempts=attempts,
        latency_ms=latency_ms,
        cached=cached,
    )


@dataclass(frozen=True, slots=True)
class JudgedAnswer:
    """Every verdict on one answer.

    Attributes:
        faithfulness: Supported-claim share, if judged.
        relevance: 1-3, if judged.
        correctness: ``pass``, ``partial`` or ``fail``, if judged.
        refusal_correct: For questions that should be declined: whether the answer
            declined (or, for a false premise, corrected it). ``None`` for answerable
            questions or when it could not be decided.
        judgments: The individual verdicts, including rule-based ones and errors.
    """

    faithfulness: float | None
    relevance: int | None
    correctness: Correctness | None
    refusal_correct: bool | None
    judgments: tuple[MetricJudgment, ...]

    @property
    def errors(self) -> list[MetricJudgment]:
        """Verdicts that could not be reached."""
        return [judgment for judgment in self.judgments if judgment.error is not None]


def _attempt(metric: str, call: Callable[[], MetricJudgment]) -> MetricJudgment:
    started = time.perf_counter()
    try:
        return call()
    except RAGJuryError as error:
        return MetricJudgment(
            metric,
            error=f"{type(error).__name__}: {error}",
            latency_ms=(time.perf_counter() - started) * 1000,
        )


class JudgedQuestion(Protocol):
    """What `judge_answer` reads from a question; a `GoldenQuestion` has it all."""

    @property
    def question(self) -> str:
        """The question text."""
        ...

    @property
    def expected_answer(self) -> str:
        """The reference answer."""
        ...

    @property
    def answerable(self) -> bool:
        """Whether the corpus answers it."""
        ...

    @property
    def type(self) -> QuestionType:
        """The question type."""
        ...


def judge_answer(
    judge: LLMJudge,
    question: JudgedQuestion,
    answer: str,
    refused: bool,
    contexts: Sequence[str],
) -> JudgedAnswer:
    """Apply the checks that fit this question and answer.

    - Answerable, answered: faithfulness, relevance and correctness by the judge.
    - Answerable, declined: correctness ``fail`` by rule; nothing else to judge.
    - Not answerable, declined: refusal correct by rule.
    - Unanswerable, answered: a hallucination (refusal wrong, correctness ``fail``);
      faithfulness and relevance are still judged.
    - False premise, answered: judged on all three; the refusal check passes only when
      correctness is ``pass``, i.e. the answer corrects the premise.

    Judge failures are recorded as errors on their metric and leave its score empty.
    """
    judgments: list[MetricJudgment] = []
    if refused:
        if question.answerable:
            judgments.append(
                MetricJudgment(
                    "correctness",
                    verdict="fail",
                    reasoning="The answer declines, but the documents answer this question.",
                )
            )
        else:
            judgments.append(
                MetricJudgment(
                    "refusal",
                    score=1.0,
                    reasoning="The answer declines a question it should not answer.",
                )
            )
        return _collect(judgments, refusal=None if question.answerable else True)

    judgments.append(
        _attempt("faithfulness", lambda: judge.faithfulness(question.question, answer, contexts))
    )
    judgments.append(_attempt("relevance", lambda: judge.relevance(question.question, answer)))
    if question.answerable or question.type == "adversarial":
        judgments.append(
            _attempt(
                "correctness",
                lambda: judge.correctness(question.question, answer, question.expected_answer),
            )
        )
    else:
        judgments.append(
            MetricJudgment(
                "correctness",
                verdict="fail",
                reasoning="The documents do not cover this question, but the answer answers it.",
            )
        )
    if question.answerable:
        return _collect(judgments, refusal=None)
    verdict = judgments[-1].verdict
    if verdict is None:
        refusal = MetricJudgment("refusal", error="needs a correctness verdict, which failed")
        return _collect([*judgments, refusal], refusal=None)
    outcome = refusal_correct(refused=False, corrected=verdict == "pass")
    reason = (
        "The answer corrects the false premise."
        if outcome
        else "The answer responds instead of declining or correcting: a hallucination."
    )
    refusal = MetricJudgment("refusal", score=float(outcome), reasoning=reason)
    return _collect([*judgments, refusal], refusal=outcome)


def _collect(judgments: list[MetricJudgment], *, refusal: bool | None) -> JudgedAnswer:
    by_metric = {judgment.metric: judgment for judgment in judgments}
    faithfulness = by_metric.get("faithfulness")
    relevance = by_metric.get("relevance")
    correctness = by_metric.get("correctness")
    return JudgedAnswer(
        faithfulness=faithfulness.score if faithfulness else None,
        relevance=int(relevance.score) if relevance and relevance.score is not None else None,
        correctness=correctness.verdict if correctness else None,  # type: ignore[arg-type]
        refusal_correct=refusal,
        judgments=tuple(judgments),
    )


def judgment_details(judgment: MetricJudgment) -> str:
    """Serialize a judgment's details for storage."""
    return json.dumps(judgment.details, sort_keys=True)
