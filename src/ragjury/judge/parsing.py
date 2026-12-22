"""Turn a judge model's reply into a checked verdict.

Small local models often wrap JSON in prose or Markdown fences, or slip in a wrong type.
`extract_json_object` finds the first JSON object in the reply; the ``parse_*`` functions
check it against the metric's schema. Any problem raises `JudgeOutputError`, which the
judge answers by asking again; it is never turned into a score.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Literal

Correctness = Literal["pass", "partial", "fail"]
CORRECTNESS_VERDICTS: tuple[Correctness, ...] = ("pass", "partial", "fail")
RELEVANCE_SCORES = (1, 2, 3)

_FENCE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)


class JudgeOutputError(ValueError):
    """A judge reply that is not valid JSON or does not match the metric's schema."""


@dataclass(frozen=True, slots=True)
class Claim:
    """One claim from an answer and whether the passages support it."""

    claim: str
    supported: bool


def extract_json_object(text: str) -> dict[str, Any]:
    """Return the first JSON object in ``text``.

    Accepts a bare object, one inside a Markdown code fence, or one surrounded by prose.

    Raises:
        JudgeOutputError: If no JSON object can be decoded.
    """
    candidates = [match.strip() for match in _FENCE.findall(text)] + [text.strip()]
    decoder = json.JSONDecoder()
    for candidate in candidates:
        start = candidate.find("{")
        while start != -1:
            try:
                value, _ = decoder.raw_decode(candidate, start)
            except json.JSONDecodeError:
                start = candidate.find("{", start + 1)
                continue
            if isinstance(value, dict):
                return value
            start = candidate.find("{", start + 1)
    msg = "the reply contains no JSON object"
    raise JudgeOutputError(msg)


def _reasoning(data: dict[str, Any]) -> str:
    reasoning = data.get("reasoning")
    if not isinstance(reasoning, str) or not reasoning.strip():
        msg = '"reasoning" must be a non-empty string'
        raise JudgeOutputError(msg)
    return reasoning.strip()


def parse_faithfulness(data: dict[str, Any]) -> tuple[str, tuple[Claim, ...]]:
    """Check a faithfulness reply: ``{"reasoning": str, "claims": [{claim, supported}]}``.

    Returns:
        The reasoning and the claims, at least one.

    Raises:
        JudgeOutputError: If the reply does not match the schema.
    """
    reasoning = _reasoning(data)
    raw_claims = data.get("claims")
    if not isinstance(raw_claims, list) or not raw_claims:
        msg = '"claims" must be a non-empty list'
        raise JudgeOutputError(msg)
    claims = []
    for item in raw_claims:
        if not isinstance(item, dict):
            msg = 'each claim must be an object with "claim" and "supported"'
            raise JudgeOutputError(msg)
        text, supported = item.get("claim"), item.get("supported")
        if not isinstance(text, str) or not text.strip():
            msg = '"claim" must be a non-empty string'
            raise JudgeOutputError(msg)
        if isinstance(supported, str) and supported.strip().lower() in ("true", "false"):
            supported = supported.strip().lower() == "true"
        if not isinstance(supported, bool):
            msg = '"supported" must be true or false'
            raise JudgeOutputError(msg)
        claims.append(Claim(text.strip(), supported))
    return reasoning, tuple(claims)


def supported_ratio(claims: tuple[Claim, ...]) -> float:
    """Return the share of supported claims (the faithfulness score).

    A claim listed more than once counts once: repeats would otherwise weigh it more.
    Claims match when equal after ignoring case, spacing and a final full stop; a claim
    counts as supported only if every copy of it is.

    Raises:
        ValueError: If there are no claims; an answer with no claims has no score.
    """
    if not claims:
        msg = "faithfulness needs at least one claim"
        raise ValueError(msg)
    verdicts: dict[str, bool] = {}
    for claim in claims:
        key = claim_key(claim.claim)
        verdicts[key] = verdicts.get(key, True) and claim.supported
    return sum(verdicts.values()) / len(verdicts)


def claim_key(text: str) -> str:
    """Return the form two claims are compared in: lower case, single spaces, no final '.'."""
    return " ".join(text.casefold().split()).rstrip(".")


def parse_relevance(data: dict[str, Any]) -> tuple[str, int]:
    """Check a relevance reply: ``{"reasoning": str, "score": 1 | 2 | 3}``.

    Raises:
        JudgeOutputError: If the reply does not match the schema.
    """
    reasoning = _reasoning(data)
    score = data.get("score")
    if isinstance(score, str) and score.strip().isdigit():
        score = int(score.strip())
    if isinstance(score, float) and score.is_integer():
        score = int(score)
    if isinstance(score, bool) or score not in RELEVANCE_SCORES:
        msg = '"score" must be 1, 2 or 3'
        raise JudgeOutputError(msg)
    return reasoning, int(score)


def parse_correctness(data: dict[str, Any]) -> tuple[str, Correctness]:
    """Check a correctness reply: ``{"reasoning": str, "score": "pass"|"partial"|"fail"}``.

    Raises:
        JudgeOutputError: If the reply does not match the schema.
    """
    reasoning = _reasoning(data)
    score = data.get("score")
    verdict = score.strip().lower() if isinstance(score, str) else None
    for allowed in CORRECTNESS_VERDICTS:
        if verdict == allowed:
            return reasoning, allowed
    msg = '"score" must be "pass", "partial" or "fail"'
    raise JudgeOutputError(msg)
