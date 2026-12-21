"""Tests for reading judge replies: JSON extraction and per-metric schemas."""

from __future__ import annotations

import contextlib

import pytest
from hypothesis import given
from hypothesis import strategies as st

from ragjury.judge.parsing import (
    Claim,
    JudgeOutputError,
    extract_json_object,
    parse_correctness,
    parse_faithfulness,
    parse_relevance,
    supported_ratio,
)


@pytest.mark.parametrize(
    "text",
    [
        '{"reasoning": "ok", "score": 3}',
        '```json\n{"reasoning": "ok", "score": 3}\n```',
        '```\n{"reasoning": "ok", "score": 3}\n```',
        'Here is my verdict:\n{"reasoning": "ok", "score": 3}\nThanks!',
        '[1, 2] then {"reasoning": "ok", "score": 3}',
        'broken {"reasoning": and then {"reasoning": "ok", "score": 3}',
    ],
)
def test_extract_finds_the_object(text: str) -> None:
    assert extract_json_object(text) == {"reasoning": "ok", "score": 3}


def test_extract_keeps_braces_inside_strings() -> None:
    text = '{"reasoning": "path /items/{item_id} is fine", "score": 3}'
    assert extract_json_object(text)["reasoning"] == "path /items/{item_id} is fine"


def test_extract_returns_the_first_object() -> None:
    assert extract_json_object('{"a": 1} {"b": 2}') == {"a": 1}


@pytest.mark.parametrize("text", ["", "no json here", "[1, 2, 3]", '{"unclosed": ', "}{"])
def test_extract_rejects_replies_without_an_object(text: str) -> None:
    with pytest.raises(JudgeOutputError, match="no JSON object"):
        extract_json_object(text)


@given(st.text())
def test_extract_never_fails_with_anything_but_judge_output_error(text: str) -> None:
    with contextlib.suppress(JudgeOutputError):
        assert isinstance(extract_json_object(text), dict)


def test_faithfulness_reads_claims() -> None:
    reasoning, claims = parse_faithfulness(
        {
            "reasoning": " checked ",
            "claims": [
                {"claim": " A ", "supported": True},
                {"claim": "B", "supported": "false"},
            ],
        }
    )
    assert reasoning == "checked"
    assert claims == (Claim("A", True), Claim("B", False))


@pytest.mark.parametrize(
    ("data", "problem"),
    [
        ({"claims": [{"claim": "A", "supported": True}]}, "reasoning"),
        ({"reasoning": " ", "claims": [{"claim": "A", "supported": True}]}, "reasoning"),
        ({"reasoning": "r", "claims": []}, "non-empty list"),
        ({"reasoning": "r", "claims": "A"}, "non-empty list"),
        ({"reasoning": "r", "claims": ["A"]}, "object"),
        ({"reasoning": "r", "claims": [{"claim": "", "supported": True}]}, '"claim"'),
        ({"reasoning": "r", "claims": [{"claim": "A"}]}, '"supported"'),
        ({"reasoning": "r", "claims": [{"claim": "A", "supported": "yes"}]}, '"supported"'),
        ({"reasoning": "r", "claims": [{"claim": "A", "supported": 1}]}, '"supported"'),
    ],
)
def test_faithfulness_rejects_bad_replies(data: dict[str, object], problem: str) -> None:
    with pytest.raises(JudgeOutputError, match=problem):
        parse_faithfulness(data)


def test_supported_ratio() -> None:
    assert supported_ratio((Claim("a", True), Claim("b", False), Claim("c", True))) == 2 / 3
    assert supported_ratio((Claim("a", False),)) == 0.0
    with pytest.raises(ValueError, match="at least one claim"):
        supported_ratio(())


@pytest.mark.parametrize(("score", "expected"), [(1, 1), (3, 3), ("2", 2), (2.0, 2), (" 3 ", 3)])
def test_relevance_reads_scores(score: object, expected: int) -> None:
    assert parse_relevance({"reasoning": "r", "score": score}) == ("r", expected)


@pytest.mark.parametrize("score", [0, 4, 2.5, True, "high", None, "-1"])
def test_relevance_rejects_bad_scores(score: object) -> None:
    with pytest.raises(JudgeOutputError, match="1, 2 or 3"):
        parse_relevance({"reasoning": "r", "score": score})


@pytest.mark.parametrize(
    ("score", "expected"), [("pass", "pass"), ("PARTIAL", "partial"), (" Fail ", "fail")]
)
def test_correctness_reads_verdicts(score: str, expected: str) -> None:
    assert parse_correctness({"reasoning": "r", "score": score}) == ("r", expected)


@pytest.mark.parametrize("score", ["passed", "", None, 1, "ok"])
def test_correctness_rejects_bad_verdicts(score: object) -> None:
    with pytest.raises(JudgeOutputError, match="pass"):
        parse_correctness({"reasoning": "r", "score": score})
