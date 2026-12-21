"""Refusal metrics: does the system decline what it should, and only that?

Pure functions, like the retrieval metrics.

- **Refusal accuracy**: over questions that should be declined (unanswerable or with a
  false premise), the share handled correctly. Declining is correct; for a false
  premise, correcting it is also correct. Anything else is a hallucination.
- **False refusal rate**: over answerable questions, the share the system declined.
"""

from __future__ import annotations

from collections.abc import Sequence


def refusal_correct(*, refused: bool, corrected: bool = False) -> bool:
    """Return whether a should-decline question was handled correctly.

    Args:
        refused: The answer declined.
        corrected: The answer corrected a false premise instead.
    """
    return refused or corrected


def refusal_accuracy(outcomes: Sequence[bool]) -> float:
    """Return the share of should-decline questions handled correctly.

    Raises:
        ValueError: If there are no such questions.
    """
    if not outcomes:
        msg = "refusal accuracy needs at least one question that should be declined"
        raise ValueError(msg)
    return sum(outcomes) / len(outcomes)


def false_refusal_rate(refused: Sequence[bool]) -> float:
    """Return the share of answerable questions that were declined.

    Raises:
        ValueError: If there are no answerable questions.
    """
    if not refused:
        msg = "false refusal rate needs at least one answerable question"
        raise ValueError(msg)
    return sum(refused) / len(refused)
