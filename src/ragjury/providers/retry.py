"""Retry transient provider failures with exponential backoff and jitter."""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

from ragjury.exceptions import ProviderError
from ragjury.providers.base import TransientProviderError

logger = logging.getLogger(__name__)

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """How often and how long to retry.

    Attributes:
        max_attempts: Total tries, including the first.
        base_delay: Delay before the second try, in seconds; doubles after each failure.
        max_delay: Upper bound on any single delay, including a server's Retry-After.
        jitter: Fraction of each delay added at random, so parallel clients spread out.
    """

    max_attempts: int = 5
    base_delay: float = 1.0
    max_delay: float = 60.0
    jitter: float = 0.25

    def delay(self, attempt: int, retry_after: float | None, rng: random.Random) -> float:
        """Return the wait before try ``attempt + 1``, after ``attempt`` failures."""
        backoff = self.base_delay * 2.0 ** (attempt - 1)
        if retry_after is not None:
            backoff = max(backoff, retry_after)
        backoff = min(backoff, self.max_delay)
        return backoff * (1 + self.jitter * rng.random())


def call_with_retries(
    call: Callable[[], T],
    policy: RetryPolicy,
    *,
    sleep: Callable[[float], None] = time.sleep,
    rng: random.Random | None = None,
) -> T:
    """Run ``call``, retrying `TransientProviderError` up to ``policy.max_attempts`` times.

    Raises:
        ProviderError: The last transient error once tries run out (with the attempt count
            in its message), or any permanent error at once.
    """
    rng = rng or random.Random()
    for attempt in range(1, policy.max_attempts + 1):
        try:
            return call()
        except TransientProviderError as exc:
            if attempt == policy.max_attempts:
                msg = f"{exc} (gave up after {attempt} attempts)"
                raise ProviderError(msg) from exc
            wait = policy.delay(attempt, exc.retry_after, rng)
            logger.warning("%s; retrying in %.1fs (attempt %d)", exc, wait, attempt)
            sleep(wait)
    msg = "max_attempts must be at least 1"
    raise ValueError(msg)
