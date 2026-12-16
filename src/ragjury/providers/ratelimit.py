"""A thread-safe token-bucket rate limiter, set to a provider's free-tier limits."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable


class RateLimiter:
    """Allows ``requests_per_minute`` calls a minute, with bursts up to ``burst``.

    The bucket starts full and refills continuously. `acquire` blocks until a token is
    free, so callers never exceed the limit however fast they loop.

    Args:
        requests_per_minute: Sustained rate.
        burst: Bucket size, i.e. calls allowed back to back; defaults to 1, which spaces
            calls evenly and is safest against per-second limits.
        clock: Monotonic time source, replaceable in tests.
        sleep: Sleep function, replaceable in tests.
    """

    def __init__(
        self,
        requests_per_minute: float,
        burst: int = 1,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if requests_per_minute <= 0 or burst < 1:
            msg = f"need requests_per_minute > 0 and burst >= 1, got {requests_per_minute}, {burst}"
            raise ValueError(msg)
        self.rate = requests_per_minute / 60.0
        self.burst = burst
        self._clock = clock
        self._sleep = sleep
        self._tokens = float(burst)
        self._updated = clock()
        self._lock = threading.Lock()

    def acquire(self) -> float:
        """Take one token, waiting if none is free.

        Returns:
            Seconds spent waiting.
        """
        with self._lock:
            now = self._clock()
            self._tokens = min(self.burst, self._tokens + (now - self._updated) * self.rate)
            self._updated = now
            wait = 0.0 if self._tokens >= 1 else (1 - self._tokens) / self.rate
            # Reserve the token now, so concurrent callers queue behind this one.
            self._tokens -= 1
        if wait > 0:
            self._sleep(wait)
        return wait
