"""Types shared by every LLM provider: the request, the completion and the interface."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, Protocol

import httpx

from ragjury.exceptions import ProviderError


@dataclass(frozen=True, slots=True)
class CompletionRequest:
    """One call to a chat model.

    Attributes:
        prompt: The user message.
        model: Model name as the provider knows it, without the provider prefix.
        system: Optional system message.
        temperature: Sampling temperature; 0 makes repeated calls cacheable.
        max_tokens: Cap on generated tokens, or ``None`` for the provider default.
        seed: Sampling seed, for providers that support one.
        json_mode: Ask the provider to return a single JSON object.
    """

    prompt: str
    model: str
    system: str | None = None
    temperature: float = 0.0
    max_tokens: int | None = None
    seed: int | None = None
    json_mode: bool = False

    def cache_key(self, provider: str) -> str:
        """Return the SHA-256 of this request and the provider, as sorted JSON."""
        payload = {"provider": provider, **asdict(self)}
        text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class Completion:
    """A model's reply and what it cost.

    Attributes:
        text: The generated text.
        provider: Provider name, e.g. ``ollama``.
        model: Model name without the provider prefix.
        prompt_tokens: Tokens in the input, as the provider counted them (0 if unknown).
        completion_tokens: Tokens generated (0 if unknown).
        latency_ms: Wall time of the successful call that produced ``text``. A cached
            completion keeps the original call's latency.
        cached: Whether this came from the cache instead of the provider.
    """

    text: str
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    cached: bool = False

    def to_json(self) -> str:
        """Serialize for the cache."""
        return json.dumps(asdict(self), sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> Completion:
        """Deserialize from the cache."""
        data = json.loads(text)
        return cls(**data)


class Provider(Protocol):
    """A chat-model API.

    Implementations raise `TransientProviderError` for retryable failures and
    `ProviderError` for permanent ones; they do not retry themselves.
    """

    @property
    def name(self) -> str:
        """Provider name, used as the model prefix, e.g. ``groq``."""
        ...

    def complete(self, request: CompletionRequest) -> Completion:
        """Send one request and return the reply."""
        ...

    def close(self) -> None:
        """Release network resources."""
        ...


class TransientProviderError(ProviderError):
    """A failure worth retrying: rate limiting, a server error, a timeout or a lost connection.

    Attributes:
        retry_after: Seconds the provider asked us to wait, if it said.
    """

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})

PERMANENT_ERRORS = ("token repeat limit reached",)
"""Error texts that a retry cannot fix, even with a retryable status. Ollama reports a model
stuck repeating itself as HTTP 500, but at temperature 0 the retry repeats it exactly."""


def post_json(
    client: httpx.Client,
    url: str,
    payload: Mapping[str, Any],
    *,
    provider: str,
    headers: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """POST JSON and return the decoded JSON object, classifying failures.

    Raises:
        TransientProviderError: On a timeout, connection error or retryable status.
        ProviderError: On any other error status or a non-JSON response.
    """
    try:
        response = client.post(url, json=payload, headers=dict(headers or {}))
    except httpx.TimeoutException as exc:
        msg = f"{provider}: request timed out"
        raise TransientProviderError(msg) from exc
    except httpx.TransportError as exc:
        msg = f"{provider}: connection failed: {exc}"
        raise TransientProviderError(msg) from exc
    if response.status_code >= 400:
        detail = response.text[:500]
        msg = f"{provider}: HTTP {response.status_code}: {detail}"
        permanent = any(marker in detail for marker in PERMANENT_ERRORS)
        if response.status_code in RETRYABLE_STATUS and not permanent:
            raise TransientProviderError(msg, _retry_after(response))
        raise ProviderError(msg)
    try:
        data = response.json()
    except ValueError as exc:
        msg = f"{provider}: response is not JSON: {response.text[:200]}"
        raise ProviderError(msg) from exc
    if not isinstance(data, dict):
        msg = f"{provider}: expected a JSON object, got {type(data).__name__}"
        raise ProviderError(msg)
    return data


def _retry_after(response: httpx.Response) -> float | None:
    value = response.headers.get("retry-after")
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None  # an HTTP date; fall back to our own backoff
