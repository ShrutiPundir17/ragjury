"""Google Gemini through the Generative Language REST API (free tier available)."""

from __future__ import annotations

import time
from typing import Any

import httpx

from ragjury.exceptions import ProviderError
from ragjury.providers.base import Completion, CompletionRequest, post_json

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"


class GeminiProvider:
    """Calls ``POST {base_url}/models/{model}:generateContent``.

    Args:
        api_key: Gemini API key, sent in the ``x-goog-api-key`` header (never in the URL,
            so it stays out of logs).
        base_url: API root.
        timeout: Seconds to wait for a reply.
        transport: Optional httpx transport, used by tests.
    """

    name = "gemini"

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = GEMINI_BASE_URL,
        timeout: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._headers = {"x-goog-api-key": api_key}
        self._client = httpx.Client(timeout=timeout, transport=transport)

    def complete(self, request: CompletionRequest) -> Completion:
        """Send one generateContent request."""
        config: dict[str, Any] = {"temperature": request.temperature}
        if request.max_tokens is not None:
            config["maxOutputTokens"] = request.max_tokens
        if request.seed is not None:
            config["seed"] = request.seed
        if request.json_mode:
            config["responseMimeType"] = "application/json"
        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": request.prompt}]}],
            "generationConfig": config,
        }
        if request.system:
            payload["systemInstruction"] = {"parts": [{"text": request.system}]}

        started = time.perf_counter()
        data = post_json(
            self._client,
            f"{self.base_url}/models/{request.model}:generateContent",
            payload,
            provider=self.name,
            headers=self._headers,
        )
        latency_ms = (time.perf_counter() - started) * 1000
        usage = data.get("usageMetadata") or {}
        return Completion(
            text=_text(data),
            provider=self.name,
            model=request.model,
            prompt_tokens=int(usage.get("promptTokenCount") or 0),
            completion_tokens=int(usage.get("candidatesTokenCount") or 0),
            latency_ms=latency_ms,
        )

    def close(self) -> None:
        """Close the HTTP client."""
        self._client.close()


def _text(data: dict[str, Any]) -> str:
    """Join the text parts of the first candidate, or explain why there are none."""
    candidates = data.get("candidates") or []
    if not candidates:
        reason = (data.get("promptFeedback") or {}).get("blockReason", "no candidates")
        msg = f"gemini: no reply ({reason})"
        raise ProviderError(msg)
    candidate = candidates[0]
    parts = (candidate.get("content") or {}).get("parts") or []
    texts = [part["text"] for part in parts if isinstance(part.get("text"), str)]
    if not texts:
        msg = f"gemini: reply has no text (finishReason={candidate.get('finishReason')})"
        raise ProviderError(msg)
    return "".join(texts)
