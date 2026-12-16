"""Any OpenAI-compatible chat API, such as Groq's free tier or a self-hosted server."""

from __future__ import annotations

import time
from typing import Any

import httpx

from ragjury.exceptions import ProviderError
from ragjury.providers.base import Completion, CompletionRequest, post_json

GROQ_BASE_URL = "https://api.groq.com/openai/v1"


class OpenAICompatibleProvider:
    """Calls ``POST {base_url}/chat/completions`` with a bearer key.

    Args:
        name: Provider name and model prefix, e.g. ``groq``.
        base_url: API root ending before ``/chat/completions``.
        api_key: Bearer key; empty for servers that need none.
        timeout: Seconds to wait for a reply.
        transport: Optional httpx transport, used by tests.
    """

    def __init__(
        self,
        name: str,
        base_url: str,
        api_key: str = "",
        *,
        timeout: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.name = name
        self.base_url = base_url.rstrip("/")
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.Client(timeout=timeout, transport=transport)

    def complete(self, request: CompletionRequest) -> Completion:
        """Send one chat completion request."""
        messages = []
        if request.system:
            messages.append({"role": "system", "content": request.system})
        messages.append({"role": "user", "content": request.prompt})
        payload: dict[str, Any] = {
            "model": request.model,
            "messages": messages,
            "temperature": request.temperature,
        }
        if request.seed is not None:
            payload["seed"] = request.seed
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens
        if request.json_mode:
            payload["response_format"] = {"type": "json_object"}

        started = time.perf_counter()
        data = post_json(
            self._client,
            f"{self.base_url}/chat/completions",
            payload,
            provider=self.name,
            headers=self._headers,
        )
        latency_ms = (time.perf_counter() - started) * 1000
        try:
            text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            msg = f"{self.name}: no message content in response: {str(data)[:200]}"
            raise ProviderError(msg) from exc
        if not isinstance(text, str):
            msg = f"{self.name}: message content is {type(text).__name__}, not text"
            raise ProviderError(msg)
        usage = data.get("usage") or {}
        return Completion(
            text=text,
            provider=self.name,
            model=request.model,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            latency_ms=latency_ms,
        )

    def close(self) -> None:
        """Close the HTTP client."""
        self._client.close()
