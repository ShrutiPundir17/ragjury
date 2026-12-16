"""Ollama: local models through its HTTP API. No key, no cost."""

from __future__ import annotations

import time
from typing import Any

import httpx

from ragjury.exceptions import ProviderError
from ragjury.providers.base import Completion, CompletionRequest, post_json

DEFAULT_HOST = "http://localhost:11434"
DEFAULT_NUM_CTX = 8192
"""Context window requested from Ollama. Its own default (2,048-4,096 tokens) silently
truncates long RAG prompts, e.g. five 512-token chunks plus instructions."""


class OllamaProvider:
    """Calls ``POST /api/chat`` on an Ollama server.

    Args:
        host: Server URL, e.g. ``http://localhost:11434``.
        num_ctx: Context window in tokens; prompts longer than this are truncated by Ollama.
        timeout: Seconds to wait; generous, because the first call loads the model.
        transport: Optional httpx transport, used by tests.
    """

    name = "ollama"

    def __init__(
        self,
        host: str = DEFAULT_HOST,
        *,
        num_ctx: int = DEFAULT_NUM_CTX,
        timeout: float = 300.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if num_ctx < 1:
            msg = f"num_ctx must be positive, got {num_ctx}"
            raise ValueError(msg)
        self.host = host.rstrip("/")
        self.num_ctx = num_ctx
        self._client = httpx.Client(timeout=timeout, transport=transport)

    def complete(self, request: CompletionRequest) -> Completion:
        """Send one chat request with streaming off."""
        messages = []
        if request.system:
            messages.append({"role": "system", "content": request.system})
        messages.append({"role": "user", "content": request.prompt})
        options: dict[str, Any] = {"temperature": request.temperature, "num_ctx": self.num_ctx}
        if request.seed is not None:
            options["seed"] = request.seed
        if request.max_tokens is not None:
            options["num_predict"] = request.max_tokens
        payload: dict[str, Any] = {
            "model": request.model,
            "messages": messages,
            "stream": False,
            "options": options,
        }
        if request.json_mode:
            payload["format"] = "json"

        started = time.perf_counter()
        data = post_json(self._client, f"{self.host}/api/chat", payload, provider=self.name)
        latency_ms = (time.perf_counter() - started) * 1000
        message = data.get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            msg = f"ollama: no message content in response: {str(data)[:200]}"
            raise ProviderError(msg)
        return Completion(
            text=message["content"],
            provider=self.name,
            model=request.model,
            prompt_tokens=int(data.get("prompt_eval_count") or 0),
            completion_tokens=int(data.get("eval_count") or 0),
            latency_ms=latency_ms,
        )

    def close(self) -> None:
        """Close the HTTP client."""
        self._client.close()
