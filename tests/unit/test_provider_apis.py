"""Tests for the Ollama, OpenAI-compatible (Groq) and Gemini providers, over a mock transport."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from ragjury.exceptions import ProviderError
from ragjury.providers.base import CompletionRequest, TransientProviderError
from ragjury.providers.gemini import GeminiProvider
from ragjury.providers.ollama import OllamaProvider
from ragjury.providers.openai_compat import GROQ_BASE_URL, OpenAICompatibleProvider

Handler = Callable[[httpx.Request], httpx.Response]

FULL = CompletionRequest(
    prompt="What is CORS?",
    model="m",
    system="Be brief.",
    temperature=0.0,
    max_tokens=64,
    seed=42,
    json_mode=True,
)


class Recorder:
    """Mock transport that records requests and replies with a fixed response."""

    def __init__(self, response: httpx.Response | Exception) -> None:
        self.response = response
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if isinstance(self.response, Exception):
            raise self.response
        return self.response

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)

    @property
    def body(self) -> dict[str, Any]:
        result: dict[str, Any] = json.loads(self.requests[-1].content)
        return result


def ok(data: Any) -> httpx.Response:
    return httpx.Response(200, json=data)


OLLAMA_REPLY = {"message": {"content": "Cross-origin."}, "prompt_eval_count": 12, "eval_count": 3}
OPENAI_REPLY = {
    "choices": [{"message": {"content": "Cross-origin."}}],
    "usage": {"prompt_tokens": 12, "completion_tokens": 3},
}
GEMINI_REPLY = {
    "candidates": [{"content": {"parts": [{"text": "Cross-"}, {"text": "origin."}]}}],
    "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 3},
}


def make(
    kind: str, recorder: Recorder
) -> OllamaProvider | OpenAICompatibleProvider | GeminiProvider:
    if kind == "ollama":
        return OllamaProvider("http://ollama:11434/", transport=recorder.transport)
    if kind == "groq":
        return OpenAICompatibleProvider(
            "groq", GROQ_BASE_URL, "gsk_test", transport=recorder.transport
        )
    return GeminiProvider("gem_test", transport=recorder.transport)


REPLIES = {"ollama": OLLAMA_REPLY, "groq": OPENAI_REPLY, "gemini": GEMINI_REPLY}


class TestOllama:
    def test_request_shape(self) -> None:
        recorder = Recorder(ok(OLLAMA_REPLY))
        make("ollama", recorder).complete(FULL)
        assert str(recorder.requests[0].url) == "http://ollama:11434/api/chat"
        assert recorder.body == {
            "model": "m",
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "What is CORS?"},
            ],
            "stream": False,
            "options": {"temperature": 0.0, "num_ctx": 8192, "seed": 42, "num_predict": 64},
            "format": "json",
        }

    def test_minimal_request_has_no_optional_fields(self) -> None:
        recorder = Recorder(ok(OLLAMA_REPLY))
        make("ollama", recorder).complete(CompletionRequest(prompt="hi", model="m"))
        assert recorder.body["messages"] == [{"role": "user", "content": "hi"}]
        assert recorder.body["options"] == {"temperature": 0.0, "num_ctx": 8192}
        assert "format" not in recorder.body

    def test_missing_content(self) -> None:
        with pytest.raises(ProviderError, match="no message content"):
            make("ollama", Recorder(ok({"done": True}))).complete(FULL)

    def test_custom_context_window(self) -> None:
        recorder = Recorder(ok(OLLAMA_REPLY))
        OllamaProvider(num_ctx=16384, transport=recorder.transport).complete(FULL)
        assert recorder.body["options"]["num_ctx"] == 16384

    def test_rejects_bad_context_window(self) -> None:
        with pytest.raises(ValueError, match="num_ctx"):
            OllamaProvider(num_ctx=0)


class TestOpenAICompatible:
    def test_request_shape(self) -> None:
        recorder = Recorder(ok(OPENAI_REPLY))
        make("groq", recorder).complete(FULL)
        request = recorder.requests[0]
        assert str(request.url) == "https://api.groq.com/openai/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer gsk_test"
        assert recorder.body["response_format"] == {"type": "json_object"}
        assert (recorder.body["seed"], recorder.body["max_tokens"]) == (42, 64)
        assert recorder.body["messages"][0] == {"role": "system", "content": "Be brief."}

    def test_no_key_sends_no_auth_header(self) -> None:
        recorder = Recorder(ok(OPENAI_REPLY))
        provider = OpenAICompatibleProvider(
            "openai", "http://local/v1", transport=recorder.transport
        )
        provider.complete(CompletionRequest(prompt="hi", model="m"))
        assert "authorization" not in recorder.requests[0].headers

    @pytest.mark.parametrize(
        "data",
        [
            {"choices": []},
            {"choices": [{"message": {}}]},
            {"choices": [{"message": {"content": None}}]},
        ],
    )
    def test_malformed_replies(self, data: dict[str, Any]) -> None:
        with pytest.raises(ProviderError, match="groq"):
            make("groq", Recorder(ok(data))).complete(FULL)


class TestGemini:
    def test_request_shape_and_key_in_header_only(self) -> None:
        recorder = Recorder(ok(GEMINI_REPLY))
        make("gemini", recorder).complete(FULL)
        request = recorder.requests[0]
        assert str(request.url) == (
            "https://generativelanguage.googleapis.com/v1beta/models/m:generateContent"
        )
        assert request.headers["x-goog-api-key"] == "gem_test"
        assert "gem_test" not in str(request.url)
        assert recorder.body == {
            "contents": [{"role": "user", "parts": [{"text": "What is CORS?"}]}],
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": 64,
                "seed": 42,
                "responseMimeType": "application/json",
            },
            "systemInstruction": {"parts": [{"text": "Be brief."}]},
        }

    def test_blocked_prompt(self) -> None:
        recorder = Recorder(ok({"promptFeedback": {"blockReason": "SAFETY"}}))
        with pytest.raises(ProviderError, match="SAFETY"):
            make("gemini", recorder).complete(FULL)

    def test_reply_without_text(self) -> None:
        data = {"candidates": [{"content": {"parts": []}, "finishReason": "MAX_TOKENS"}]}
        with pytest.raises(ProviderError, match="MAX_TOKENS"):
            make("gemini", Recorder(ok(data))).complete(FULL)


@pytest.mark.parametrize("kind", ["ollama", "groq", "gemini"])
class TestCommonBehaviour:
    def test_parses_text_and_usage(self, kind: str) -> None:
        completion = make(kind, Recorder(ok(REPLIES[kind]))).complete(FULL)
        assert completion.text == "Cross-origin."
        assert (completion.prompt_tokens, completion.completion_tokens) == (12, 3)
        assert completion.provider == kind
        assert completion.model == "m"
        assert completion.latency_ms >= 0
        assert completion.cached is False

    @pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
    def test_retryable_status_is_transient(self, kind: str, status: int) -> None:
        recorder = Recorder(httpx.Response(status, text="busy"))
        with pytest.raises(TransientProviderError, match=f"HTTP {status}"):
            make(kind, recorder).complete(FULL)

    @pytest.mark.parametrize("status", [400, 401, 403, 404])
    def test_client_errors_are_permanent(self, kind: str, status: int) -> None:
        with pytest.raises(ProviderError) as info:
            make(kind, Recorder(httpx.Response(status, text="nope"))).complete(FULL)
        assert not isinstance(info.value, TransientProviderError)

    def test_a_model_loop_is_not_retried(self, kind: str) -> None:
        text = '{"error":"prediction aborted, token repeat limit reached"}'
        with pytest.raises(ProviderError, match="token repeat limit") as info:
            make(kind, Recorder(httpx.Response(500, text=text))).complete(FULL)
        assert not isinstance(info.value, TransientProviderError)

    def test_retry_after_header(self, kind: str) -> None:
        response = httpx.Response(429, headers={"retry-after": "7"}, text="slow down")
        with pytest.raises(TransientProviderError) as info:
            make(kind, Recorder(response)).complete(FULL)
        assert info.value.retry_after == 7.0

    def test_retry_after_as_a_date_is_ignored(self, kind: str) -> None:
        response = httpx.Response(
            429, headers={"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"}, text="slow"
        )
        with pytest.raises(TransientProviderError) as info:
            make(kind, Recorder(response)).complete(FULL)
        assert info.value.retry_after is None

    @pytest.mark.parametrize("error", [httpx.ConnectError("refused"), httpx.ReadTimeout("slow")])
    def test_network_failures_are_transient(self, kind: str, error: Exception) -> None:
        with pytest.raises(TransientProviderError):
            make(kind, Recorder(error)).complete(FULL)

    def test_non_json_reply(self, kind: str) -> None:
        with pytest.raises(ProviderError, match="not JSON"):
            make(kind, Recorder(httpx.Response(200, text="<html>"))).complete(FULL)

    def test_json_that_is_not_an_object(self, kind: str) -> None:
        with pytest.raises(ProviderError, match="JSON object"):
            make(kind, Recorder(ok([1, 2]))).complete(FULL)

    def test_close(self, kind: str) -> None:
        make(kind, Recorder(ok(REPLIES[kind]))).close()
