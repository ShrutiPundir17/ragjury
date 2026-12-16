"""One `complete(prompt, model)` for every provider, with caching, rate limits and retries.

Models are named ``<provider>/<model>``, e.g. ``groq/llama-3.3-70b-versatile`` or
``gemini/gemini-2.5-flash``. A name without a known provider prefix goes to Ollama, so
``qwen2.5:7b-instruct`` runs locally with no key.

Each call goes through, in order:

1. the cache, for temperature-0 requests (a hit costs nothing and skips the rest);
2. the provider's token-bucket rate limiter, set to its free-tier limit;
3. the provider, retried with exponential backoff on rate limits, server errors and
   timeouts;
4. the cache again, to store a temperature-0 reply.

Providers are created on first use from environment variables, so keys are only needed
for the providers a run actually calls.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Mapping
from types import TracebackType
from typing import Self

from ragjury.exceptions import ConfigError, ProviderError
from ragjury.providers.base import Completion, CompletionRequest, Provider
from ragjury.providers.cache import LLMCache
from ragjury.providers.gemini import GeminiProvider
from ragjury.providers.ollama import DEFAULT_HOST, DEFAULT_NUM_CTX, OllamaProvider
from ragjury.providers.openai_compat import GROQ_BASE_URL, OpenAICompatibleProvider
from ragjury.providers.ratelimit import RateLimiter
from ragjury.providers.retry import RetryPolicy, call_with_retries

DEFAULT_PROVIDER = "ollama"
KNOWN_PROVIDERS = frozenset({"ollama", "groq", "gemini", "openai"})

DEFAULT_RATE_LIMITS: Mapping[str, float | None] = {
    # Requests per minute. Free tiers change often: check the provider's current limits.
    "ollama": None,  # local, unlimited
    "groq": 30.0,
    "gemini": 10.0,
    "openai": None,  # depends on the server
}


def parse_model(model: str) -> tuple[str, str]:
    """Split ``provider/model`` into its parts; unknown or missing prefixes mean Ollama.

    Raises:
        ConfigError: If the model name is empty.
    """
    prefix, separator, rest = model.strip().partition("/")
    if separator and prefix.lower() in KNOWN_PROVIDERS:
        provider, name = prefix.lower(), rest.strip()
    else:
        provider, name = DEFAULT_PROVIDER, model.strip()
    if not name:
        msg = f"model name is empty in {model!r}"
        raise ConfigError(msg)
    return provider, name


def _require(env: Mapping[str, str], key: str, provider: str, where: str) -> str:
    value = env.get(key, "").strip()
    if not value:
        msg = (
            f"{key} is not set, so the {provider} provider cannot be used. Get a free key at "
            f"{where} and put it in .env (see .env.example), or use a local Ollama model."
        )
        raise ProviderError(msg)
    return value


def provider_from_env(name: str, env: Mapping[str, str]) -> Provider:
    """Create a provider configured from environment variables.

    Reads ``OLLAMA_HOST`` and ``OLLAMA_NUM_CTX``; ``GROQ_API_KEY``; ``GEMINI_API_KEY``; and
    ``OPENAI_BASE_URL`` with optional ``OPENAI_API_KEY`` for any OpenAI-compatible server.

    Raises:
        ProviderError: If a needed variable is missing.
        ConfigError: If ``name`` is not a known provider.
    """
    if name == "ollama":
        host = env.get("OLLAMA_HOST", "").strip() or DEFAULT_HOST
        num_ctx = env.get("OLLAMA_NUM_CTX", "").strip()
        if num_ctx and not num_ctx.isdigit():
            msg = f"OLLAMA_NUM_CTX must be a whole number, got {num_ctx!r}"
            raise ConfigError(msg)
        return OllamaProvider(host, num_ctx=int(num_ctx) if num_ctx else DEFAULT_NUM_CTX)
    if name == "groq":
        key = _require(env, "GROQ_API_KEY", "groq", "https://console.groq.com/keys")
        return OpenAICompatibleProvider("groq", GROQ_BASE_URL, key)
    if name == "gemini":
        key = _require(env, "GEMINI_API_KEY", "gemini", "https://aistudio.google.com/apikey")
        return GeminiProvider(key)
    if name == "openai":
        base_url = env.get("OPENAI_BASE_URL", "").strip()
        if not base_url:
            msg = "OPENAI_BASE_URL is not set; point it at an OpenAI-compatible server"
            raise ProviderError(msg)
        return OpenAICompatibleProvider("openai", base_url, env.get("OPENAI_API_KEY", ""))
    msg = f"unknown provider {name!r}; known: {sorted(KNOWN_PROVIDERS)}"
    raise ConfigError(msg)


class LLMClient:
    """Routes completions to providers, with caching, rate limiting and retries.

    Args:
        providers: Ready-made providers by name; others are created from ``env`` on first
            use. Tests pass fakes here.
        cache: Completion cache for temperature-0 requests, or ``None`` for no cache.
        rate_limits: Requests per minute by provider name (``None`` for unlimited); merged
            over `DEFAULT_RATE_LIMITS`.
        retry: Retry policy for transient failures.
        env: Environment variables to read keys from; defaults to ``os.environ``.
        sleep: Sleep function for backoff and rate limiting, replaceable in tests.
    """

    def __init__(
        self,
        providers: Mapping[str, Provider] | None = None,
        *,
        cache: LLMCache | None = None,
        rate_limits: Mapping[str, float | None] | None = None,
        retry: RetryPolicy | None = None,
        env: Mapping[str, str] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._providers: dict[str, Provider] = dict(providers or {})
        self.cache = cache
        self.rate_limits = {**DEFAULT_RATE_LIMITS, **(rate_limits or {})}
        self.retry = retry or RetryPolicy()
        self._env = os.environ if env is None else env
        self._sleep = sleep
        self._limiters: dict[str, RateLimiter] = {}

    def complete(
        self,
        prompt: str,
        model: str,
        *,
        system: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        seed: int | None = None,
        json_mode: bool = False,
    ) -> Completion:
        """Generate a reply to ``prompt`` with ``model``.

        Args:
            prompt: The user message.
            model: ``<provider>/<model>``, or a bare Ollama model name.
            system: Optional system message.
            temperature: Sampling temperature; only temperature-0 calls are cached.
            max_tokens: Cap on generated tokens.
            seed: Sampling seed, where the provider supports one.
            json_mode: Ask for a single JSON object.

        Returns:
            The completion, with ``cached=True`` if it came from the cache.

        Raises:
            ProviderError: If the provider fails permanently or after all retries.
            ConfigError: If the model name is invalid.
        """
        provider_name, model_name = parse_model(model)
        request = CompletionRequest(
            prompt=prompt,
            model=model_name,
            system=system,
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
            json_mode=json_mode,
        )
        cacheable = self.cache is not None and temperature == 0
        key = request.cache_key(provider_name)
        if cacheable and self.cache is not None:
            hit = self.cache.get(key)
            if hit is not None:
                return hit

        provider = self.provider(provider_name)
        limiter = self._limiter(provider_name)

        def attempt() -> Completion:
            if limiter is not None:
                limiter.acquire()
            return provider.complete(request)

        completion = call_with_retries(attempt, self.retry, sleep=self._sleep)
        if cacheable and self.cache is not None:
            self.cache.put(key, completion)
        return completion

    def provider(self, name: str) -> Provider:
        """Return the provider called ``name``, creating it from the environment if needed."""
        if name not in self._providers:
            self._providers[name] = provider_from_env(name, self._env)
        return self._providers[name]

    def close(self) -> None:
        """Close every provider and the cache."""
        for provider in self._providers.values():
            provider.close()
        if self.cache is not None:
            self.cache.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def _limiter(self, provider: str) -> RateLimiter | None:
        limit = self.rate_limits.get(provider)
        if limit is None:
            return None
        if provider not in self._limiters:
            self._limiters[provider] = RateLimiter(limit, sleep=self._sleep)
        return self._limiters[provider]
