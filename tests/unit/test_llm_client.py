"""Tests for LLMClient, the cache, the rate limiter and retries. No network is used."""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from ragjury.exceptions import ConfigError, ProviderError
from ragjury.providers.base import Completion, CompletionRequest, TransientProviderError
from ragjury.providers.cache import LLMCache
from ragjury.providers.client import LLMClient, parse_model, provider_from_env
from ragjury.providers.gemini import GeminiProvider
from ragjury.providers.ollama import OllamaProvider
from ragjury.providers.openai_compat import OpenAICompatibleProvider
from ragjury.providers.ratelimit import RateLimiter
from ragjury.providers.retry import RetryPolicy, call_with_retries
from tests.fakes import FakeProvider

NO_JITTER = RetryPolicy(max_attempts=4, base_delay=1.0, max_delay=10.0, jitter=0.0)


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def client_with(
    provider: FakeProvider, *, cache: LLMCache | None = None, sleeps: list[float] | None = None
) -> LLMClient:
    recorded = sleeps if sleeps is not None else []
    return LLMClient(
        {provider.name: provider},
        cache=cache,
        retry=NO_JITTER,
        env={},
        sleep=recorded.append,
    )


class TestParseModel:
    @pytest.mark.parametrize(
        ("model", "expected"),
        [
            ("qwen2.5:7b-instruct", ("ollama", "qwen2.5:7b-instruct")),
            ("ollama/llama3.1:8b", ("ollama", "llama3.1:8b")),
            ("groq/llama-3.3-70b-versatile", ("groq", "llama-3.3-70b-versatile")),
            ("Gemini/gemini-2.5-flash", ("gemini", "gemini-2.5-flash")),
            ("openai/my-model", ("openai", "my-model")),
            ("hf.co/user/model:Q4", ("ollama", "hf.co/user/model:Q4")),
            (" groq/m ", ("groq", "m")),
        ],
    )
    def test_routes_by_prefix(self, model: str, expected: tuple[str, str]) -> None:
        assert parse_model(model) == expected

    @pytest.mark.parametrize("model", ["", "  ", "groq/", "gemini/  "])
    def test_empty_names(self, model: str) -> None:
        with pytest.raises(ConfigError, match="empty"):
            parse_model(model)


class TestProviderFromEnv:
    def test_ollama_needs_no_key(self) -> None:
        provider = provider_from_env("ollama", {})
        assert isinstance(provider, OllamaProvider)
        assert provider.host == "http://localhost:11434"
        assert provider_from_env("ollama", {"OLLAMA_HOST": "http://gpu:1"}).host == "http://gpu:1"  # type: ignore[attr-defined]

    def test_ollama_context_window_from_env(self) -> None:
        provider = provider_from_env("ollama", {"OLLAMA_NUM_CTX": "16384"})
        assert isinstance(provider, OllamaProvider)
        assert provider.num_ctx == 16384
        with pytest.raises(ConfigError, match="OLLAMA_NUM_CTX"):
            provider_from_env("ollama", {"OLLAMA_NUM_CTX": "big"})

    def test_keyed_providers(self) -> None:
        groq = provider_from_env("groq", {"GROQ_API_KEY": "k"})
        assert isinstance(groq, OpenAICompatibleProvider)
        assert groq.name == "groq"
        assert isinstance(provider_from_env("gemini", {"GEMINI_API_KEY": "k"}), GeminiProvider)
        openai = provider_from_env("openai", {"OPENAI_BASE_URL": "http://x/v1"})
        assert isinstance(openai, OpenAICompatibleProvider)

    @pytest.mark.parametrize(
        ("name", "variable"),
        [("groq", "GROQ_API_KEY"), ("gemini", "GEMINI_API_KEY"), ("openai", "OPENAI_BASE_URL")],
    )
    def test_missing_settings_explain_themselves(self, name: str, variable: str) -> None:
        with pytest.raises(ProviderError, match=variable):
            provider_from_env(name, {variable: "  "})

    def test_unknown_provider(self) -> None:
        with pytest.raises(ConfigError, match="unknown provider"):
            provider_from_env("anthropic", {})

    def test_client_reports_missing_key_on_first_use(self) -> None:
        client = LLMClient(env={})
        with pytest.raises(ProviderError, match="GROQ_API_KEY is not set"):
            client.complete("hi", "groq/llama-3.3-70b-versatile")


class TestLLMClient:
    def test_routes_and_builds_the_request(self) -> None:
        fake = FakeProvider("groq", ["Paris."])
        completion = client_with(fake).complete(
            "Capital of France?", "groq/llama", system="Short.", max_tokens=5, seed=1
        )
        assert completion.text == "Paris."
        assert fake.requests == [
            CompletionRequest(
                prompt="Capital of France?", model="llama", system="Short.", max_tokens=5, seed=1
            )
        ]

    def test_bare_model_goes_to_ollama(self) -> None:
        fake = FakeProvider("ollama")
        client_with(fake).complete("hi", "qwen2.5:7b-instruct")
        assert fake.requests[0].model == "qwen2.5:7b-instruct"

    def test_temperature_zero_is_cached(self) -> None:
        fake = FakeProvider("ollama", ["first", "second"])
        client = client_with(fake, cache=LLMCache(":memory:"))
        first = client.complete("q", "m")
        again = client.complete("q", "m")
        assert (first.text, again.text) == ("first", "first")
        assert (first.cached, again.cached) == (False, True)
        assert again.latency_ms == first.latency_ms
        assert len(fake.requests) == 1

    def test_sampling_is_never_cached(self) -> None:
        fake = FakeProvider("ollama", ["a", "b"])
        client = client_with(fake, cache=LLMCache(":memory:"))
        texts = [client.complete("q", "m", temperature=0.7).text for _ in range(2)]
        assert texts == ["a", "b"]
        assert client.cache is not None
        assert len(client.cache) == 0

    @pytest.mark.parametrize(
        "change",
        [
            {"system": "other"},
            {"max_tokens": 9},
            {"seed": 3},
            {"json_mode": True},
        ],
    )
    def test_any_request_change_misses_the_cache(self, change: dict[str, object]) -> None:
        fake = FakeProvider("ollama")
        client = client_with(fake, cache=LLMCache(":memory:"))
        client.complete("q", "m")
        client.complete("q", "m", **change)  # type: ignore[arg-type]
        assert len(fake.requests) == 2

    def test_cache_is_keyed_by_provider_and_model(self) -> None:
        ollama, groq = FakeProvider("ollama"), FakeProvider("groq")
        client = LLMClient(
            {"ollama": ollama, "groq": groq},
            cache=LLMCache(":memory:"),
            env={},
            sleep=lambda s: None,
        )
        client.complete("q", "m")
        client.complete("q", "groq/m")
        client.complete("q", "other")
        assert (len(ollama.requests), len(groq.requests)) == (2, 1)

    def test_cache_survives_restarts(self, tmp_path: Path) -> None:
        path = tmp_path / "cache" / "llm.sqlite"
        with client_with(FakeProvider("ollama", ["saved"]), cache=LLMCache(path)) as client:
            client.complete("q", "m")
        later = FakeProvider("ollama")
        with client_with(later, cache=LLMCache(path)) as client:
            assert client.complete("q", "m").text == "saved"
        assert later.requests == []

    def test_retries_transient_failures_with_backoff(self) -> None:
        sleeps: list[float] = []
        fake = FakeProvider(
            "ollama", [TransientProviderError("503"), TransientProviderError("503"), "ok"]
        )
        assert client_with(fake, sleeps=sleeps).complete("q", "m").text == "ok"
        assert sleeps == [1.0, 2.0]

    def test_honours_retry_after(self) -> None:
        sleeps: list[float] = []
        fake = FakeProvider("ollama", [TransientProviderError("429", retry_after=7), "ok"])
        client_with(fake, sleeps=sleeps).complete("q", "m")
        assert sleeps == [7.0]

    def test_gives_up_after_max_attempts(self) -> None:
        fake = FakeProvider("ollama", [TransientProviderError("503 busy")] * 4)
        with pytest.raises(ProviderError, match="gave up after 4 attempts") as info:
            client_with(fake).complete("q", "m")
        assert not isinstance(info.value, TransientProviderError)
        assert len(fake.requests) == 4

    def test_permanent_errors_are_not_retried(self) -> None:
        fake = FakeProvider("ollama", [ProviderError("401 bad key"), "never"])
        with pytest.raises(ProviderError, match="401"):
            client_with(fake).complete("q", "m")
        assert len(fake.requests) == 1

    def test_failures_are_not_cached(self) -> None:
        fake = FakeProvider("ollama", [ProviderError("boom"), "ok"])
        client = client_with(fake, cache=LLMCache(":memory:"))
        with pytest.raises(ProviderError):
            client.complete("q", "m")
        assert client.complete("q", "m").text == "ok"

    def test_rate_limit_applies_to_every_attempt(self) -> None:
        sleeps: list[float] = []
        fake = FakeProvider("groq")
        client = LLMClient(
            {"groq": fake}, rate_limits={"groq": 60.0}, retry=NO_JITTER, env={}, sleep=sleeps.append
        )
        for _ in range(3):
            client.complete("q", "groq/m", temperature=0.5)
        assert len(sleeps) == 2  # the first call uses the full bucket; the next two wait
        assert all(wait > 0 for wait in sleeps)

    def test_unlimited_provider_never_waits(self) -> None:
        sleeps: list[float] = []
        client = client_with(FakeProvider("ollama"), sleeps=sleeps)
        for _ in range(5):
            client.complete("q", "m", temperature=0.5)
        assert sleeps == []

    def test_close_closes_providers(self) -> None:
        fake = FakeProvider("ollama")
        with client_with(fake):
            pass
        assert fake.closed


class TestRateLimiter:
    def test_spaces_calls_at_the_sustained_rate(self) -> None:
        clock = FakeClock()
        limiter = RateLimiter(30, clock=clock, sleep=clock.sleep)
        waits = [limiter.acquire() for _ in range(4)]
        assert waits == pytest.approx([0.0, 2.0, 2.0, 2.0])

    def test_burst_then_steady(self) -> None:
        clock = FakeClock()
        limiter = RateLimiter(60, burst=3, clock=clock, sleep=clock.sleep)
        waits = [limiter.acquire() for _ in range(5)]
        assert waits == pytest.approx([0.0, 0.0, 0.0, 1.0, 1.0])

    def test_refills_while_idle(self) -> None:
        clock = FakeClock()
        limiter = RateLimiter(60, burst=2, clock=clock, sleep=clock.sleep)
        limiter.acquire()
        limiter.acquire()
        clock.now += 10
        assert [limiter.acquire(), limiter.acquire()] == [0.0, 0.0]

    def test_never_exceeds_the_rate(self) -> None:
        clock = FakeClock()
        limiter = RateLimiter(10, burst=2, clock=clock, sleep=clock.sleep)
        start = clock.now
        for _ in range(22):
            limiter.acquire()
        # 2 from the burst, then 20 at 10 a minute: at least 120 seconds.
        assert clock.now - start == pytest.approx(120.0)

    @pytest.mark.parametrize(("rpm", "burst"), [(0, 1), (-5, 1), (10, 0)])
    def test_rejects_bad_settings(self, rpm: float, burst: int) -> None:
        with pytest.raises(ValueError, match="requests_per_minute"):
            RateLimiter(rpm, burst)


class TestRetryPolicy:
    def test_exponential_and_capped(self) -> None:
        rng = random.Random(0)
        assert [NO_JITTER.delay(n, None, rng) for n in range(1, 6)] == [1, 2, 4, 8, 10]

    def test_retry_after_raises_but_never_exceeds_the_cap(self) -> None:
        rng = random.Random(0)
        assert NO_JITTER.delay(1, 5.0, rng) == 5.0
        assert NO_JITTER.delay(1, 500.0, rng) == 10.0

    def test_jitter_stays_within_its_fraction(self) -> None:
        policy = RetryPolicy(base_delay=2.0, jitter=0.25)
        rng = random.Random(1)
        delays = [policy.delay(1, None, rng) for _ in range(200)]
        assert all(2.0 <= delay <= 2.5 for delay in delays)

    def test_zero_attempts_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="max_attempts"):
            call_with_retries(lambda: 1, RetryPolicy(max_attempts=0))


class TestCompletionSerialization:
    def test_round_trip(self) -> None:
        completion = Completion("t", "groq", "m", 1, 2, 3.5)
        assert Completion.from_json(completion.to_json()) == completion

    def test_cache_key_depends_on_provider(self) -> None:
        request = CompletionRequest(prompt="p", model="m")
        assert request.cache_key("groq") != request.cache_key("ollama")
        assert request.cache_key("groq") == CompletionRequest(prompt="p", model="m").cache_key(
            "groq"
        )
