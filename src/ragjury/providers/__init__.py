"""LLM providers (Ollama, Groq, Gemini, OpenAI-compatible) with caching and rate limits.

Use `LLMClient.complete(prompt, model)`; see `ragjury.providers.client` for model naming.
"""

from ragjury.providers.base import Completion, CompletionRequest, Provider, TransientProviderError
from ragjury.providers.cache import LLMCache
from ragjury.providers.client import LLMClient, parse_model
from ragjury.providers.ratelimit import RateLimiter
from ragjury.providers.retry import RetryPolicy

__all__ = [
    "Completion",
    "CompletionRequest",
    "LLMCache",
    "LLMClient",
    "Provider",
    "RateLimiter",
    "RetryPolicy",
    "TransientProviderError",
    "parse_model",
]
