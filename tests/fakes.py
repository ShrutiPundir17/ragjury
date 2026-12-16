"""Fakes that stand in for models in unit tests, so tests stay offline and fast."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np

from ragjury.pipeline.embedders import Vectors
from ragjury.providers.base import Completion, CompletionRequest

FAKE_DIMENSION = 8


def fake_vector(text: str) -> Vectors:
    """Return a deterministic unit vector derived from the text's hash."""
    digest = hashlib.sha256(text.encode("utf-8")).digest()[:FAKE_DIMENSION]
    vector = np.frombuffer(digest, dtype=np.uint8).astype(np.float32) + 1.0
    return (vector / np.linalg.norm(vector)).reshape(1, FAKE_DIMENSION)


class FakeEncoder:
    """A `PrefixedEncoder` that hashes text instead of running a model.

    It records every batch it encodes, so tests can check what reached the "model".
    """

    def __init__(
        self,
        model_name: str = "fake/model",
        query_prefix: str = "q: ",
        document_prefix: str = "d: ",
    ) -> None:
        self._model_name = model_name
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix
        self.calls: list[list[str]] = []

    @property
    def model_name(self) -> str:
        return self._model_name

    def encode(self, texts: Sequence[str]) -> Vectors:
        self.calls.append(list(texts))
        if not texts:
            return np.empty((0, FAKE_DIMENSION), dtype=np.float32)
        return np.concatenate([fake_vector(text) for text in texts])

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        return self.encode([self.document_prefix + text for text in texts])

    def embed_queries(self, texts: Sequence[str]) -> Vectors:
        return self.encode([self.query_prefix + text for text in texts])

    @property
    def encoded(self) -> list[str]:
        """Every text encoded so far, in order."""
        return [text for call in self.calls for text in call]


class FakeProvider:
    """A `Provider` that replies from a script and records every request.

    Each entry of ``script`` is either reply text or an exception to raise; once the
    script runs out, it echoes the prompt.
    """

    def __init__(self, name: str = "ollama", script: Sequence[str | Exception] = ()) -> None:
        self.name = name
        self.script = list(script)
        self.requests: list[CompletionRequest] = []
        self.closed = False

    def complete(self, request: CompletionRequest) -> Completion:
        self.requests.append(request)
        reply = self.script.pop(0) if self.script else f"echo: {request.prompt}"
        if isinstance(reply, Exception):
            raise reply
        return Completion(
            text=reply,
            provider=self.name,
            model=request.model,
            prompt_tokens=len(request.prompt.split()),
            completion_tokens=len(reply.split()),
            latency_ms=12.5,
        )

    def close(self) -> None:
        self.closed = True
