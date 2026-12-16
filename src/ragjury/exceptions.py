"""Exceptions raised by RAGJury.

Every error RAGJury raises on purpose derives from `RAGJuryError`, so callers can catch
them all in one place.
"""


class RAGJuryError(Exception):
    """Base class for every error RAGJury raises on purpose."""


class ConfigError(RAGJuryError):
    """A config file is missing, malformed or fails validation."""


class ProviderError(RAGJuryError):
    """An LLM or embedding provider failed after all retries."""


class JudgeError(RAGJuryError):
    """The LLM judge returned output that could not be parsed after all retries.

    A judge error is recorded as such and is never scored as 0.
    """


class CorpusError(RAGJuryError):
    """A corpus folder or document cannot be read or parsed."""


class RetrievalError(RAGJuryError):
    """A retriever was queried before indexing, or its index failed."""


class DatasetError(RAGJuryError):
    """A golden set or label file fails validation."""


class GateError(RAGJuryError):
    """The quality gate could not run, for example because no baseline exists."""
