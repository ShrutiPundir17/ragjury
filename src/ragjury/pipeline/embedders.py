"""Turn text into vectors, with an on-disk cache so unchanged chunks are never re-embedded.

`SentenceTransformerEmbedder` wraps a sentence-transformers model and encodes in batches.
`CachedEmbedder` wraps any `Embedder` and stores each vector in an `EmbeddingCache`, a
SQLite file keyed by (model, SHA-256 of the exact text embedded). Re-running a pipeline, or
sweeping settings that do not change the chunks, then costs no model calls.

Vectors are float32 and L2-normalized, so the dot product of two vectors is their cosine
similarity.

Some models expect an instruction before queries or documents (bge: "Represent this
sentence for searching relevant passages: "; e5: "query: "; nomic: "search_query: ").
`default_prefixes` knows the common ones; the prefix is part of the cached text, so a
changed prefix never returns a stale vector.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import numpy.typing as npt

from ragjury.exceptions import ProviderError

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

    from ragjury.config import PipelineConfig

Vectors = npt.NDArray[np.float32]
"""A 2-D float32 array with one L2-normalized row per text."""

DEFAULT_BATCH_SIZE = 32

FALLBACK_MAX_LENGTH = 512
"""Input limit assumed when a tokenizer does not state a usable one."""

_UNSET_MAX_LENGTH = 1_000_000
"""Tokenizers without a limit report a huge sentinel such as 1e30; above this means unset."""

_PREFIXES: tuple[tuple[str, str, str], ...] = (
    # (model id prefix, query prefix, document prefix), matched case-insensitively.
    ("baai/bge-", "Represent this sentence for searching relevant passages: ", ""),
    ("intfloat/e5-", "query: ", "passage: "),
    ("intfloat/multilingual-e5-", "query: ", "passage: "),
    ("nomic-ai/nomic-embed-text", "search_query: ", "search_document: "),
)


def _saved_prefixes(folder: Path) -> tuple[str, str] | None:
    """The ``query`` and ``document`` prompts a local model folder stores, if any.

    Fine-tuned models are saved with the prefixes they were trained with (see
    `ragjury.training.trainers`), because a local path does not match `_PREFIXES`.
    """
    path = folder / "config_sentence_transformers.json"
    if not path.is_file():
        return None
    try:
        prompts = json.loads(path.read_text(encoding="utf-8")).get("prompts") or {}
    except (OSError, ValueError, AttributeError):
        return None
    if not isinstance(prompts, dict) or not {"query", "document"} & prompts.keys():
        return None
    return str(prompts.get("query", "")), str(prompts.get("document", ""))


def default_prefixes(model_name: str) -> tuple[str, str]:
    """Return the (query, document) instruction prefixes a model expects.

    Args:
        model_name: Hugging Face model id or local path.

    Returns:
        The two prefixes; empty strings for models that need none.
    """
    saved = _saved_prefixes(Path(model_name))
    if saved is not None:
        return saved
    lowered = model_name.lower()
    for model_prefix, query_prefix, document_prefix in _PREFIXES:
        if lowered.startswith(model_prefix):
            return query_prefix, document_prefix
    return "", ""


class Embedder(Protocol):
    """Encodes texts as L2-normalized float32 vectors."""

    @property
    def model_name(self) -> str:
        """Identifier of the model; part of every cache key."""
        ...

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        """Embed passages to index, returning one row per text in order."""
        ...

    def embed_queries(self, texts: Sequence[str]) -> Vectors:
        """Embed search queries, returning one row per text in order."""
        ...


class PrefixedEncoder(Embedder, Protocol):
    """An embedder that also encodes raw text and exposes its instruction prefixes."""

    query_prefix: str
    document_prefix: str

    def encode(self, texts: Sequence[str]) -> Vectors:
        """Embed texts exactly as given, with no prefix added."""
        ...


class SentenceTransformerEmbedder:
    """A sentence-transformers model, loaded on first use and encoded in batches.

    Args:
        model_name: Hugging Face model id or local path, e.g. ``BAAI/bge-small-en-v1.5``.
        batch_size: Texts encoded per forward pass.
        device: ``cpu``, ``cuda`` or ``mps``; ``None`` lets sentence-transformers choose.
        query_prefix: Instruction put before queries; ``None`` uses `default_prefixes`.
        document_prefix: Instruction put before documents; ``None`` uses `default_prefixes`.
    """

    def __init__(
        self,
        model_name: str,
        *,
        batch_size: int = DEFAULT_BATCH_SIZE,
        device: str | None = None,
        query_prefix: str | None = None,
        document_prefix: str | None = None,
    ) -> None:
        if batch_size <= 0:
            msg = f"batch_size must be positive, got {batch_size}"
            raise ValueError(msg)
        default_query, default_document = default_prefixes(model_name)
        self._model_name = model_name
        self.batch_size = batch_size
        self.device = device
        self.query_prefix = default_query if query_prefix is None else query_prefix
        self.document_prefix = default_document if document_prefix is None else document_prefix
        self._model: SentenceTransformer | None = None
        # One forward pass at a time: Hugging Face fast tokenizers raise "Already borrowed"
        # when one instance is used from several threads, as the runner's workers do.
        self._lock = threading.Lock()

    @property
    def model_name(self) -> str:
        """The model id or path this embedder loads."""
        return self._model_name

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        """Embed passages, with the document prefix applied."""
        return self.encode([self.document_prefix + text for text in texts])

    def embed_queries(self, texts: Sequence[str]) -> Vectors:
        """Embed queries, with the query prefix applied."""
        return self.encode([self.query_prefix + text for text in texts])

    def encode(self, texts: Sequence[str]) -> Vectors:
        """Embed texts exactly as given, in batches of ``batch_size``.

        Raises:
            ProviderError: If the model cannot be loaded or fails to encode.
        """
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        with self._lock:
            model = self._load()
            try:
                vectors = model.encode(
                    list(texts),
                    batch_size=self.batch_size,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )
            except Exception as exc:  # the model can fail in many library-specific ways
                msg = f"embedding model {self.model_name} failed to encode: {exc}"
                raise ProviderError(msg) from exc
        return np.asarray(vectors, dtype=np.float32)

    def _load(self) -> SentenceTransformer:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self.model_name, device=self.device)
            except Exception as exc:  # download, file and config errors all end up here
                msg = f"cannot load embedding model {self.model_name}: {exc}"
                raise ProviderError(msg) from exc
        return self._model


class HFTokenizer(Protocol):
    """The parts of a Hugging Face fast tokenizer that `ModelTokenizer` uses."""

    model_max_length: int

    def __call__(self, text: str, **kwargs: Any) -> Any:
        """Tokenize ``text``."""
        ...

    def num_special_tokens_to_add(self, pair: bool = False) -> int:
        """Return how many special tokens (e.g. [CLS], [SEP]) the model adds to one input."""
        ...


class ModelTokenizer:
    """Counts tokens exactly as an embedding model's own tokenizer does.

    Chunkers size chunks with it, so a chunk of ``window`` tokens fits the model's input
    once the special tokens and the document prefix are added: nothing is cut off silently.

    Args:
        model_name: Hugging Face model id; its tokenizer is loaded on first use.
        document_prefix: Instruction put before documents; ``None`` uses `default_prefixes`.
        tokenizer: An already loaded tokenizer, e.g. a fake in tests.
    """

    def __init__(
        self,
        model_name: str,
        *,
        document_prefix: str | None = None,
        tokenizer: HFTokenizer | None = None,
    ) -> None:
        self.model_name = model_name
        self.document_prefix = (
            default_prefixes(model_name)[1] if document_prefix is None else document_prefix
        )
        self._tokenizer = tokenizer

    def token_spans(self, text: str) -> list[tuple[int, int]]:
        """Return the character span of every model token in ``text``.

        Raises:
            ProviderError: If the tokenizer cannot be loaded.
        """
        encoding = self._load()(
            text, add_special_tokens=False, return_offsets_mapping=True, verbose=False
        )
        return [(int(start), int(end)) for start, end in encoding["offset_mapping"] if end > start]

    @property
    def window(self) -> int:
        """Content tokens one document can hold: the input limit minus specials and prefix.

        Raises:
            ProviderError: If the tokenizer cannot be loaded.
        """
        tokenizer = self._load()
        limit = tokenizer.model_max_length
        if not 0 < limit < _UNSET_MAX_LENGTH:
            limit = FALLBACK_MAX_LENGTH
        prefix = len(self.token_spans(self.document_prefix)) if self.document_prefix else 0
        return int(limit) - tokenizer.num_special_tokens_to_add(pair=False) - prefix

    def _load(self) -> HFTokenizer:
        if self._tokenizer is None:
            try:
                from transformers import AutoTokenizer

                # The local copy first: a plain load asks the Hugging Face Hub for updates
                # every time, which takes about a second. Download only when it is missing.
                try:
                    self._tokenizer = AutoTokenizer.from_pretrained(
                        self.model_name, local_files_only=True
                    )
                except OSError:
                    self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            except Exception as exc:  # download, file and config errors all end up here
                msg = f"cannot load the tokenizer of {self.model_name}: {exc}"
                raise ProviderError(msg) from exc
        return self._tokenizer


class EmbeddingCache:
    """Vectors stored in SQLite, keyed by (model, SHA-256 of the embedded text).

    Safe to share between threads: one connection, used under a lock.

    Args:
        path: SQLite file; created with its folder if missing.
    """

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._lock = threading.Lock()
        self._connection = sqlite3.connect(path, check_same_thread=False)
        self._connection.execute(
            "CREATE TABLE IF NOT EXISTS embeddings ("
            " model TEXT NOT NULL,"
            " text_hash TEXT NOT NULL,"
            " dimension INTEGER NOT NULL,"
            " vector BLOB NOT NULL,"
            " PRIMARY KEY (model, text_hash))"
        )
        self._connection.commit()

    @staticmethod
    def text_hash(text: str) -> str:
        """Return the SHA-256 hex digest of ``text``, the cache key for one text."""
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def get_many(self, model: str, hashes: Sequence[str]) -> dict[str, Vectors]:
        """Return the cached vectors among ``hashes``, as 1-row arrays keyed by hash."""
        found: dict[str, Vectors] = {}
        unique = list(dict.fromkeys(hashes))
        rows: list[tuple[str, int, bytes]] = []
        with self._lock:
            for offset in range(0, len(unique), 500):  # stay under SQLite's variable limit
                batch = unique[offset : offset + 500]
                placeholders = ",".join("?" * len(batch))
                rows += self._connection.execute(
                    "SELECT text_hash, dimension, vector FROM embeddings"
                    f" WHERE model = ? AND text_hash IN ({placeholders})",
                    [model, *batch],
                ).fetchall()
        for text_hash, dimension, blob in rows:
            vector = np.frombuffer(blob, dtype=np.float32)
            if vector.size == dimension:
                found[text_hash] = vector.reshape(1, dimension)
        return found

    def put_many(self, model: str, hashes: Sequence[str], vectors: Vectors) -> None:
        """Store one vector per hash, replacing any earlier vector."""
        if len(hashes) != len(vectors):
            msg = f"{len(hashes)} hashes but {len(vectors)} vectors"
            raise ValueError(msg)
        rows = [
            (model, text_hash, int(vector.shape[0]), vector.astype(np.float32).tobytes())
            for text_hash, vector in zip(hashes, vectors, strict=True)
        ]
        with self._lock, self._connection:
            self._connection.executemany(
                "INSERT OR REPLACE INTO embeddings VALUES (?, ?, ?, ?)", rows
            )

    def count(self, model: str | None = None) -> int:
        """Return the number of cached vectors, for one model or all."""
        with self._lock:
            if model is None:
                row = self._connection.execute("SELECT COUNT(*) FROM embeddings").fetchone()
            else:
                row = self._connection.execute(
                    "SELECT COUNT(*) FROM embeddings WHERE model = ?", (model,)
                ).fetchone()
        return int(row[0])

    def close(self) -> None:
        """Close the database connection."""
        with self._lock:
            self._connection.close()


class CachedEmbedder:
    """Wraps an embedder so each distinct text is embedded at most once per model.

    Texts are looked up by (model, SHA-256 of the prefixed text). Only misses reach the
    wrapped embedder, each distinct text once, and their vectors are stored before being
    returned in the caller's order.

    Args:
        embedder: The embedder to call on cache misses.
        cache: Where vectors are stored.
    """

    def __init__(self, embedder: PrefixedEncoder, cache: EmbeddingCache) -> None:
        self.embedder = embedder
        self.cache = cache
        self.hits = 0
        self.misses = 0
        self._counts = threading.Lock()

    @property
    def model_name(self) -> str:
        """The wrapped embedder's model name."""
        return self.embedder.model_name

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        """Embed passages, using the cache."""
        return self._embed([self.embedder.document_prefix + text for text in texts])

    def embed_queries(self, texts: Sequence[str]) -> Vectors:
        """Embed queries, using the cache."""
        return self._embed([self.embedder.query_prefix + text for text in texts])

    def _embed(self, texts: Sequence[str]) -> Vectors:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        hashes = [EmbeddingCache.text_hash(text) for text in texts]
        found = self.cache.get_many(self.model_name, hashes)
        missing = {h: t for h, t in zip(hashes, texts, strict=True) if h not in found}
        with self._counts:
            self.hits += sum(1 for h in hashes if h in found)
            self.misses += len(missing)
        if missing:
            new = self.embedder.encode(list(missing.values()))
            self.cache.put_many(self.model_name, list(missing), new)
            for row, text_hash in enumerate(missing):
                found[text_hash] = new[row : row + 1]
        return np.concatenate([found[h] for h in hashes]).astype(np.float32, copy=False)


def make_embedder(
    config: PipelineConfig,
    *,
    cache_path: Path | None = None,
    device: str | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> Embedder:
    """Build the embedder a pipeline config names, cached on disk if ``cache_path`` is set.

    Args:
        config: Pipeline config; uses ``embedder``.
        cache_path: SQLite file for the embedding cache, or ``None`` for no cache.
        device: Torch device; ``None`` lets sentence-transformers choose.
        batch_size: Texts encoded per forward pass.

    Returns:
        The embedder.
    """
    embedder = SentenceTransformerEmbedder(config.embedder, batch_size=batch_size, device=device)
    if cache_path is None:
        return embedder
    return CachedEmbedder(embedder, EmbeddingCache(cache_path))
