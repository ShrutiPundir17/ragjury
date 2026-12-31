"""Re-order retrieved chunks with a cross-encoder, which reads the query and chunk together.

A bi-encoder (the embedder) scores the query and each chunk separately, so it is fast enough
to search the whole corpus but misses fine detail. A cross-encoder reads each (query, chunk)
pair jointly and is more accurate, but too slow for every chunk. So `RerankingRetriever`
asks its base retriever for `RERANK_POOL` candidates, rescores them with the cross-encoder
and keeps the best ``top_k``.

Scores are rounded before sorting and ties keep the base retriever's order, so float noise
between devices (CPU, Apple GPU) cannot reorder near-equal chunks.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

from ragjury.exceptions import ProviderError
from ragjury.pipeline.chunkers import Chunk
from ragjury.pipeline.retrievers import RetrievedChunk, Retriever

RERANK_POOL = 20
"""Candidates the base retriever returns for the reranker to re-order."""

_SCORE_DIGITS = 6


class CrossEncoderModel(Protocol):
    """The part of `sentence_transformers.CrossEncoder` the reranker uses."""

    def predict(self, sentences: list[tuple[str, str]], **kwargs: Any) -> Any:
        """Score each (query, passage) pair; higher means more relevant."""
        ...


class CrossEncoderReranker:
    """Scores (query, chunk) pairs with a sentence-transformers cross-encoder.

    Args:
        model_name: Hugging Face model id or local path, e.g. ``BAAI/bge-reranker-base``.
        batch_size: Pairs scored per forward pass.
        device: ``cpu``, ``cuda`` or ``mps``; ``None`` lets sentence-transformers choose.
        model: An already loaded model, e.g. a fake in tests; loaded on first use otherwise.
    """

    def __init__(
        self,
        model_name: str,
        *,
        batch_size: int = 16,
        device: str | None = None,
        model: CrossEncoderModel | None = None,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device
        self._model = model

    def rerank(self, query: str, hits: Sequence[RetrievedChunk]) -> list[RetrievedChunk]:
        """Return ``hits`` re-ordered by cross-encoder score, best first, ranked from 1.

        Raises:
            ProviderError: If the model cannot be loaded.
        """
        if not hits:
            return []
        scores = self._load().predict(
            [(query, hit.chunk.text) for hit in hits],
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        scored = [
            (round(float(score), _SCORE_DIGITS), hit.rank, hit.chunk)
            for score, hit in zip(scores, hits, strict=True)
        ]
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [_hit(chunk, score, rank) for rank, (score, _, chunk) in enumerate(scored, 1)]

    def _load(self) -> CrossEncoderModel:
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder

                self._model = CrossEncoder(self.model_name, device=self.device)
            except Exception as exc:  # download, file and config errors all end up here
                msg = f"cannot load reranker {self.model_name}: {exc}"
                raise ProviderError(msg) from exc
        return self._model


def _hit(chunk: Chunk, score: float, rank: int) -> RetrievedChunk:
    return RetrievedChunk(chunk=chunk, score=score, rank=rank)


class RerankingRetriever:
    """A retriever whose top candidates are re-ordered by a reranker.

    Args:
        base: The retriever that finds candidates.
        reranker: Re-orders them.
        pool: Candidates fetched from ``base``; at least ``top_k`` are always fetched.
    """

    def __init__(
        self, base: Retriever, reranker: CrossEncoderReranker, pool: int = RERANK_POOL
    ) -> None:
        if pool < 1:
            msg = f"pool must be at least 1, got {pool}"
            raise ValueError(msg)
        self.base = base
        self.reranker = reranker
        self.pool = pool

    def index(self, chunks: Sequence[Chunk]) -> None:
        """Index the chunks in the base retriever."""
        self.base.index(chunks)

    def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]:
        """Fetch ``max(pool, top_k)`` candidates, rerank them and keep the best ``top_k``."""
        candidates = self.base.retrieve(query, max(self.pool, top_k))
        return self.reranker.rerank(query, candidates)[:top_k]
