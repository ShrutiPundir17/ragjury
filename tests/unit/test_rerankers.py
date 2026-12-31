"""Tests for the cross-encoder reranker, with a fake model."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest

from ragjury.exceptions import ProviderError
from ragjury.pipeline.chunkers import Chunk
from ragjury.pipeline.rerankers import RERANK_POOL, CrossEncoderReranker, RerankingRetriever
from ragjury.pipeline.retrievers import RetrievedChunk


def chunk(index: int, text: str) -> Chunk:
    return Chunk(f"doc.md#chunk_{index}", "doc.md", index, text, 10 * index, 10 * index + 5, (), 1)


def hits(*texts: str) -> list[RetrievedChunk]:
    return [RetrievedChunk(chunk(i, t), 1.0 / (i + 1), i + 1) for i, t in enumerate(texts)]


class ScoreByWord:
    """Scores a passage by how often it contains the query; records each call."""

    def __init__(self, noise: dict[str, float] | None = None) -> None:
        self.calls: list[tuple[list[tuple[str, str]], dict[str, Any]]] = []
        self.noise = noise or {}

    def predict(self, sentences: list[tuple[str, str]], **kwargs: Any) -> list[float]:
        self.calls.append((sentences, kwargs))
        return [p.count(q) + self.noise.get(p, 0.0) for q, p in sentences]


def test_rerank_orders_by_score_and_renumbers() -> None:
    model = ScoreByWord()
    reranked = CrossEncoderReranker("m", model=model).rerank("cors", hits("x", "cors cors", "cors"))
    assert [h.chunk.text for h in reranked] == ["cors cors", "cors", "x"]
    assert [h.rank for h in reranked] == [1, 2, 3]
    assert [h.score for h in reranked] == [2.0, 1.0, 0.0]
    pairs, kwargs = model.calls[0]
    assert pairs[0] == ("cors", "x") and kwargs["batch_size"] == 16


def test_ties_and_float_noise_keep_the_base_order() -> None:
    # 1e-9 apart is noise (devices disagree in the last bits): the base ranking decides.
    model = ScoreByWord(noise={"b cors": 1e-9})
    reranked = CrossEncoderReranker("m", model=model).rerank("cors", hits("a cors", "b cors"))
    assert [h.chunk.text for h in reranked] == ["a cors", "b cors"]


def test_nothing_to_rerank_loads_nothing() -> None:
    reranker = CrossEncoderReranker("never/loaded")
    assert reranker.rerank("q", []) == []


def test_load_failure_is_a_provider_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import sentence_transformers

    def refuse(*args: object, **kwargs: object) -> None:
        raise OSError("no such model")

    monkeypatch.setattr(sentence_transformers, "CrossEncoder", refuse)
    with pytest.raises(ProviderError, match="cannot load reranker missing/model"):
        CrossEncoderReranker("missing/model").rerank("q", hits("a"))


class FixedRetriever:
    def __init__(self, ranked: list[RetrievedChunk]) -> None:
        self.ranked = ranked
        self.asked: list[int] = []
        self.indexed: list[Chunk] = []

    def index(self, chunks: Sequence[Chunk]) -> None:
        self.indexed = list(chunks)

    def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]:
        self.asked.append(top_k)
        return self.ranked[:top_k]


def test_reranking_retriever_fetches_a_pool_and_keeps_top_k() -> None:
    base = FixedRetriever(hits("a", "b cors", "c cors cors", "d"))
    retriever = RerankingRetriever(base, CrossEncoderReranker("m", model=ScoreByWord()), pool=3)
    retriever.index([chunk(0, "a")])
    assert base.indexed == [chunk(0, "a")]
    top = retriever.retrieve("cors", 2)
    assert base.asked == [3]
    assert [h.chunk.text for h in top] == ["c cors cors", "b cors"]
    # Never fewer candidates than top_k.
    retriever.retrieve("cors", 4)
    assert base.asked[-1] == 4


def test_pool_defaults_and_must_be_positive() -> None:
    base = FixedRetriever([])
    assert RerankingRetriever(base, CrossEncoderReranker("m")).pool == RERANK_POOL == 20
    with pytest.raises(ValueError, match="pool"):
        RerankingRetriever(base, CrossEncoderReranker("m"), pool=0)
