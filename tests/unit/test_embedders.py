"""Tests for ragjury.pipeline.embedders. No real model is loaded here."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ragjury.config import PipelineConfig
from ragjury.exceptions import ProviderError
from ragjury.pipeline.embedders import (
    CachedEmbedder,
    EmbeddingCache,
    ModelTokenizer,
    SentenceTransformerEmbedder,
    default_prefixes,
    make_embedder,
)
from tests.fakes import FAKE_DIMENSION, FakeEncoder, FakeHFTokenizer, fake_vector

BGE_QUERY = "Represent this sentence for searching relevant passages: "


@pytest.fixture
def cache(tmp_path: Path) -> Iterator[EmbeddingCache]:
    store = EmbeddingCache(tmp_path / "cache" / "embeddings.sqlite")
    yield store
    store.close()


class FakeModel:
    """Stands in for sentence_transformers.SentenceTransformer."""

    def __init__(self) -> None:
        self.kwargs: dict[str, Any] = {}
        self.texts: list[str] = []

    def encode(self, texts: Sequence[str], **kwargs: Any) -> Any:
        self.texts, self.kwargs = list(texts), kwargs
        return np.concatenate([fake_vector(text) for text in texts]).astype(np.float64)


def with_fake_model(embedder: SentenceTransformerEmbedder) -> FakeModel:
    model = FakeModel()
    embedder._model = model  # type: ignore[assignment]
    return model


class TestDefaultPrefixes:
    @pytest.mark.parametrize(
        ("model", "expected"),
        [
            ("BAAI/bge-small-en-v1.5", (BGE_QUERY, "")),
            ("baai/BGE-base-en-v1.5", (BGE_QUERY, "")),
            ("intfloat/e5-small-v2", ("query: ", "passage: ")),
            ("nomic-ai/nomic-embed-text-v1.5", ("search_query: ", "search_document: ")),
            ("sentence-transformers/all-MiniLM-L6-v2", ("", "")),
            ("./models/my-finetuned", ("", "")),
        ],
    )
    def test_known_models(self, model: str, expected: tuple[str, str]) -> None:
        assert default_prefixes(model) == expected


class TestSentenceTransformerEmbedder:
    def test_applies_prefixes_and_encodes_in_batches(self) -> None:
        embedder = SentenceTransformerEmbedder("BAAI/bge-small-en-v1.5", batch_size=4)
        model = with_fake_model(embedder)
        embedder.embed_queries(["how to add cors?"])
        assert model.texts == [BGE_QUERY + "how to add cors?"]
        assert model.kwargs["batch_size"] == 4
        assert model.kwargs["normalize_embeddings"] is True
        embedder.embed_documents(["chunk text"])
        assert model.texts == ["chunk text"]

    def test_returns_float32_rows_in_order(self) -> None:
        embedder = SentenceTransformerEmbedder("m", query_prefix="", document_prefix="")
        with_fake_model(embedder)
        vectors = embedder.embed_documents(["a", "b", "c"])
        assert vectors.dtype == np.float32
        assert vectors.shape == (3, FAKE_DIMENSION)
        np.testing.assert_allclose(vectors[1], fake_vector("b")[0], rtol=1e-6)

    def test_explicit_prefixes_override_defaults(self) -> None:
        embedder = SentenceTransformerEmbedder(
            "BAAI/bge-small-en-v1.5", query_prefix="", document_prefix="doc: "
        )
        model = with_fake_model(embedder)
        embedder.embed_queries(["q"])
        assert model.texts == ["q"]
        embedder.embed_documents(["d"])
        assert model.texts == ["doc: d"]

    def test_empty_input_loads_nothing(self) -> None:
        embedder = SentenceTransformerEmbedder("never/loaded")
        assert embedder.embed_documents([]).shape[0] == 0
        assert embedder._model is None

    def test_load_failure_is_a_provider_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import sentence_transformers

        def refuse(*args: Any, **kwargs: Any) -> None:
            raise OSError("no such model")

        monkeypatch.setattr(sentence_transformers, "SentenceTransformer", refuse)
        with pytest.raises(ProviderError, match="cannot load embedding model missing/model"):
            SentenceTransformerEmbedder("missing/model").embed_documents(["x"])

    def test_encode_failure_is_a_provider_error(self) -> None:
        embedder = SentenceTransformerEmbedder("m")
        model = with_fake_model(embedder)

        def broken(texts: Sequence[str], **kwargs: Any) -> Any:
            raise RuntimeError("out of memory")

        model.encode = broken  # type: ignore[method-assign]
        with pytest.raises(ProviderError, match="failed to encode"):
            embedder.embed_documents(["x"])

    def test_rejects_bad_batch_size(self) -> None:
        with pytest.raises(ValueError, match="batch_size"):
            SentenceTransformerEmbedder("m", batch_size=0)


class TestEmbeddingCache:
    def test_round_trip(self, cache: EmbeddingCache) -> None:
        vectors = np.concatenate([fake_vector("a"), fake_vector("b")])
        cache.put_many("m", ["ha", "hb"], vectors)
        found = cache.get_many("m", ["ha", "hb", "missing"])
        assert set(found) == {"ha", "hb"}
        np.testing.assert_array_equal(found["hb"], fake_vector("b"))

    def test_keyed_by_model(self, cache: EmbeddingCache) -> None:
        cache.put_many("model-a", ["h"], fake_vector("x"))
        assert cache.get_many("model-b", ["h"]) == {}
        assert (cache.count("model-a"), cache.count("model-b"), cache.count()) == (1, 0, 1)

    def test_persists_across_connections(self, tmp_path: Path) -> None:
        path = tmp_path / "e.sqlite"
        first = EmbeddingCache(path)
        first.put_many("m", ["h"], fake_vector("x"))
        first.close()
        second = EmbeddingCache(path)
        assert set(second.get_many("m", ["h"])) == {"h"}
        second.close()

    def test_many_keys_in_one_lookup(self, cache: EmbeddingCache) -> None:
        hashes = [f"h{i}" for i in range(1200)]
        cache.put_many("m", hashes, np.ones((1200, 4), dtype=np.float32))
        assert len(cache.get_many("m", hashes)) == 1200

    def test_length_mismatch(self, cache: EmbeddingCache) -> None:
        with pytest.raises(ValueError, match="2 hashes but 1 vectors"):
            cache.put_many("m", ["a", "b"], fake_vector("x"))

    def test_text_hash_is_sha256(self) -> None:
        assert EmbeddingCache.text_hash("") == (
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        )


class TestCachedEmbedder:
    def test_second_call_hits_the_cache(self, cache: EmbeddingCache) -> None:
        encoder = FakeEncoder()
        cached = CachedEmbedder(encoder, cache)
        first = cached.embed_documents(["a", "b"])
        second = cached.embed_documents(["a", "b"])
        np.testing.assert_array_equal(first, second)
        assert encoder.encoded == ["d: a", "d: b"]
        assert (cached.hits, cached.misses) == (2, 2)

    def test_only_misses_reach_the_model_in_order(self, cache: EmbeddingCache) -> None:
        encoder = FakeEncoder()
        cached = CachedEmbedder(encoder, cache)
        cached.embed_documents(["b"])
        vectors = cached.embed_documents(["a", "b", "c", "a"])
        assert encoder.calls == [["d: b"], ["d: a", "d: c"]]
        expected = np.concatenate([fake_vector(f"d: {t}") for t in ["a", "b", "c", "a"]])
        np.testing.assert_array_equal(vectors, expected)

    def test_matches_the_uncached_embedder(self, cache: EmbeddingCache) -> None:
        texts = ["x", "y", "z"]
        cached = CachedEmbedder(FakeEncoder(), cache)
        np.testing.assert_array_equal(
            cached.embed_queries(texts), FakeEncoder().embed_queries(texts)
        )

    def test_queries_and_documents_are_cached_separately(self, cache: EmbeddingCache) -> None:
        encoder = FakeEncoder()
        cached = CachedEmbedder(encoder, cache)
        cached.embed_queries(["same"])
        cached.embed_documents(["same"])
        assert encoder.encoded == ["q: same", "d: same"]

    def test_cache_is_shared_on_disk(self, tmp_path: Path) -> None:
        path = tmp_path / "e.sqlite"
        CachedEmbedder(FakeEncoder(), EmbeddingCache(path)).embed_documents(["a"])
        later = FakeEncoder()
        CachedEmbedder(later, EmbeddingCache(path)).embed_documents(["a"])
        assert later.calls == []

    def test_different_model_does_not_reuse_vectors(self, cache: EmbeddingCache) -> None:
        CachedEmbedder(FakeEncoder("model-a"), cache).embed_documents(["a"])
        other = FakeEncoder("model-b")
        CachedEmbedder(other, cache).embed_documents(["a"])
        assert other.encoded == ["d: a"]

    def test_empty_input(self, cache: EmbeddingCache) -> None:
        encoder = FakeEncoder()
        assert CachedEmbedder(encoder, cache).embed_documents([]).shape[0] == 0
        assert encoder.calls == []


class TestMakeEmbedder:
    def test_without_cache(self) -> None:
        embedder = make_embedder(PipelineConfig(), batch_size=8)
        assert isinstance(embedder, SentenceTransformerEmbedder)
        assert embedder.model_name == "BAAI/bge-small-en-v1.5"
        assert embedder.batch_size == 8

    def test_with_cache(self, tmp_path: Path) -> None:
        embedder = make_embedder(PipelineConfig(), cache_path=tmp_path / "e.sqlite")
        assert isinstance(embedder, CachedEmbedder)
        assert embedder.model_name == "BAAI/bge-small-en-v1.5"
        embedder.cache.close()


class TestModelTokenizer:
    def test_spans_come_from_the_tokenizer_offsets(self) -> None:
        tokenizer = ModelTokenizer("BAAI/bge-small-en-v1.5", tokenizer=FakeHFTokenizer())
        assert tokenizer.token_spans("Add CORS, now.") == [
            (0, 3),
            (4, 8),
            (8, 9),
            (10, 13),
            (13, 14),
        ]

    def test_asks_for_offsets_without_special_tokens_or_length_warnings(self) -> None:
        fake = FakeHFTokenizer()
        ModelTokenizer("m", tokenizer=fake).token_spans("x")
        assert fake.calls == [
            {"add_special_tokens": False, "return_offsets_mapping": True, "verbose": False}
        ]

    def test_empty_spans_are_dropped(self) -> None:
        class Zeros(FakeHFTokenizer):
            def __call__(self, text: str, **kwargs: Any) -> dict[str, list[tuple[int, int]]]:
                return {"offset_mapping": [(0, 0), (0, 2), (2, 2)]}

        assert ModelTokenizer("m", tokenizer=Zeros()).token_spans("ab") == [(0, 2)]

    def test_window_leaves_room_for_special_tokens(self) -> None:
        tokenizer = ModelTokenizer("BAAI/bge-small-en-v1.5", tokenizer=FakeHFTokenizer())
        assert tokenizer.window == 510

    def test_window_leaves_room_for_the_document_prefix(self) -> None:
        # e5 puts "passage: " (2 fake tokens: "passage" and ":") before every document.
        tokenizer = ModelTokenizer("intfloat/e5-small-v2", tokenizer=FakeHFTokenizer())
        assert tokenizer.document_prefix == "passage: "
        assert tokenizer.window == 508

    @pytest.mark.parametrize("unset", [0, -1, int(1e30)])
    def test_window_falls_back_when_the_limit_is_unset(self, unset: int) -> None:
        tokenizer = ModelTokenizer("m", tokenizer=FakeHFTokenizer(model_max_length=unset))
        assert tokenizer.window == 510

    @pytest.mark.real_tokenizer_loader
    def test_load_failure_is_a_provider_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import transformers

        def refuse(*args: Any, **kwargs: Any) -> None:
            raise OSError("no such model")

        monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", refuse)
        with pytest.raises(ProviderError, match="cannot load the tokenizer of missing/model"):
            ModelTokenizer("missing/model").token_spans("x")

    @pytest.mark.real_tokenizer_loader
    @pytest.mark.parametrize("cached", [True, False])
    def test_load_prefers_the_local_copy(
        self, monkeypatch: pytest.MonkeyPatch, cached: bool
    ) -> None:
        import transformers

        calls: list[dict[str, Any]] = []

        def load(name: str, **kwargs: Any) -> FakeHFTokenizer:
            calls.append(kwargs)
            if kwargs.get("local_files_only") and not cached:
                raise OSError("not in the local cache")
            return FakeHFTokenizer()

        monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", load)
        assert ModelTokenizer("some/model").token_spans("ab cd") == [(0, 2), (3, 5)]
        # Cached: one local load, no Hub call. Missing: the local load fails, then it downloads.
        assert calls == (
            [{"local_files_only": True}] if cached else [{"local_files_only": True}, {}]
        )
