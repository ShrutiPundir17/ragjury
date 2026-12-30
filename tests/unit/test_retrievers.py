"""Tests for ragjury.pipeline.retrievers. Chroma runs locally; no model is loaded."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from ragjury.config import PipelineConfig
from ragjury.exceptions import ProviderError, RetrievalError
from ragjury.pipeline.chunkers import Chunk
from ragjury.pipeline.retrievers import (
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    RetrievedChunk,
    make_retriever,
    reciprocal_rank_fusion,
    tokenize,
)
from tests.fakes import FakeEncoder

TEXTS = [
    "Use CORSMiddleware to allow cross-origin requests.",
    "Path parameters are declared like format strings.",
    "Background tasks run after the response is sent.",
    "CORS preflight requests use the OPTIONS method.",
]


def make_chunks(texts: Sequence[str], doc_id: str = "doc.md") -> list[Chunk]:
    return [
        Chunk(f"{doc_id}#chunk_{i}", doc_id, i, text, 0, len(text), (), len(tokenize(text)))
        for i, text in enumerate(texts)
    ]


def ids(hits: Sequence[RetrievedChunk]) -> list[str]:
    return [hit.chunk.chunk_id for hit in hits]


def exact_encoder() -> FakeEncoder:
    """Embeds queries and documents the same way, so identical text means identical vector."""
    return FakeEncoder(query_prefix="", document_prefix="")


class StubRetriever:
    """Returns a fixed ranking of the indexed chunks."""

    def __init__(self, order: Sequence[int]) -> None:
        self.order = list(order)
        self.chunks: list[Chunk] = []
        self.depths: list[int] = []

    def index(self, chunks: Sequence[Chunk]) -> None:
        self.chunks = list(chunks)

    def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]:
        self.depths.append(top_k)
        return [
            RetrievedChunk(self.chunks[i], 1.0 / rank, rank)
            for rank, i in enumerate(self.order[:top_k], start=1)
        ]


class TestReciprocalRankFusion:
    def test_scores_are_sums_of_reciprocal_ranks(self) -> None:
        fused = dict(reciprocal_rank_fusion([["a", "b"], ["b", "c"]], k=60))
        assert fused["a"] == pytest.approx(1 / 61)
        assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
        assert fused["c"] == pytest.approx(1 / 62)

    def test_agreement_beats_a_single_first_place(self) -> None:
        fused = reciprocal_rank_fusion([["a", "b"], ["c", "b"]])
        assert [item for item, _ in fused] == ["b", "a", "c"]

    def test_ties_go_to_best_single_rank_then_first_seen(self) -> None:
        assert [item for item, _ in reciprocal_rank_fusion([["x", "y"], ["y", "x"]])] == [
            "x",
            "y",
        ]

    def test_empty(self) -> None:
        assert reciprocal_rank_fusion([]) == []
        assert reciprocal_rank_fusion([[], []]) == []

    def test_rejects_negative_k(self) -> None:
        with pytest.raises(ValueError, match="non-negative"):
            reciprocal_rank_fusion([["a"]], k=-1)

    @given(st.lists(st.permutations(["a", "b", "c", "d"]), min_size=1, max_size=4))
    def test_scores_sorted_and_every_id_kept(self, rankings: list[list[str]]) -> None:
        fused = reciprocal_rank_fusion(rankings)
        assert sorted(item for item, _ in fused) == ["a", "b", "c", "d"]
        scores = [score for _, score in fused]
        assert scores == sorted(scores, reverse=True)


class TestBM25Retriever:
    def test_ranks_keyword_matches(self) -> None:
        retriever = BM25Retriever()
        retriever.index(make_chunks(TEXTS))
        hits = retriever.retrieve("CORS requests", top_k=4)
        # chunk 3 has both "cors" and "requests"; chunk 0 only "requests".
        assert ids(hits) == ["doc.md#chunk_3", "doc.md#chunk_0"]
        assert [hit.rank for hit in hits] == [1, 2]
        assert all(hit.score > 0 for hit in hits)

    def test_only_matching_chunks_are_returned(self) -> None:
        retriever = BM25Retriever()
        retriever.index(make_chunks(TEXTS))
        assert retriever.retrieve("kubernetes", top_k=5) == []
        assert retriever.retrieve("!!!", top_k=5) == []

    @pytest.mark.parametrize("count", [1, 2])
    def test_tiny_corpora_still_score_matches(self, count: int) -> None:
        retriever = BM25Retriever()
        retriever.index(make_chunks(TEXTS[:count]))
        hits = retriever.retrieve("CORSMiddleware", top_k=3)
        assert ids(hits) == ["doc.md#chunk_0"]
        assert hits[0].score > 0

    def test_matches_the_bm25_formula(self) -> None:
        retriever = BM25Retriever(k1=1.2, b=0.75)
        retriever.index(make_chunks(["a a b", "b c", "c d e f"]))
        lengths, average = [3, 2, 4], 3.0
        idf = math.log(1 + (3 - 1 + 0.5) / (1 + 0.5))
        norm = 1 - 0.75 + 0.75 * lengths[0] / average
        expected = idf * 2 * 2.2 / (2 + 1.2 * norm)
        assert retriever.score("a")[0] == pytest.approx(expected)

    def test_repeated_query_terms_count_once(self) -> None:
        retriever = BM25Retriever()
        retriever.index(make_chunks(TEXTS))
        assert retriever.score("cors cors cors") == retriever.score("cors")

    def test_case_insensitive_and_top_k(self) -> None:
        retriever = BM25Retriever()
        retriever.index(make_chunks(TEXTS))
        assert ids(retriever.retrieve("THE", top_k=1)) == ids(retriever.retrieve("the", top_k=1))
        assert len(retriever.retrieve("the", top_k=1)) == 1

    def test_ties_keep_chunk_order(self) -> None:
        retriever = BM25Retriever()
        retriever.index(make_chunks(["same words", "same words", "other"]))
        assert ids(retriever.retrieve("same", top_k=2)) == ["doc.md#chunk_0", "doc.md#chunk_1"]

    def test_empty_index(self) -> None:
        retriever = BM25Retriever()
        retriever.index([])
        assert retriever.retrieve("anything", top_k=3) == []

    def test_before_index(self) -> None:
        with pytest.raises(RetrievalError, match="before index"):
            BM25Retriever().retrieve("q", top_k=1)

    @pytest.mark.parametrize(("k1", "b"), [(-1.0, 0.5), (1.5, 1.5), (1.5, -0.1)])
    def test_rejects_bad_parameters(self, k1: float, b: float) -> None:
        with pytest.raises(ValueError, match="k1"):
            BM25Retriever(k1=k1, b=b)

    def test_rejects_bad_top_k(self) -> None:
        retriever = BM25Retriever()
        retriever.index(make_chunks(TEXTS))
        with pytest.raises(ValueError, match="top_k"):
            retriever.retrieve("cors", top_k=0)


class TestDenseRetriever:
    def test_identical_text_ranks_first_with_cosine_one(self) -> None:
        retriever = DenseRetriever(exact_encoder())
        retriever.index(make_chunks(TEXTS))
        hits = retriever.retrieve(TEXTS[2], top_k=3)
        assert ids(hits)[0] == "doc.md#chunk_2"
        assert hits[0].score == pytest.approx(1.0, abs=1e-5)
        assert [hit.rank for hit in hits] == [1, 2, 3]
        assert [hit.score for hit in hits] == sorted((hit.score for hit in hits), reverse=True)

    def test_top_k_larger_than_index(self) -> None:
        retriever = DenseRetriever(exact_encoder())
        retriever.index(make_chunks(TEXTS[:2], "small.md"))
        assert len(retriever.retrieve("q", top_k=10)) == 2

    def test_queries_use_the_query_embedding(self) -> None:
        encoder = FakeEncoder()
        retriever = DenseRetriever(encoder)
        retriever.index(make_chunks(TEXTS, "prefixed.md"))
        retriever.retrieve("how?", top_k=1)
        assert encoder.encoded[-1] == "q: how?"

    def test_persistent_index_is_reused(self, tmp_path: Path) -> None:
        chunks = make_chunks(TEXTS, "persist.md")
        DenseRetriever(exact_encoder(), tmp_path).index(chunks)
        later = exact_encoder()
        retriever = DenseRetriever(later, tmp_path)
        retriever.index(chunks)
        assert later.encoded == []
        assert ids(retriever.retrieve(TEXTS[1], top_k=1)) == ["persist.md#chunk_1"]

    def test_changed_chunks_get_a_new_collection(self) -> None:
        retriever = DenseRetriever(exact_encoder())
        before = retriever.collection_name(make_chunks(TEXTS))
        assert retriever.collection_name(make_chunks([*TEXTS[:3], "changed"])) != before
        other_model = DenseRetriever(FakeEncoder("other/model"))
        assert other_model.collection_name(make_chunks(TEXTS)) != before

    def test_reindexing_replaces_the_index(self) -> None:
        retriever = DenseRetriever(exact_encoder())
        retriever.index(make_chunks(TEXTS, "first.md"))
        retriever.index(make_chunks(["only chunk"], "second.md"))
        assert ids(retriever.retrieve("only chunk", top_k=5)) == ["second.md#chunk_0"]

    def test_empty_index(self) -> None:
        retriever = DenseRetriever(exact_encoder())
        retriever.index([])
        assert retriever.retrieve("q", top_k=3) == []

    def test_duplicate_ids(self) -> None:
        chunks = make_chunks(TEXTS[:1])
        with pytest.raises(RetrievalError, match="unique"):
            DenseRetriever(exact_encoder()).index(chunks + chunks)

    def test_chroma_failure_is_a_retrieval_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        retriever = DenseRetriever(exact_encoder())

        def broken_client() -> None:
            raise RuntimeError("disk full")

        monkeypatch.setattr(retriever, "_get_client", broken_client)
        with pytest.raises(RetrievalError, match="cannot build the Chroma index"):
            retriever.index(make_chunks(TEXTS, "broken.md"))

    def test_embedder_errors_pass_through(self) -> None:
        class FailingEncoder(FakeEncoder):
            def encode(self, texts: Sequence[str]) -> Any:
                raise ProviderError("model gone")

        with pytest.raises(ProviderError, match="model gone"):
            DenseRetriever(FailingEncoder()).index(make_chunks(TEXTS, "failing.md"))

    def test_before_index(self) -> None:
        with pytest.raises(RetrievalError, match="before index"):
            DenseRetriever(exact_encoder()).retrieve("q", top_k=1)


class TestDenseRetrieverExactSearch:
    """Search scores every chunk, so results match brute force and ties go to the earlier chunk."""

    def test_matches_brute_force_over_many_chunks(self) -> None:
        texts = [f"chunk {i} about {TEXTS[i % 4]}" for i in range(300)]
        encoder = exact_encoder()
        retriever = DenseRetriever(encoder)
        retriever.index(make_chunks(texts, "many.md"))
        vectors = encoder.embed_documents(texts)
        for query in ("CORS", "path parameters", "background tasks", "chunk 7"):
            scores = vectors @ encoder.embed_queries([query])[0]
            expected = sorted(range(len(texts)), key=lambda i: (-scores[i], i))[:10]
            hits = retriever.retrieve(query, top_k=10)
            assert ids(hits) == [f"many.md#chunk_{i}" for i in expected]
            assert [hit.score for hit in hits] == pytest.approx([scores[i] for i in expected])

    def test_tie_at_the_cut_goes_to_the_earlier_chunk(self) -> None:
        texts = [TEXTS[1], TEXTS[0], TEXTS[2], TEXTS[0], TEXTS[3]]
        retriever = DenseRetriever(exact_encoder())
        retriever.index(make_chunks(texts, "tie.md"))
        assert ids(retriever.retrieve(TEXTS[0], top_k=1)) == ["tie.md#chunk_1"]
        hits = retriever.retrieve(TEXTS[0], top_k=2)
        assert ids(hits) == ["tie.md#chunk_1", "tie.md#chunk_3"]
        assert hits[0].score == hits[1].score

    def test_long_tie_keeps_chunk_order(self) -> None:
        texts = [TEXTS[1], *[TEXTS[0]] * 20, TEXTS[2]]
        retriever = DenseRetriever(exact_encoder())
        retriever.index(make_chunks(texts, "long.md"))
        hits = retriever.retrieve(TEXTS[0], top_k=3)
        assert ids(hits) == [f"long.md#chunk_{i}" for i in (1, 2, 3)]
        assert [hit.rank for hit in hits] == [1, 2, 3]

    def test_reused_index_ranks_like_a_fresh_one(self, tmp_path: Path) -> None:
        texts = [TEXTS[0], TEXTS[3], TEXTS[0], TEXTS[1], TEXTS[3], TEXTS[2]]
        chunks = make_chunks(texts, "reuse.md")
        fresh = DenseRetriever(exact_encoder(), tmp_path)
        fresh.index(chunks)
        reused = DenseRetriever(exact_encoder(), tmp_path)
        reused.index(chunks)
        for query in TEXTS:
            before, after = fresh.retrieve(query, top_k=4), reused.retrieve(query, top_k=4)
            assert ids(after) == ids(before)
            assert [hit.score for hit in after] == [hit.score for hit in before]


class StubCollection:
    """Answers `get` like Chroma with a fixed result."""

    def __init__(self, result: dict[str, Any]) -> None:
        self.result = result

    def get(self, **kwargs: Any) -> dict[str, Any]:
        return self.result


class TestLoadVectors:
    def test_rows_follow_the_requested_order(self) -> None:
        stub = StubCollection({"ids": ["b", "a"], "embeddings": [[0.0, 1.0], [1.0, 0.0]]})
        rows = DenseRetriever._load(stub, ["a", "b"])  # type: ignore[arg-type]
        assert rows.tolist() == [[1.0, 0.0], [0.0, 1.0]]
        assert rows.dtype == "float32"

    def test_no_embeddings(self) -> None:
        stub = StubCollection({"ids": ["a"], "embeddings": None})
        with pytest.raises(RetrievalError, match="no embeddings"):
            DenseRetriever._load(stub, ["a"])  # type: ignore[arg-type]

    def test_missing_chunk(self) -> None:
        stub = StubCollection({"ids": ["a"], "embeddings": [[1.0, 0.0]]})
        with pytest.raises(RetrievalError, match=r"lacks 1 chunks, e\.g\. b"):
            DenseRetriever._load(stub, ["a", "b"])  # type: ignore[arg-type]

    def test_chroma_read_failure_is_a_retrieval_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        chunks = make_chunks(TEXTS, "read-fail.md")
        DenseRetriever(exact_encoder(), tmp_path).index(chunks)

        def broken_load(collection: Any, ids: Sequence[str]) -> None:
            raise RuntimeError("index corrupt")

        monkeypatch.setattr(DenseRetriever, "_load", staticmethod(broken_load))
        with pytest.raises(RetrievalError, match="cannot build the Chroma index"):
            DenseRetriever(exact_encoder(), tmp_path).index(chunks)


class TestHybridRetriever:
    def test_fuses_rankings(self) -> None:
        chunks = make_chunks(TEXTS)
        hybrid = HybridRetriever([StubRetriever([0, 1, 2]), StubRetriever([2, 3, 0])])
        hybrid.index(chunks)
        hits = hybrid.retrieve("q", top_k=3)
        # chunks 0 and 2 tie on 1/61 + 1/63, and chunks 1 and 3 on 1/62: each tie goes to
        # the chunk seen first.
        assert ids(hits) == ["doc.md#chunk_0", "doc.md#chunk_2", "doc.md#chunk_1"]
        assert hits[0].score == pytest.approx(1 / 61 + 1 / 63)
        assert hits[2].score == pytest.approx(1 / 62)
        assert [hit.rank for hit in hits] == [1, 2, 3]

    def test_fetches_candidates_from_each_retriever(self) -> None:
        stubs = [StubRetriever([0]), StubRetriever([1])]
        hybrid = HybridRetriever(stubs, candidates=20)
        hybrid.index(make_chunks(TEXTS))
        hybrid.retrieve("q", top_k=5)
        hybrid.retrieve("q", top_k=30)
        assert [stub.depths for stub in stubs] == [[20, 30], [20, 30]]

    def test_dense_plus_bm25(self) -> None:
        hybrid = HybridRetriever([DenseRetriever(exact_encoder()), BM25Retriever()])
        hybrid.index(make_chunks(TEXTS, "hybrid.md"))
        assert ids(hybrid.retrieve(TEXTS[3], top_k=2))[0] == "hybrid.md#chunk_3"

    def test_needs_a_retriever(self) -> None:
        with pytest.raises(ValueError, match="at least one"):
            HybridRetriever([])


class TestMakeRetriever:
    def test_follows_config(self) -> None:
        encoder = exact_encoder()
        assert isinstance(make_retriever(PipelineConfig(retriever="bm25"), encoder), BM25Retriever)
        dense = make_retriever(PipelineConfig(retriever="dense"), encoder)
        assert isinstance(dense, DenseRetriever)
        hybrid = make_retriever(PipelineConfig(retriever="hybrid"), encoder)
        assert isinstance(hybrid, HybridRetriever)
        assert [type(r) for r in hybrid.retrievers] == [DenseRetriever, BM25Retriever]


def test_tokenize() -> None:
    assert tokenize("Use CORSMiddleware, v2!") == ["use", "corsmiddleware", "v2"]
