"""Tests for ragjury.pipeline.base and the `ragjury ask` command, with fake models."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ragjury import cli
from ragjury.config import PipelineConfig
from ragjury.exceptions import ConfigError, CorpusError, ProviderError
from ragjury.pipeline.base import (
    Answer,
    RAGPipeline,
    RetrievingPipeline,
    Usage,
    build_chunks,
    build_pipeline,
    cited_contexts,
    effective_chunk_config,
    stored_run_chunks,
)
from ragjury.pipeline.chunkers import Chunk, RegexTokenizer
from ragjury.pipeline.generators import REFUSAL, LLMGenerator
from ragjury.pipeline.retrievers import BM25Retriever, RetrievedChunk
from ragjury.providers.client import LLMClient
from ragjury.providers.retry import RetryPolicy
from tests.fakes import FakeProvider

BM25 = PipelineConfig(retriever="bm25", chunker="heading", top_k=2)

DOCS = {
    "tutorial/cors.md": "# CORS\n\nAdd CORSMiddleware to allow cross-origin requests.\n",
    "tutorial/path.md": "# Path parameters\n\nDeclare path parameters in the route.\n",
}


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    root = tmp_path / "corpus"
    for name, text in DOCS.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


def fake_client(script: Sequence[str | Exception]) -> tuple[LLMClient, FakeProvider]:
    fake = FakeProvider("ollama", script)
    return LLMClient({"ollama": fake}, env={}, retry=RetryPolicy(max_attempts=1)), fake


class TestRAGPipeline:
    def test_answer_carries_contexts_citations_usage_and_timing(self, corpus: Path) -> None:
        client, fake = fake_client(["Add CORSMiddleware [tutorial/cors.md#chunk_0]."])
        pipeline = build_pipeline(BM25, corpus, client, cache_dir=corpus.parent / "cache")
        answer = pipeline.answer("How do I allow cross-origin requests?")

        assert answer.question == "How do I allow cross-origin requests?"
        assert answer.text == "Add CORSMiddleware [tutorial/cors.md#chunk_0]."
        assert answer.contexts[0].chunk.chunk_id == "tutorial/cors.md#chunk_0"
        assert len(answer.contexts) <= BM25.top_k
        assert answer.citations == ("tutorial/cors.md#chunk_0",)
        assert not answer.refused
        assert answer.usage.prompt_tokens > 0
        assert (
            answer.usage.total_tokens == answer.usage.prompt_tokens + answer.usage.completion_tokens
        )
        assert answer.latency_ms >= answer.retrieval_ms + answer.generation_ms - 1
        assert "Add CORSMiddleware to allow cross-origin requests." in fake.requests[0].prompt
        assert [hit.chunk.chunk_id for hit in cited_contexts(answer)] == [
            "tutorial/cors.md#chunk_0"
        ]

    def test_retrieve_alone_makes_no_model_call(self, corpus: Path) -> None:
        client, fake = fake_client([])
        pipeline = build_pipeline(BM25, corpus, client, cache_dir=corpus.parent / "cache")
        retrieval = pipeline.retrieve("How do I allow cross-origin requests?")
        assert retrieval.contexts[0].chunk.chunk_id == "tutorial/cors.md#chunk_0"
        assert len(retrieval.contexts) <= BM25.top_k and retrieval.retrieval_ms >= 0
        assert isinstance(pipeline, RetrievingPipeline)
        assert fake.requests == []
        with pytest.raises(ValueError, match="empty"):
            pipeline.retrieve(" ")

    def test_nothing_retrieved_means_refusal_without_a_model_call(self, corpus: Path) -> None:
        client, fake = fake_client([])
        pipeline = build_pipeline(BM25, corpus, client, cache_dir=corpus.parent / "cache")
        answer = pipeline.answer("kubernetes helm")
        assert answer.contexts == ()
        assert answer.text == REFUSAL and answer.refused
        assert answer.usage == Usage()
        assert fake.requests == []

    def test_empty_question(self) -> None:
        client, _ = fake_client([])
        retriever = BM25Retriever()
        retriever.index([])
        pipeline = RAGPipeline(BM25, retriever, LLMGenerator(client, "m"))
        with pytest.raises(ValueError, match="empty"):
            pipeline.answer("   ")

    def test_provider_failure_propagates(self, corpus: Path) -> None:
        client, _ = fake_client([ProviderError("ollama down")])
        pipeline = build_pipeline(BM25, corpus, client, cache_dir=corpus.parent / "cache")
        with pytest.raises(ProviderError, match="ollama down"):
            pipeline.answer("cross-origin requests")

    def test_a_reranker_wraps_the_retriever(
        self, corpus: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from ragjury.pipeline import rerankers

        class Reversed:
            def predict(self, sentences: list[tuple[str, str]], **_: object) -> list[float]:
                return [float(i) for i in range(len(sentences))]  # last candidate scores best

        monkeypatch.setattr(rerankers.CrossEncoderReranker, "_load", lambda self: Reversed())
        client, _ = fake_client([])
        config = BM25.model_copy(update={"reranker": "BAAI/bge-reranker-base"})
        messages: list[str] = []
        pipeline = build_pipeline(config, corpus, client, progress=messages.append)
        assert isinstance(pipeline.retriever, rerankers.RerankingRetriever)
        assert "Reranking the top 20 with BAAI/bge-reranker-base" in messages
        query = "CORS path parameters"
        pool = pipeline.retriever.base.retrieve(query, 20)
        assert len(pool) == 2  # both test chunks match, so the order can change
        reranked = pipeline.retrieve(query)
        # The fake scores the last candidate best, so the pool comes back reversed.
        expected = [hit.chunk.chunk_id for hit in reversed(pool)][: BM25.top_k]
        assert [hit.chunk.chunk_id for hit in reranked.contexts] == expected
        assert [hit.rank for hit in reranked.contexts] == [1, 2]

    def test_progress_messages(self, corpus: Path) -> None:
        messages: list[str] = []
        client, _ = fake_client([])
        build_pipeline(
            BM25, corpus, client, cache_dir=corpus.parent / "c", progress=messages.append
        )
        assert messages == [
            "chunk_size 512 is above BAAI/bge-small-en-v1.5's window; chunks are capped at 510 "
            "tokens",
            "Indexing 2 chunks from 2 documents (bm25)",
        ]

    def test_no_cap_message_when_chunks_fit(self, corpus: Path) -> None:
        messages: list[str] = []
        client, _ = fake_client([])
        config = BM25.model_copy(update={"chunk_size": 256})
        build_pipeline(
            config, corpus, client, cache_dir=corpus.parent / "c", progress=messages.append
        )
        assert messages == ["Indexing 2 chunks from 2 documents (bm25)"]

    def test_a_given_tokenizer_skips_the_model_tokenizer(self, corpus: Path) -> None:
        messages: list[str] = []
        client, _ = fake_client([])
        build_pipeline(
            BM25,
            corpus,
            client,
            cache_dir=corpus.parent / "c",
            progress=messages.append,
            tokenizer=RegexTokenizer(),
        )
        assert messages == ["Indexing 2 chunks from 2 documents (bm25)"]


class TestChunkCap:
    def test_chunk_size_within_the_window_is_kept(self) -> None:
        assert effective_chunk_config(BM25, 512) is BM25
        assert effective_chunk_config(BM25, 600) is BM25
        assert effective_chunk_config(BM25, None) is BM25

    def test_chunk_size_above_the_window_is_lowered(self) -> None:
        capped = effective_chunk_config(BM25.model_copy(update={"chunk_size": 1024}), 510)
        assert capped.chunk_size == 510
        assert capped.overlap == BM25.overlap

    def test_overlap_must_fit_the_lowered_size(self) -> None:
        config = PipelineConfig(chunk_size=1024, overlap=600)
        with pytest.raises(ConfigError, match="overlap 600 must be smaller than 510"):
            effective_chunk_config(config, 510)

    def test_build_chunks_respects_the_cap(self, corpus: Path) -> None:
        long_doc = corpus / "long.md"
        long_doc.write_text("# Long\n\n" + "word " * 2000)
        config = PipelineConfig(chunker="fixed", chunk_size=1024, overlap=0)
        chunks = build_chunks(config, corpus, RegexTokenizer(), max_tokens=300)
        assert max(chunk.token_count for chunk in chunks) == 300


def test_cited_contexts_keeps_rank_order() -> None:
    chunks = [Chunk(f"d.md#chunk_{i}", "d.md", i, "t", 0, 1, (), 1) for i in range(3)]
    hits = tuple(RetrievedChunk(chunk, 1.0, rank) for rank, chunk in enumerate(chunks, 1))
    answer = Answer("q", "a", hits, citations=("d.md#chunk_2", "d.md#chunk_0"))
    assert [hit.rank for hit in cited_contexts(answer)] == [1, 3]


class TestAskCommand:
    @pytest.fixture
    def config_file(self, tmp_path: Path) -> Path:
        path = tmp_path / "bm25.yaml"
        path.write_text("retriever: bm25\nchunker: heading\ntop_k: 2\n")
        return path

    def run(self, *args: str) -> tuple[int, str]:
        result = CliRunner().invoke(cli.app, ["ask", *args])
        return result.exit_code, result.output

    def test_prints_answer_sources_and_usage(
        self, corpus: Path, config_file: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake = FakeProvider(
            "ollama", ["Use CORSMiddleware [tutorial/cors.md#chunk_0] [made/up.md#chunk_1]."]
        )
        monkeypatch.setattr(
            cli, "LLMClient", lambda cache: LLMClient({"ollama": fake}, cache=cache)
        )
        code, output = self.run(
            "How do I allow cross-origin requests?",
            "--config", str(config_file),
            "--corpus", str(corpus),
            "--cache-dir", str(corpus.parent / "cache"),
            "--show-context",
        )  # fmt: skip
        assert code == 0, output
        assert "Use CORSMiddleware" in output
        assert "1. cited tutorial/cors.md#chunk_0  CORS" in output
        assert "Add CORSMiddleware to allow cross-origin requests." in output
        assert "made-up citation: made/up.md#chunk_1" in output
        footer = output.strip().splitlines()[-1]
        assert footer.startswith("Retrieval ") and "tokens" in footer
        assert footer.endswith("qwen2.5:7b-instruct")

    def test_missing_corpus(self, tmp_path: Path) -> None:
        code, output = self.run("q", "--corpus", str(tmp_path / "nope"))
        assert code == 1
        assert "make corpus" in output

    def test_bad_config(self, corpus: Path, tmp_path: Path) -> None:
        bad = tmp_path / "bad.yaml"
        bad.write_text("top_k: 0\n")
        code, output = self.run("q", "--config", str(bad), "--corpus", str(corpus))
        assert code == 1
        assert "invalid config" in output


class TestStoredRunChunks:
    def test_rebuilds_the_runs_chunks(self, corpus: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from ragjury.pipeline import base
        from ragjury.pipeline.loaders import corpus_hash, load_corpus

        def fake(config: PipelineConfig, root: Path, **_: object) -> list[Chunk]:
            return build_chunks(config, root, RegexTokenizer())

        monkeypatch.setattr(base, "pipeline_chunks", fake)
        config = PipelineConfig(chunk_size=64, overlap=8)
        chunks = stored_run_chunks(
            config.model_dump_json(), corpus_hash(load_corpus(corpus)), corpus
        )
        assert chunks == build_chunks(config, corpus, RegexTokenizer())

    def test_missing_or_changed_corpus(self, corpus: Path, tmp_path: Path) -> None:
        with pytest.raises(CorpusError, match="not found"):
            stored_run_chunks("{}", "h", tmp_path / "nowhere")
        with pytest.raises(CorpusError, match="changed since run r1"):
            stored_run_chunks("{}", "old-hash", corpus, run_name="run r1")

    def test_invalid_stored_config(self, corpus: Path) -> None:
        from ragjury.pipeline.loaders import corpus_hash, load_corpus

        with pytest.raises(ConfigError, match="not valid"):
            stored_run_chunks('{"top_k": 0}', corpus_hash(load_corpus(corpus)), corpus)
