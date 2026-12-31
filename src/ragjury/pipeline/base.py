"""The pipeline under test: ``answer(question) -> Answer``.

`Pipeline` is the one interface RAGJury evaluates. Any RAG system can be evaluated by
wrapping it in a class with this method; `RAGPipeline` is the built-in one, assembled from
a `PipelineConfig` by `build_pipeline`: load the corpus, chunk it, index it, then for each
question retrieve ``top_k`` chunks and generate a grounded, cited answer.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

from pydantic import ValidationError

from ragjury.config import PipelineConfig
from ragjury.exceptions import ConfigError, CorpusError
from ragjury.pipeline.chunkers import Chunk, Tokenizer, make_chunker
from ragjury.pipeline.embedders import ModelTokenizer, make_embedder
from ragjury.pipeline.generators import Generator, make_generator
from ragjury.pipeline.loaders import corpus_hash, load_corpus
from ragjury.pipeline.rerankers import RERANK_POOL, CrossEncoderReranker, RerankingRetriever
from ragjury.pipeline.retrievers import RetrievedChunk, Retriever, make_retriever
from ragjury.providers.client import LLMClient

DEFAULT_CACHE_DIR = Path(".cache/ragjury")
"""Embedding cache and vector index location; git-ignored."""


@dataclass(frozen=True, slots=True)
class Usage:
    """Tokens one answer cost.

    Attributes:
        prompt_tokens: Input tokens sent to the generator.
        completion_tokens: Tokens it generated.
        cached: Whether the generator's reply came from the LLM cache.
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached: bool = False

    @property
    def total_tokens(self) -> int:
        """Input plus output tokens."""
        return self.prompt_tokens + self.completion_tokens


@dataclass(frozen=True, slots=True)
class Answer:
    """A pipeline's answer to one question, with what it used and what it cost.

    Attributes:
        question: The question asked.
        text: The answer.
        contexts: Retrieved chunks given to the generator, best first.
        citations: Ids of context chunks the answer cites.
        invalid_citations: Cited ids that were not in the context.
        refused: Whether the answer says "I don't know".
        usage: Token usage.
        latency_ms: Wall time of the whole answer.
        retrieval_ms: Part of it spent retrieving.
        generation_ms: Part of it spent generating.
    """

    question: str
    text: str
    contexts: tuple[RetrievedChunk, ...]
    citations: tuple[str, ...] = ()
    invalid_citations: tuple[str, ...] = ()
    refused: bool = False
    usage: Usage = Usage()
    latency_ms: float = 0.0
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0


class Pipeline(Protocol):
    """Anything RAGJury can evaluate."""

    def answer(self, question: str) -> Answer:
        """Answer one question."""
        ...


@dataclass(frozen=True, slots=True)
class Retrieval:
    """The chunks retrieved for a question, with no answer generated.

    Attributes:
        question: The question.
        contexts: The ``top_k`` chunks, best first.
        retrieval_ms: Wall time of the retrieval.
    """

    question: str
    contexts: tuple[RetrievedChunk, ...]
    retrieval_ms: float


@runtime_checkable
class RetrievingPipeline(Protocol):
    """A pipeline whose retrieval step can run on its own, for retrieval-only runs."""

    def retrieve(self, question: str) -> Retrieval:
        """Retrieve the chunks for one question without answering it."""
        ...


class RAGPipeline:
    """Retrieve ``top_k`` chunks, then generate a grounded answer from them.

    Args:
        config: Settings; ``top_k`` is read here.
        retriever: An indexed retriever.
        generator: Writes the answer.
    """

    def __init__(self, config: PipelineConfig, retriever: Retriever, generator: Generator) -> None:
        self.config = config
        self.retriever = retriever
        self.generator = generator

    def retrieve(self, question: str) -> Retrieval:
        """Retrieve the ``top_k`` chunks for ``question``, without generating an answer.

        Raises:
            ValueError: If the question is empty.
        """
        if not question.strip():
            msg = "question is empty"
            raise ValueError(msg)
        started = time.perf_counter()
        contexts = self.retriever.retrieve(question, self.config.top_k)
        return Retrieval(question, tuple(contexts), (time.perf_counter() - started) * 1000)

    def answer(self, question: str) -> Answer:
        """Answer ``question``, timing retrieval and generation separately.

        Raises:
            ValueError: If the question is empty.
            ProviderError: If the generator's LLM fails after retries.
        """
        started = time.perf_counter()
        retrieval = self.retrieve(question)
        contexts = list(retrieval.contexts)
        retrieved = time.perf_counter()
        generation = self.generator.generate(question, contexts)
        finished = time.perf_counter()
        completion = generation.completion
        usage = (
            Usage(completion.prompt_tokens, completion.completion_tokens, completion.cached)
            if completion is not None
            else Usage()
        )
        return Answer(
            question=question,
            text=generation.text,
            contexts=tuple(contexts),
            citations=generation.citations,
            invalid_citations=generation.invalid_citations,
            refused=generation.refused,
            usage=usage,
            latency_ms=(finished - started) * 1000,
            retrieval_ms=(retrieved - started) * 1000,
            generation_ms=(finished - retrieved) * 1000,
        )


def build_chunks(
    config: PipelineConfig,
    corpus_dir: Path,
    tokenizer: Tokenizer | None = None,
    *,
    max_tokens: int | None = None,
) -> list[Chunk]:
    """Load the corpus and chunk it as ``config`` says.

    Args:
        config: Pipeline settings.
        corpus_dir: Folder of Markdown documents.
        tokenizer: Token counter; defaults to `RegexTokenizer`.
        max_tokens: Upper bound on chunk size, e.g. the embedder's window; ``chunk_size``
            above it is lowered to it.

    Raises:
        ConfigError: If ``overlap`` does not fit inside the lowered chunk size.
        CorpusError: If the corpus cannot be loaded.
    """
    return make_chunker(effective_chunk_config(config, max_tokens), tokenizer).chunk_all(
        load_corpus(corpus_dir)
    )


def stored_run_chunks(
    config_json: str,
    expected_corpus_hash: str,
    corpus_dir: Path,
    *,
    run_name: str = "the run",
    progress: Callable[[str], None] | None = None,
) -> list[Chunk]:
    """Rebuild the chunks a stored run indexed, so its chunk ids can be shown as text.

    Args:
        config_json: The run's stored pipeline config.
        expected_corpus_hash: The run's stored `corpus_hash`.
        corpus_dir: Folder of Markdown documents.
        run_name: How errors name the run, e.g. ``run run-2026…``.
        progress: Called with notes, e.g. that chunks were capped.

    Raises:
        CorpusError: If the folder is missing, cannot be loaded, or changed since the run.
        ConfigError: If the stored config no longer validates.
    """
    if not corpus_dir.is_dir():
        raise CorpusError(f"corpus folder {corpus_dir} not found; run `make corpus` first")
    if corpus_hash(load_corpus(corpus_dir)) != expected_corpus_hash:
        raise CorpusError(f"the corpus in {corpus_dir} changed since {run_name}")
    try:
        config = PipelineConfig.model_validate_json(config_json)
    except ValidationError as exc:
        raise ConfigError(f"the stored config of {run_name} is not valid: {exc}") from exc
    return pipeline_chunks(config, corpus_dir, progress=progress)


def effective_chunk_config(config: PipelineConfig, max_tokens: int | None) -> PipelineConfig:
    """Return ``config`` with ``chunk_size`` lowered to ``max_tokens`` when it is above it.

    Raises:
        ConfigError: If ``overlap`` is not smaller than the lowered chunk size.
    """
    if max_tokens is None or config.chunk_size <= max_tokens:
        return config
    if config.overlap >= max_tokens:
        msg = (
            f"overlap {config.overlap} must be smaller than {max_tokens}, the largest chunk "
            f"{config.embedder} can embed"
        )
        raise ConfigError(msg)
    return config.model_copy(update={"chunk_size": max_tokens})


def pipeline_chunks(
    config: PipelineConfig,
    corpus_dir: Path,
    *,
    tokenizer: Tokenizer | None = None,
    progress: Callable[[str], None] | None = None,
) -> list[Chunk]:
    """Return the chunks `build_pipeline` indexes for ``config``.

    With no ``tokenizer`` it counts with the embedder's own tokenizer and caps chunks at
    its window, exactly as `build_pipeline` does, so a stored run's chunk ids can be
    turned back into their text.

    Raises:
        ConfigError: If ``overlap`` does not fit inside the capped chunk size.
        CorpusError: If the corpus cannot be loaded.
    """
    report = progress or (lambda message: None)
    max_tokens = None
    if tokenizer is None:
        model_tokenizer = ModelTokenizer(config.embedder)
        tokenizer, max_tokens = model_tokenizer, model_tokenizer.window
        if config.chunk_size > max_tokens:
            report(
                f"chunk_size {config.chunk_size} is above {config.embedder}'s window; "
                f"chunks are capped at {max_tokens} tokens"
            )
    return build_chunks(config, corpus_dir, tokenizer, max_tokens=max_tokens)


def build_pipeline(
    config: PipelineConfig,
    corpus_dir: Path,
    client: LLMClient,
    *,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    progress: Callable[[str], None] | None = None,
    tokenizer: Tokenizer | None = None,
) -> RAGPipeline:
    """Assemble and index the built-in pipeline.

    Embeddings are cached in ``cache_dir/embeddings.sqlite`` and the vector index in
    ``cache_dir/chroma``, so only the first build with a given corpus, chunker and embedder
    is slow.

    Args:
        config: Pipeline settings.
        corpus_dir: Folder of Markdown documents.
        client: LLM client for the generator.
        cache_dir: Where embeddings and the vector index are kept.
        progress: Called with short status messages, e.g. to print them.
        tokenizer: Token counter for chunking. ``None`` (the default) counts with the
            embedder's own tokenizer and caps chunks at its window, so no chunk is cut off
            when embedded; pass one (e.g. `RegexTokenizer`) to skip loading it.

    Raises:
        ConfigError: If ``overlap`` does not fit inside the capped chunk size.
        CorpusError: If the corpus cannot be loaded.
    """
    report = progress or (lambda message: None)
    chunks = pipeline_chunks(config, corpus_dir, tokenizer=tokenizer, progress=report)
    documents = len({chunk.doc_id for chunk in chunks})
    report(f"Indexing {len(chunks)} chunks from {documents} documents ({config.retriever})")
    embedder = make_embedder(config, cache_path=cache_dir / "embeddings.sqlite")
    retriever: Retriever = make_retriever(config, embedder, persist_dir=cache_dir / "chroma")
    if config.reranker is not None:
        report(f"Reranking the top {RERANK_POOL} with {config.reranker}")
        retriever = RerankingRetriever(retriever, CrossEncoderReranker(config.reranker))
    retriever.index(chunks)
    return RAGPipeline(config, retriever, make_generator(config, client))


def cited_contexts(answer: Answer) -> Sequence[RetrievedChunk]:
    """Return the context chunks the answer cites, in rank order."""
    cited = set(answer.citations)
    return [hit for hit in answer.contexts if hit.chunk.chunk_id in cited]
