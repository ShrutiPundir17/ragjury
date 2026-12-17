"""Integration test with the real bge-small model (downloads ~130 MB on first run)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ragjury.pipeline.embedders import CachedEmbedder, EmbeddingCache, SentenceTransformerEmbedder

pytestmark = pytest.mark.integration

MODEL = "BAAI/bge-small-en-v1.5"


def test_bge_small_ranks_the_relevant_chunk_first(tmp_path: Path) -> None:
    chunks = [
        "Use CORSMiddleware to allow requests from other origins in FastAPI.",
        "Path parameters are declared with the same syntax as Python format strings.",
        "Background tasks run after the response has been sent.",
    ]
    embedder = CachedEmbedder(SentenceTransformerEmbedder(MODEL), EmbeddingCache(tmp_path / "e"))
    documents = embedder.embed_documents(chunks)
    query = embedder.embed_queries(["How do I enable CORS?"])

    assert documents.shape == (3, 384)
    assert documents.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(documents, axis=1), 1.0, rtol=1e-5)
    assert int(np.argmax(documents @ query[0])) == 0

    again = embedder.embed_documents(chunks)
    np.testing.assert_array_equal(again, documents)
    assert embedder.misses == 4


def test_chunks_sized_by_the_model_tokenizer_fit_its_window() -> None:
    from ragjury.config import PipelineConfig
    from ragjury.pipeline.chunkers import make_chunker
    from ragjury.pipeline.embedders import ModelTokenizer
    from ragjury.pipeline.loaders import parse_markdown

    tokenizer = ModelTokenizer(MODEL)
    assert tokenizer.window == 510
    paragraph = "FastAPI's CORSMiddleware handles cross-origin requests and preflights. " * 12
    text = "# CORS\n\n" + "\n\n".join([paragraph] * 40)
    document = parse_markdown(text, "cors.md")
    config = PipelineConfig(chunker="recursive", chunk_size=tokenizer.window, overlap=64)
    chunks = make_chunker(config, tokenizer).chunk(document)
    hf = tokenizer._load()
    lengths = [len(hf(chunk.text, add_special_tokens=True)["input_ids"]) for chunk in chunks]
    assert len(chunks) > 1
    assert max(lengths) <= 512
