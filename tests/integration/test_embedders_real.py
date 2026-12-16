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
