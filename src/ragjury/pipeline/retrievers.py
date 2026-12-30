"""Find the chunks that answer a query: Chroma dense, BM25, or both fused.

Every retriever follows the `Retriever` interface: `index(chunks)` once, then
`retrieve(query, top_k)` returns `RetrievedChunk`s ranked from 1, best first. Ties are
broken by chunk order, so the same index and query always give the same ranking.

* `DenseRetriever` stores embedder vectors in a Chroma collection and searches them exactly:
  the query is scored against every chunk, so no close chunk is ever missed, as Chroma's
  approximate (HNSW) search sometimes does. The collection name is derived from the embedder
  and the chunks, so a persistent index is reused when nothing changed.
* `BM25Retriever` scores keyword overlap with Okapi BM25 (Lucene's IDF) and returns only
  chunks that share at least one term with the query.
* `HybridRetriever` merges the rankings of several retrievers with reciprocal rank fusion
  (RRF), which needs no score calibration between them.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import numpy as np
import numpy.typing as npt

from ragjury.exceptions import RAGJuryError, RetrievalError
from ragjury.pipeline.chunkers import Chunk
from ragjury.pipeline.embedders import Embedder, Vectors

if TYPE_CHECKING:
    from chromadb.api import ClientAPI
    from chromadb.api.models.Collection import Collection

    from ragjury.config import PipelineConfig

RRF_K = 60
"""Reciprocal rank fusion constant from Cormack et al. (2009); damps the top ranks."""

_WORD = re.compile(r"\w+")
_CHROMA_BATCH = 1000


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """A chunk returned for a query.

    Attributes:
        chunk: The chunk.
        score: Retriever-specific score, higher is better: cosine similarity for dense,
            BM25 score for keyword search, fused RRF score for hybrid.
        rank: Position in the result list, from 1.
    """

    chunk: Chunk
    score: float
    rank: int


class Retriever(Protocol):
    """Indexes chunks once, then ranks them for queries."""

    def index(self, chunks: Sequence[Chunk]) -> None:
        """Build the index, replacing any earlier one."""
        ...

    def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]:
        """Return up to ``top_k`` chunks for ``query``, best first."""
        ...


def tokenize(text: str) -> list[str]:
    """Split text into lowercase word tokens for keyword search."""
    return _WORD.findall(text.lower())


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]], k: int = RRF_K
) -> list[tuple[str, float]]:
    """Fuse ranked id lists: each id scores the sum of ``1 / (k + rank)`` over the lists.

    Args:
        rankings: Id lists, each best first. An id missing from a list adds nothing for it.
        k: Smoothing constant; larger values flatten the gap between top and lower ranks.

    Returns:
        ``(id, score)`` pairs, best first. Ties go to the id with the best single rank,
        then to the id seen first.
    """
    if k < 0:
        msg = f"k must be non-negative, got {k}"
        raise ValueError(msg)
    scores: dict[str, float] = {}
    best_rank: dict[str, int] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
            best_rank[item] = min(best_rank.get(item, rank), rank)
    first_seen = {item: order for order, item in enumerate(scores)}
    ordered = sorted(scores, key=lambda i: (-scores[i], best_rank[i], first_seen[i]))
    return [(item, scores[item]) for item in ordered]


def _check_top_k(top_k: int) -> None:
    if top_k < 1:
        msg = f"top_k must be at least 1, got {top_k}"
        raise ValueError(msg)


class BM25Retriever:
    """Okapi BM25 keyword search over lowercase word tokens.

    Uses Lucene's IDF, ``log(1 + (N - n + 0.5) / (n + 0.5))``, which stays positive for
    every term, so a chunk that shares a term with the query always scores above zero, even
    in a corpus of one or two chunks.

    Args:
        k1: Term-frequency saturation.
        b: Length normalization, from 0 (none) to 1 (full).
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        if k1 < 0 or not 0 <= b <= 1:
            msg = f"need k1 >= 0 and 0 <= b <= 1, got k1={k1}, b={b}"
            raise ValueError(msg)
        self.k1 = k1
        self.b = b
        self._chunks: list[Chunk] | None = None
        self._postings: dict[str, list[tuple[int, int]]] = {}
        self._lengths: list[int] = []
        self._average_length = 0.0

    def index(self, chunks: Sequence[Chunk]) -> None:
        """Build term postings and length statistics for ``chunks``."""
        self._chunks = list(chunks)
        self._postings = {}
        self._lengths = []
        for position, chunk in enumerate(self._chunks):
            terms = tokenize(chunk.text)
            self._lengths.append(len(terms))
            for term, frequency in Counter(terms).items():
                self._postings.setdefault(term, []).append((position, frequency))
        self._average_length = sum(self._lengths) / len(self._lengths) if self._lengths else 0.0

    def _indexed_chunks(self) -> list[Chunk]:
        """Return the indexed chunks.

        Raises:
            RetrievalError: If `index` has not been called.
        """
        if self._chunks is None:
            msg = "BM25Retriever used before index()"
            raise RetrievalError(msg)
        return self._chunks

    def score(self, query: str) -> dict[int, float]:
        """Return the BM25 score of every chunk that shares a term with ``query``.

        Raises:
            RetrievalError: If `index` has not been called.
        """
        total = len(self._indexed_chunks())
        scores: dict[int, float] = {}
        for term in dict.fromkeys(tokenize(query)):
            postings = self._postings.get(term, [])
            if not postings:
                continue
            idf = math.log(1.0 + (total - len(postings) + 0.5) / (len(postings) + 0.5))
            for position, frequency in postings:
                norm = 1.0 - self.b + self.b * self._lengths[position] / self._average_length
                gain = frequency * (self.k1 + 1.0) / (frequency + self.k1 * norm)
                scores[position] = scores.get(position, 0.0) + idf * gain
        return scores

    def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]:
        """Return up to ``top_k`` chunks sharing a term with ``query``, best first.

        Raises:
            RetrievalError: If `index` has not been called.
        """
        _check_top_k(top_k)
        chunks = self._indexed_chunks()
        scores = self.score(query)
        order = sorted(scores, key=lambda position: (-scores[position], position))[:top_k]
        return [
            RetrievedChunk(chunks[position], scores[position], rank)
            for rank, position in enumerate(order, start=1)
        ]


class DenseRetriever:
    """Exact cosine search over embedder vectors stored in Chroma.

    Chroma keeps the vectors on disk, so chunks are embedded once. Search scores the query
    against every stored vector instead of using Chroma's approximate index, which can skip
    a close chunk and returns an arbitrary one of several tied chunks. Ties, such as repeated
    code snippets with identical text, go to the earlier chunk.

    Args:
        embedder: Embeds chunks with `Embedder.embed_documents` and queries with
            `Embedder.embed_queries`.
        persist_dir: Folder for a persistent Chroma index, reused across runs while the
            embedder and chunks are unchanged; ``None`` keeps the index in memory.
    """

    def __init__(self, embedder: Embedder, persist_dir: Path | None = None) -> None:
        self.embedder = embedder
        self.persist_dir = persist_dir
        self._client: ClientAPI | None = None
        self._collection: Collection | None = None
        self._chunks: list[Chunk] = []
        self._vectors: Vectors | None = None
        self._rows: npt.NDArray[np.intp] = np.zeros(0, dtype=np.intp)

    def collection_name(self, chunks: Sequence[Chunk]) -> str:
        """Return the Chroma collection name for these chunks and this embedder."""
        digest = hashlib.sha256(self.embedder.model_name.encode("utf-8"))
        for chunk in chunks:
            digest.update(b"\0" + chunk.chunk_id.encode("utf-8") + b"\0")
            digest.update(chunk.text.encode("utf-8"))
        return f"ragjury-{digest.hexdigest()[:32]}"

    def index(self, chunks: Sequence[Chunk]) -> None:
        """Embed and store ``chunks``, or reuse a stored index of the same chunks.

        Raises:
            RetrievalError: If two chunks share an id or Chroma fails.
        """
        ids = [chunk.chunk_id for chunk in chunks]
        if len(set(ids)) != len(ids):
            msg = "chunk ids must be unique"
            raise RetrievalError(msg)
        name = self.collection_name(chunks)
        try:
            client = self._get_client()
            collection = client.get_or_create_collection(
                name, configuration={"hnsw": {"space": "cosine"}}, embedding_function=None
            )
            if collection.count() != len(chunks):
                client.delete_collection(name)
                collection = client.create_collection(
                    name, configuration={"hnsw": {"space": "cosine"}}, embedding_function=None
                )
                self._add(collection, chunks)
            # Always score against Chroma's stored copies, which can differ from the
            # embedder's output in the last bit, so a fresh and a reused index rank alike.
            vectors = self._load(collection, ids)
        except RAGJuryError:  # e.g. a ProviderError from the embedder
            raise
        except Exception as exc:  # Chroma raises many library-specific errors
            msg = f"cannot build the Chroma index {name}: {exc}"
            raise RetrievalError(msg) from exc
        self._collection = collection
        self._chunks = list(chunks)
        # Identical chunks share one row, so they get bitwise-equal scores: a matrix product
        # may round identical rows differently by position (OpenBLAS does).
        if len(vectors):
            self._vectors, self._rows = np.unique(vectors, axis=0, return_inverse=True)
            self._rows = self._rows.reshape(-1)
        else:
            self._vectors, self._rows = vectors, np.zeros(0, dtype=np.intp)

    def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]:
        """Return the ``top_k`` chunks most similar to ``query``, best first.

        Raises:
            RetrievalError: If `index` has not been called.
        """
        _check_top_k(top_k)
        if self._vectors is None:
            msg = "DenseRetriever.retrieve called before index()"
            raise RetrievalError(msg)
        if not self._chunks:
            return []
        scores = (self._vectors @ self.embedder.embed_queries([query])[0])[self._rows]
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [
            RetrievedChunk(self._chunks[position], float(scores[position]), rank)
            for rank, position in enumerate(order.tolist(), start=1)
        ]

    def _get_client(self) -> ClientAPI:
        if self._client is None:
            import chromadb
            from chromadb.config import Settings

            settings = Settings(anonymized_telemetry=False)
            if self.persist_dir is None:
                self._client = chromadb.EphemeralClient(settings=settings)
            else:
                self.persist_dir.mkdir(parents=True, exist_ok=True)
                self._client = chromadb.PersistentClient(str(self.persist_dir), settings=settings)
        return self._client

    def _add(self, collection: Collection, chunks: Sequence[Chunk]) -> None:
        vectors = self.embedder.embed_documents([chunk.text for chunk in chunks])
        for start in range(0, len(chunks), _CHROMA_BATCH):
            batch = chunks[start : start + _CHROMA_BATCH]
            collection.add(
                ids=[chunk.chunk_id for chunk in batch],
                embeddings=vectors[start : start + len(batch)],
                metadatas=[{"doc_id": chunk.doc_id, "index": chunk.index} for chunk in batch],
            )

    @staticmethod
    def _load(collection: Collection, ids: Sequence[str]) -> Vectors:
        """Read the stored vectors of ``ids`` back from Chroma, one row per id in order."""
        if not ids:
            return np.zeros((0, 0), dtype=np.float32)
        result = collection.get(ids=list(ids), include=["embeddings"])
        embeddings = result["embeddings"]
        if embeddings is None:
            msg = "Chroma returned no embeddings"
            raise RetrievalError(msg)
        by_id = dict(zip(result["ids"], embeddings, strict=True))
        missing = [chunk_id for chunk_id in ids if chunk_id not in by_id]
        if missing:
            msg = f"Chroma index lacks {len(missing)} chunks, e.g. {missing[0]}"
            raise RetrievalError(msg)
        return np.asarray([by_id[chunk_id] for chunk_id in ids], dtype=np.float32)


class HybridRetriever:
    """Runs several retrievers and fuses their rankings with reciprocal rank fusion.

    Args:
        retrievers: The retrievers to fuse, typically dense and BM25.
        candidates: Results fetched from each retriever before fusing; at least ``top_k``.
        k: RRF smoothing constant.
    """

    def __init__(
        self, retrievers: Sequence[Retriever], candidates: int = 50, k: int = RRF_K
    ) -> None:
        if not retrievers:
            msg = "HybridRetriever needs at least one retriever"
            raise ValueError(msg)
        self.retrievers = list(retrievers)
        self.candidates = candidates
        self.k = k

    def index(self, chunks: Sequence[Chunk]) -> None:
        """Index ``chunks`` in every retriever."""
        for retriever in self.retrievers:
            retriever.index(chunks)

    def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]:
        """Return the ``top_k`` chunks with the highest fused RRF score, best first."""
        _check_top_k(top_k)
        depth = max(top_k, self.candidates)
        results = [retriever.retrieve(query, depth) for retriever in self.retrievers]
        chunks = {hit.chunk.chunk_id: hit.chunk for hits in results for hit in hits}
        rankings = [[hit.chunk.chunk_id for hit in hits] for hits in results]
        fused = reciprocal_rank_fusion(rankings, self.k)[:top_k]
        return [
            RetrievedChunk(chunks[chunk_id], score, rank)
            for rank, (chunk_id, score) in enumerate(fused, start=1)
        ]


def make_retriever(
    config: PipelineConfig, embedder: Embedder, *, persist_dir: Path | None = None
) -> Retriever:
    """Build the retriever a pipeline config names.

    Args:
        config: Pipeline config; uses ``retriever``.
        embedder: Embedder for dense search; unused by ``bm25``.
        persist_dir: Folder for a persistent Chroma index, or ``None`` for memory.

    Returns:
        The retriever, not yet indexed.
    """
    if config.retriever == "bm25":
        return BM25Retriever()
    dense = DenseRetriever(embedder, persist_dir)
    if config.retriever == "dense":
        return dense
    return HybridRetriever([dense, BM25Retriever()])
