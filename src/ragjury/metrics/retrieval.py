"""Retrieval metrics with span-overlap matching.

Gold evidence is a set G of exact text spans, so the metrics do not depend on how the
corpus was chunked. A retrieved chunk *covers* a gold span when both lie in the same
document and their character ranges overlap (half-open ``[start, end)`` ranges). Then,
for the top k results r1…rk of one question:

- **Hit@k**: 1 if any of r1…rk covers a gold span, else 0.
- **Recall@k**: the share of gold spans covered by at least one of r1…rk,
  ``|{g in G covered by r1…rk}| / |G|``.
- **Precision@k**: the share of the k slots holding a chunk that covers a gold span
  (missing results count as misses, so fewer than k results lower it).
- **Reciprocal rank**: ``1 / rank`` of the first chunk that covers a gold span, or 0 when
  none of the top k does. MRR is its mean over questions.
- **nDCG@k**: ``DCG@k / IDCG@k`` with ``DCG@k = sum(rel_i / log2(i + 1))``. A chunk is
  relevant (``rel_i = 1``) when it covers a gold span that no earlier chunk covered, so
  several small chunks over one span earn credit once, like one large chunk would, and
  the score stays within [0, 1]. ``IDCG@k`` ranks ``min(k, |G|)`` relevant chunks first.

Every function is pure. Questions without gold spans (unanswerable or false premise)
have no retrieval score: they are measured by refusal accuracy instead.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


class TextRange(Protocol):
    """Anything with a document id and a character range: a `GoldSpan` or a `Chunk`."""

    @property
    def doc_id(self) -> str:
        """Id of the document."""
        ...

    @property
    def start(self) -> int:
        """Offset of the first character."""
        ...

    @property
    def end(self) -> int:
        """Offset just past the last character."""
        ...


def overlaps(a: TextRange, b: TextRange) -> bool:
    """Whether two ranges lie in the same document and share at least one character."""
    return a.doc_id == b.doc_id and a.start < b.end and b.start < a.end


def _check(gold: Sequence[TextRange], k: int) -> None:
    if k < 1:
        msg = f"k must be at least 1, got {k}"
        raise ValueError(msg)
    if not gold:
        msg = "retrieval metrics need at least one gold span"
        raise ValueError(msg)


def covered_spans(
    ranked: Sequence[TextRange], gold: Sequence[TextRange], k: int
) -> list[frozenset[int]]:
    """For each of the top k chunks, the indexes of the gold spans it covers."""
    _check(gold, k)
    return [
        frozenset(i for i, span in enumerate(gold) if overlaps(chunk, span)) for chunk in ranked[:k]
    ]


def hit_at_k(ranked: Sequence[TextRange], gold: Sequence[TextRange], k: int) -> float:
    """1.0 if any of the top k chunks covers a gold span, else 0.0."""
    return float(any(covered_spans(ranked, gold, k)))


def recall_at_k(ranked: Sequence[TextRange], gold: Sequence[TextRange], k: int) -> float:
    """Share of gold spans covered by at least one of the top k chunks."""
    found = set().union(*covered_spans(ranked, gold, k))
    return len(found) / len(gold)


def precision_at_k(ranked: Sequence[TextRange], gold: Sequence[TextRange], k: int) -> float:
    """Share of the k result slots holding a chunk that covers a gold span."""
    return sum(1 for spans in covered_spans(ranked, gold, k) if spans) / k


def reciprocal_rank(ranked: Sequence[TextRange], gold: Sequence[TextRange], k: int) -> float:
    """``1 / rank`` of the first of the top k chunks that covers a gold span, else 0.0."""
    for rank, spans in enumerate(covered_spans(ranked, gold, k), start=1):
        if spans:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked: Sequence[TextRange], gold: Sequence[TextRange], k: int) -> float:
    """nDCG@k where a chunk is relevant when it covers a gold span not covered before."""
    seen: set[int] = set()
    dcg = 0.0
    for rank, spans in enumerate(covered_spans(ranked, gold, k), start=1):
        if spans - seen:
            dcg += 1.0 / math.log2(rank + 1)
        seen |= spans
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(k, len(gold)) + 1))
    return dcg / ideal


@dataclass(frozen=True)
class RetrievalScores:
    """All retrieval metrics of one question at one k."""

    k: int
    hit: float
    recall: float
    precision: float
    reciprocal_rank: float
    ndcg: float


def score_retrieval(
    ranked: Sequence[TextRange], gold: Sequence[TextRange], k: int
) -> RetrievalScores:
    """Compute every retrieval metric of one question.

    Args:
        ranked: Retrieved chunks, best first.
        gold: The question's gold spans; must not be empty.
        k: Cut-off; only the first k chunks count.

    Raises:
        ValueError: If ``k`` is below 1 or ``gold`` is empty.
    """
    return RetrievalScores(
        k=k,
        hit=hit_at_k(ranked, gold, k),
        recall=recall_at_k(ranked, gold, k),
        precision=precision_at_k(ranked, gold, k),
        reciprocal_rank=reciprocal_rank(ranked, gold, k),
        ndcg=ndcg_at_k(ranked, gold, k),
    )


def mean_scores(scores: Sequence[RetrievalScores]) -> RetrievalScores:
    """Average per-question scores; the mean reciprocal rank is MRR.

    Raises:
        ValueError: If ``scores`` is empty or mixes different k.
    """
    if not scores:
        msg = "no scores to average"
        raise ValueError(msg)
    ks = {score.k for score in scores}
    if len(ks) > 1:
        msg = f"cannot average scores at different k: {sorted(ks)}"
        raise ValueError(msg)
    n = len(scores)
    return RetrievalScores(
        k=scores[0].k,
        hit=sum(s.hit for s in scores) / n,
        recall=sum(s.recall for s in scores) / n,
        precision=sum(s.precision for s in scores) / n,
        reciprocal_rank=sum(s.reciprocal_rank for s in scores) / n,
        ndcg=sum(s.ndcg for s in scores) / n,
    )
