"""Retrieval metrics: hand-computed fixtures and properties."""

from __future__ import annotations

import math
from dataclasses import dataclass

import pytest
from hypothesis import given
from hypothesis import strategies as st

from ragjury.datagen.schema import GoldSpan
from ragjury.metrics.retrieval import (
    RetrievalScores,
    hit_at_k,
    mean_scores,
    ndcg_at_k,
    overlaps,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    score_retrieval,
)
from ragjury.pipeline.chunkers import Chunk


@dataclass(frozen=True)
class R:
    """A bare text range for fixtures."""

    doc_id: str
    start: int
    end: int


def chunk(doc_id: str, start: int, end: int, index: int = 0) -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}#chunk_{index}",
        doc_id=doc_id,
        index=index,
        text="x" * (end - start),
        start=start,
        end=end,
        heading_path=(),
        token_count=1,
    )


GOLD = [R("a.md", 100, 200)]
MISS = R("a.md", 0, 50)
HIT = R("a.md", 150, 250)
OTHER_DOC = R("b.md", 100, 200)


# --- overlap ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        (R("a.md", 0, 10), R("a.md", 5, 15), True),
        (R("a.md", 0, 10), R("a.md", 10, 20), False),  # touching ends share no character
        (R("a.md", 0, 10), R("a.md", 9, 20), True),  # one shared character
        (R("a.md", 0, 100), R("a.md", 40, 60), True),  # containment
        (R("a.md", 0, 10), R("b.md", 0, 10), False),  # same range, other document
    ],
)
def test_overlap(a: R, b: R, expected: bool) -> None:
    assert overlaps(a, b) is expected
    assert overlaps(b, a) is expected


def test_real_chunks_and_gold_spans_work_together() -> None:
    span = GoldSpan(doc_id="a.md", start=10, end=20, text="x" * 10)
    assert recall_at_k([chunk("a.md", 0, 15)], [span], k=1) == 1.0
    assert recall_at_k([chunk("a.md", 20, 40)], [span], k=1) == 0.0


# --- hand-computed fixtures ---------------------------------------------------------


def test_gold_at_rank_two_gives_rr_half() -> None:
    assert reciprocal_rank([MISS, HIT, HIT], GOLD, k=5) == 0.5


def test_mrr_with_no_hit_is_zero() -> None:
    assert reciprocal_rank([MISS, OTHER_DOC], GOLD, k=5) == 0.0
    assert mean_scores([score_retrieval([MISS], GOLD, k=5)]).reciprocal_rank == 0.0


def test_hit_beyond_k_does_not_count() -> None:
    ranked = [MISS, MISS, HIT]
    assert hit_at_k(ranked, GOLD, k=2) == 0.0
    assert reciprocal_rank(ranked, GOLD, k=2) == 0.0
    assert hit_at_k(ranked, GOLD, k=3) == 1.0
    assert reciprocal_rank(ranked, GOLD, k=3) == pytest.approx(1 / 3)


def test_recall_counts_gold_spans_not_chunks() -> None:
    gold = [R("a.md", 0, 10), R("a.md", 100, 110), R("b.md", 0, 10), R("b.md", 50, 60)]
    ranked = [R("a.md", 5, 105), R("a.md", 0, 3), R("c.md", 0, 10)]  # first covers two
    assert recall_at_k(ranked, gold, k=3) == 0.5
    assert recall_at_k(ranked, gold, k=1) == 0.5


def test_precision_counts_slots_and_missing_results() -> None:
    assert precision_at_k([HIT, MISS, HIT, MISS], GOLD, k=4) == 0.5
    assert precision_at_k([HIT], GOLD, k=5) == 0.2  # only one result for five slots


def test_ndcg_fixtures() -> None:
    two = [R("a.md", 0, 10), R("a.md", 100, 110)]
    first = R("a.md", 0, 5)
    second = R("a.md", 100, 105)
    ideal = 1 + 1 / math.log2(3)
    assert ndcg_at_k([first, second, MISS], two, k=3) == pytest.approx(1.0)
    assert ndcg_at_k([R("z.md", 0, 1), first, second], two, k=3) == pytest.approx(
        (1 / math.log2(3) + 1 / math.log2(4)) / ideal
    )
    assert ndcg_at_k([R("a.md", 20, 90), OTHER_DOC], two, k=2) == 0.0


def test_ndcg_credits_each_gold_span_once() -> None:
    # Three small chunks inside one gold span score like one chunk covering it.
    small = [R("a.md", 100, 120), R("a.md", 120, 140), R("a.md", 140, 160)]
    assert ndcg_at_k(small, GOLD, k=3) == 1.0
    assert ndcg_at_k([MISS, *small], GOLD, k=4) == pytest.approx(1 / math.log2(3))


def test_one_chunk_covering_every_gold_span_is_ideal_for_recall() -> None:
    gold = [R("a.md", 0, 10), R("a.md", 20, 30)]
    big = R("a.md", 0, 100)
    assert recall_at_k([big], gold, k=5) == 1.0
    assert ndcg_at_k([big], gold, k=5) == pytest.approx(1 / (1 + 1 / math.log2(3)))


def test_same_answer_scores_equal_across_chunk_sizes() -> None:
    gold = [R("a.md", 300, 340)]
    small = [R("a.md", 0, 100), R("a.md", 300, 400)]
    large = [R("a.md", 0, 1000)]
    assert recall_at_k(small, gold, k=5) == recall_at_k(large, gold, k=5) == 1.0


def test_score_retrieval_bundles_every_metric() -> None:
    scores = score_retrieval([MISS, HIT], GOLD, k=2)
    assert scores == RetrievalScores(
        k=2,
        hit=1.0,
        recall=1.0,
        precision=0.5,
        reciprocal_rank=0.5,
        ndcg=pytest.approx(1 / math.log2(3)),  # type: ignore[arg-type]
    )


def test_mean_scores_gives_mrr() -> None:
    per_question = [
        score_retrieval([HIT], GOLD, k=5),  # RR 1
        score_retrieval([MISS, HIT], GOLD, k=5),  # RR 0.5
        score_retrieval([MISS], GOLD, k=5),  # RR 0
    ]
    mean = mean_scores(per_question)
    assert mean.reciprocal_rank == pytest.approx(0.5)
    assert mean.hit == pytest.approx(2 / 3)
    assert mean.k == 5


# --- errors -------------------------------------------------------------------------


@pytest.mark.parametrize("k", [0, -1])
def test_k_must_be_positive(k: int) -> None:
    with pytest.raises(ValueError, match="k must be at least 1"):
        recall_at_k([HIT], GOLD, k=k)


def test_questions_without_gold_spans_have_no_retrieval_score() -> None:
    with pytest.raises(ValueError, match="at least one gold span"):
        score_retrieval([HIT], [], k=5)


def test_mean_scores_rejects_empty_and_mixed_k() -> None:
    with pytest.raises(ValueError, match="no scores"):
        mean_scores([])
    with pytest.raises(ValueError, match="different k"):
        mean_scores([score_retrieval([HIT], GOLD, k=1), score_retrieval([HIT], GOLD, k=5)])


# --- properties ---------------------------------------------------------------------

ranges = st.builds(
    lambda doc, start, length: R(doc, start, start + length),
    st.sampled_from(["a.md", "b.md"]),
    st.integers(0, 200),
    st.integers(1, 60),
)


@given(
    ranked=st.lists(ranges, max_size=12),
    gold=st.lists(ranges, min_size=1, max_size=5),
    k=st.integers(1, 12),
)
def test_metrics_stay_in_range_and_agree(ranked: list[R], gold: list[R], k: int) -> None:
    s = score_retrieval(ranked, gold, k)
    for value in (s.hit, s.recall, s.precision, s.reciprocal_rank, s.ndcg):
        assert 0.0 <= value <= 1.0 + 1e-12
    assert (s.hit == 1.0) == (s.reciprocal_rank > 0) == (s.recall > 0) == (s.ndcg > 0)
    assert s.hit in (0.0, 1.0)


@given(
    ranked=st.lists(ranges, max_size=12),
    gold=st.lists(ranges, min_size=1, max_size=5),
    k=st.integers(1, 11),
)
def test_recall_and_hit_never_drop_as_k_grows(ranked: list[R], gold: list[R], k: int) -> None:
    assert recall_at_k(ranked, gold, k) <= recall_at_k(ranked, gold, k + 1)
    assert hit_at_k(ranked, gold, k) <= hit_at_k(ranked, gold, k + 1)
