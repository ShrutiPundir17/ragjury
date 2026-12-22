"""Tests for agreement statistics between two scorers."""

from __future__ import annotations

import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from ragjury.metrics.agreement import (
    _ranks,
    mean_absolute_difference,
    pearson,
    share_within,
    spearman,
)


def test_mean_absolute_difference() -> None:
    assert mean_absolute_difference([1.0, 0.5, 0.0], [0.5, 0.5, 1.0]) == pytest.approx(0.5)
    assert mean_absolute_difference([0.3], [0.3]) == 0


def test_share_within_counts_the_boundary_as_close() -> None:
    # 0.9 - 0.7 is 0.20000000000000007 in floating point: still "within 0.2".
    assert share_within([0.9, 1.0, 0.0], [0.7, 0.5, 0.0], 0.2) == pytest.approx(2 / 3)
    assert share_within([1.0], [0.0], 0) == 0
    with pytest.raises(ValueError, match="negative"):
        share_within([1.0], [1.0], -0.1)


def test_pearson_known_values() -> None:
    assert pearson([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0)
    assert pearson([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert pearson([1, 2, 3, 4], [1, 3, 2, 4]) == pytest.approx(0.8)


def test_pearson_is_undefined_for_a_constant_side() -> None:
    assert pearson([1, 1, 1], [0, 0.5, 1]) is None
    assert pearson([0, 0.5, 1], [1, 1, 1]) is None
    assert spearman([0.5], [0.2]) is None


def test_pearson_survives_tiny_values() -> None:
    # Found by Hypothesis: sxx * syy underflowed to 0 and divided by zero.
    assert pearson([0.0, 6.5e-147], [0.0, 1.0]) == pytest.approx(1.0)


def test_spearman_uses_ranks_and_averages_ties() -> None:
    assert _ranks([10, 20, 20, 5]) == [2.0, 3.5, 3.5, 1.0]
    # Monotonic but not linear: rank correlation is perfect, Pearson is not.
    xs, ys = [1, 2, 3, 4], [1, 10, 100, 1000]
    assert spearman(xs, ys) == pytest.approx(1.0)
    assert pearson(xs, ys) < 0.99  # type: ignore[operator]


@pytest.mark.parametrize(
    ("xs", "ys", "message"),
    [
        ([], [], "no paired scores"),
        ([1.0], [1.0, 2.0], "differ in length"),
        ([math.nan], [1.0], "finite"),
        ([1.0], [math.inf], "finite"),
    ],
)
def test_invalid_pairs_are_rejected(xs: list[float], ys: list[float], message: str) -> None:
    for function in (mean_absolute_difference, pearson, spearman):
        with pytest.raises(ValueError, match=message):
            function(xs, ys)


scores = st.lists(st.floats(0, 1), min_size=2, max_size=30)


@given(scores, st.data())
def test_correlations_stay_in_range_and_are_symmetric(xs: list[float], data: st.DataObject) -> None:
    ys = data.draw(st.lists(st.floats(0, 1), min_size=len(xs), max_size=len(xs)))
    for function in (pearson, spearman):
        r = function(xs, ys)
        assert r is None or -1 <= r <= 1
        assert r == function(ys, xs) or (r is not None and function(ys, xs) == pytest.approx(r))
    assert 0 <= mean_absolute_difference(xs, ys) <= 1
    assert 0 <= share_within(xs, ys, 0.2) <= 1
