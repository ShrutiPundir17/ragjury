"""Tests for the Pareto front."""

from __future__ import annotations

from hypothesis import given
from hypothesis import strategies as st

from ragjury.analysis.pareto import Point, dominates, pareto_front


def test_dominates_needs_one_strict_gain() -> None:
    assert dominates(Point("a", 1, 0.9), Point("b", 2, 0.9))
    assert dominates(Point("a", 1, 0.9), Point("b", 1, 0.8))
    assert not dominates(Point("a", 1, 0.9), Point("b", 1, 0.9))
    assert not dominates(Point("a", 1, 0.8), Point("b", 2, 0.9))


def test_front_is_cheapest_first_and_keeps_identical_points() -> None:
    points = [
        Point("dear-best", 4, 0.95),
        Point("cheap", 1, 0.70),
        Point("beaten", 3, 0.80),
        Point("mid", 2, 0.85),
        Point("mid-again", 2, 0.85),
    ]
    assert [p.key for p in pareto_front(points)] == ["cheap", "mid", "mid-again", "dear-best"]
    assert pareto_front([]) == []


values = st.floats(min_value=0, max_value=10, allow_nan=False)


@given(st.lists(st.tuples(values, values), max_size=12))
def test_front_points_are_undominated_and_the_rest_dominated(
    pairs: list[tuple[float, float]],
) -> None:
    points = [Point(f"p{i}", cost, quality) for i, (cost, quality) in enumerate(pairs)]
    front = pareto_front(points)
    keys = {p.key for p in front}
    for point in points:
        beaten = any(dominates(other, point) for other in points)
        assert (point.key in keys) == (not beaten)
