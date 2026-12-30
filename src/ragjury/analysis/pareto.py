"""Find the runs no other run beats on both quality and a cost (dollars or latency).

A run is on the Pareto front when no other run has at least its quality at no more
than its cost, and is strictly better on one of the two. Everything here is pure.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Point:
    """One run on a quality-versus-cost plane.

    Attributes:
        key: The run id.
        cost: Lower is better, e.g. dollars per 100 questions or p95 latency.
        quality: Higher is better, e.g. the correctness pass rate.
    """

    key: str
    cost: float
    quality: float


def dominates(a: Point, b: Point) -> bool:
    """Whether ``a`` is at least as good as ``b`` on both axes and better on one."""
    return (
        a.cost <= b.cost and a.quality >= b.quality and (a.cost < b.cost or a.quality > b.quality)
    )


def pareto_front(points: Sequence[Point]) -> list[Point]:
    """The points no other point dominates, cheapest first.

    Identical points are all on the front, so identical reruns are never hidden.
    """
    front = [p for p in points if not any(dominates(q, p) for q in points)]
    return sorted(front, key=lambda p: (p.cost, -p.quality, p.key))
