"""Agreement between two scorers of the same items: pure functions over paired scores.

Used to cross-check the judge against RAGAS, and later against human labels. Every
function takes two equally long sequences, where position ``i`` in both is the same item.
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def _check_pairs(xs: Sequence[float], ys: Sequence[float]) -> None:
    if len(xs) != len(ys):
        msg = f"paired scores differ in length: {len(xs)} and {len(ys)}"
        raise ValueError(msg)
    if not xs:
        raise ValueError("no paired scores")
    if not all(math.isfinite(v) for v in (*xs, *ys)):
        raise ValueError("paired scores must be finite numbers")


def mean_absolute_difference(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Return the mean of ``|x - y|`` over the pairs.

    Raises:
        ValueError: If the sequences are empty, differ in length or hold NaN or infinity.
    """
    _check_pairs(xs, ys)
    return sum(abs(x - y) for x, y in zip(xs, ys, strict=True)) / len(xs)


def share_within(xs: Sequence[float], ys: Sequence[float], tolerance: float) -> float:
    """Return the share of pairs whose scores differ by at most ``tolerance``.

    Raises:
        ValueError: If ``tolerance`` is negative, or the pairs are invalid.
    """
    if tolerance < 0:
        raise ValueError("tolerance must not be negative")
    _check_pairs(xs, ys)
    # A tiny slack keeps 0.9 vs 0.7 "within 0.2" despite floating-point rounding.
    close = sum(abs(x - y) <= tolerance + 1e-9 for x, y in zip(xs, ys, strict=True))
    return close / len(xs)


def pearson(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Return Pearson's correlation, or ``None`` when either side is constant.

    A constant side has no variance, so no correlation is defined; returning ``None``
    keeps that distinct from a real correlation of 0.

    Raises:
        ValueError: If the pairs are invalid.
    """
    _check_pairs(xs, ys)
    n = len(xs)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    dx = [x - mean_x for x in xs]
    dy = [y - mean_y for y in ys]
    sxx = sum(d * d for d in dx)
    syy = sum(d * d for d in dy)
    # Square roots taken apart: sxx * syy can underflow to 0 for tiny but distinct values.
    denominator = math.sqrt(sxx) * math.sqrt(syy)
    if denominator == 0:
        return None
    r = sum(a * b for a, b in zip(dx, dy, strict=True)) / denominator
    return max(-1.0, min(1.0, r))


def spearman(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Return Spearman's rank correlation (ties get their average rank), or ``None``.

    Raises:
        ValueError: If the pairs are invalid.
    """
    _check_pairs(xs, ys)
    return pearson(_ranks(xs), _ranks(ys))


def _ranks(values: Sequence[float]) -> list[float]:
    """Return 1-based ranks, giving tied values the mean of the ranks they span."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and values[order[end + 1]] == values[order[start]]:
            end += 1
        mean_rank = (start + end) / 2 + 1
        for position in range(start, end + 1):
            ranks[order[position]] = mean_rank
        start = end + 1
    return ranks
