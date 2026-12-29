"""Statistics for comparing runs: bootstrap confidence intervals and a paired permutation test.

Both resample over questions, the unit of the golden set, with a fixed seed so a report
can be reproduced exactly.

- `bootstrap_ci`: the percentile bootstrap 95% CI of a metric's mean (1,000 resamples).
- `paired_permutation_test`: whether two runs on the same questions differ. Under the null
  hypothesis the two scores of a question are exchangeable, so each per-question difference
  is equally likely to have either sign; the p-value is the share of random sign flips whose
  mean difference is at least as extreme as the observed one. With few questions every
  sign pattern is enumerated, which gives the exact p-value.
- `pair_by_question`: line two runs' per-question scores up by question id.

All functions are pure. Inputs must be finite numbers; ``None`` (a judge error) is the
caller's to drop, never a zero.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

DEFAULT_RESAMPLES = 1000
DEFAULT_PERMUTATIONS = 10_000
DEFAULT_CONFIDENCE = 0.95
DEFAULT_SEED = 42

Alternative = Literal["two-sided", "less", "greater"]


@dataclass(frozen=True, slots=True)
class ConfidenceInterval:
    """A mean with its bootstrap confidence interval.

    Attributes:
        mean: The observed mean.
        low: Lower bound.
        high: Upper bound.
        n: Number of values (questions).
        confidence: The interval's confidence level, e.g. 0.95.
    """

    mean: float
    low: float
    high: float
    n: int
    confidence: float


@dataclass(frozen=True, slots=True)
class PermutationResult:
    """A paired permutation test between two runs.

    Attributes:
        mean_difference: Mean of ``candidate - baseline`` over the paired questions.
        p_value: Probability, under no real difference, of a mean difference at least this
            extreme in the direction of ``alternative``.
        n: Paired questions.
        alternative: ``two-sided``, ``less`` (candidate lower) or ``greater``.
        exact: Whether every sign pattern was enumerated.
    """

    mean_difference: float
    p_value: float
    n: int
    alternative: Alternative
    exact: bool


def _as_array(values: Sequence[float], name: str) -> NDArray[np.float64]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty sequence of numbers")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must hold finite numbers only")
    return array


def bootstrap_ci(
    values: Sequence[float],
    *,
    resamples: int = DEFAULT_RESAMPLES,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = DEFAULT_SEED,
) -> ConfidenceInterval:
    """The percentile bootstrap confidence interval of the mean of ``values``.

    Raises:
        ValueError: If ``values`` is empty or not finite, ``resamples`` is below 1 or
            ``confidence`` is not strictly between 0 and 1.
    """
    array = _as_array(values, "values")
    if resamples < 1:
        raise ValueError("resamples must be at least 1")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, array.size, size=(resamples, array.size))
    means = array[picks].mean(axis=1)
    tail = (1 - confidence) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    lowest, highest = float(array.min()), float(array.max())
    mean = min(max(float(array.mean()), lowest), highest)
    # Floating-point rounding can put a bound a hair past the mean or the data's range.
    return ConfidenceInterval(
        mean=mean,
        low=max(min(float(low), mean), lowest),
        high=min(max(float(high), mean), highest),
        n=int(array.size),
        confidence=confidence,
    )


def paired_permutation_test(
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    alternative: Alternative = "two-sided",
    permutations: int = DEFAULT_PERMUTATIONS,
    seed: int = DEFAULT_SEED,
) -> PermutationResult:
    """Test whether ``candidate`` differs from ``baseline`` on the same questions.

    The two sequences are paired by position. When ``2 ** n`` is at most ``permutations``,
    every sign pattern is enumerated and the p-value is exact; otherwise ``permutations``
    random sign flips are drawn, and the observed pattern is counted once so the p-value
    is never 0.

    Raises:
        ValueError: If the sequences are empty, not finite or of different lengths, or
            ``permutations`` is below 1.
    """
    a = _as_array(baseline, "baseline")
    b = _as_array(candidate, "candidate")
    if a.size != b.size:
        raise ValueError(f"paired runs differ in length: {a.size} and {b.size}")
    if permutations < 1:
        raise ValueError("permutations must be at least 1")
    diffs = b - a
    observed = float(diffs.mean())
    n = int(diffs.size)
    exact = 2**n <= permutations
    if exact:
        signs = np.array(list(itertools.product((1.0, -1.0), repeat=n)))
    else:
        rng = np.random.default_rng(seed)
        signs = rng.choice(np.array([1.0, -1.0]), size=(permutations, n))
    flipped = (signs * diffs).mean(axis=1)
    # A tolerance keeps ties tied despite floating-point summation order.
    tolerance = 1e-12 * max(1.0, float(np.abs(diffs).max()))
    if alternative == "two-sided":
        hits = np.abs(flipped) >= abs(observed) - tolerance
    elif alternative == "less":
        hits = flipped <= observed + tolerance
    elif alternative == "greater":
        hits = flipped >= observed - tolerance
    else:
        raise ValueError(f"alternative must be two-sided, less or greater, not {alternative!r}")
    count = int(hits.sum())
    p_value = count / len(flipped) if exact else (count + 1) / (len(flipped) + 1)
    return PermutationResult(
        mean_difference=observed,
        p_value=min(1.0, p_value),
        n=n,
        alternative=alternative,
        exact=exact,
    )


def pair_by_question(
    baseline: Mapping[str, float | None], candidate: Mapping[str, float | None]
) -> tuple[list[str], list[float], list[float]]:
    """Line two runs' per-question scores up, keeping questions scored in both.

    A question missing from either run, or ``None`` in either (a judge error), is left out.

    Returns:
        The kept question ids, in sorted order, and the two runs' scores for them.
    """
    pairs = [
        (qid, a, b)
        for qid, a in sorted(baseline.items())
        if a is not None and (b := candidate.get(qid)) is not None
    ]
    return [q for q, _, _ in pairs], [a for _, a, _ in pairs], [b for _, _, b in pairs]
