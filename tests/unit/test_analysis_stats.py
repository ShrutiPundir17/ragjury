"""Tests for bootstrap confidence intervals and the paired permutation test."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from ragjury.analysis.stats import (
    bootstrap_ci,
    pair_by_question,
    paired_permutation_test,
)

scores = st.lists(st.floats(min_value=0, max_value=1, allow_nan=False), min_size=1, max_size=60)


# --- bootstrap -------------------------------------------------------------------------------


@settings(max_examples=60, deadline=None)
@given(scores)
def test_ci_contains_the_mean(values: list[float]) -> None:
    ci = bootstrap_ci(values, resamples=200)
    assert ci.low <= ci.mean <= ci.high
    assert ci.mean == pytest.approx(float(np.mean(values)))
    assert min(values) <= ci.low and ci.high <= max(values)
    assert ci.n == len(values) and ci.confidence == 0.95


def test_ci_is_reproducible_and_seeded() -> None:
    values = [i / 37 for i in range(37)]  # continuous, so bounds differ between seeds
    assert bootstrap_ci(values) == bootstrap_ci(values)
    assert bootstrap_ci(values, seed=1) != bootstrap_ci(values, seed=2)


def test_ci_width_follows_theory() -> None:
    # 100 pass/fail scores at p=0.5: the standard error is 0.05, so a 95% CI is about ±0.098.
    values = [1.0, 0.0] * 50
    ci = bootstrap_ci(values, resamples=4000)
    assert ci.mean == 0.5
    assert ci.high - ci.low == pytest.approx(2 * 1.96 * 0.05, abs=0.02)
    narrow = bootstrap_ci(values, confidence=0.5, resamples=4000)
    assert narrow.high - narrow.low < ci.high - ci.low


def test_ci_of_constant_values_is_a_point() -> None:
    ci = bootstrap_ci([0.7] * 10)
    assert (ci.low, ci.mean, ci.high) == (0.7, 0.7, 0.7)
    assert bootstrap_ci([0.3]).low == 0.3


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"values": []}, "non-empty"),
        ({"values": [0.5, float("nan")]}, "finite"),
        ({"values": [0.5], "resamples": 0}, "resamples"),
        ({"values": [0.5], "confidence": 1.0}, "confidence"),
    ],
)
def test_ci_rejects_bad_input(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        bootstrap_ci(**kwargs)  # type: ignore[arg-type]


# --- permutation test ------------------------------------------------------------------------


def test_exact_p_value_matches_hand_enumeration() -> None:
    baseline = [0.0, 0.0, 0.0]
    candidate = [1.0, 1.0, 1.0]
    # Of the 8 sign patterns, only all-plus and all-minus reach |mean| = 1.
    result = paired_permutation_test(baseline, candidate)
    assert result.exact and result.n == 3
    assert result.mean_difference == 1.0
    assert result.p_value == pytest.approx(2 / 8)
    assert paired_permutation_test(baseline, candidate, alternative="greater").p_value == 1 / 8
    assert paired_permutation_test(baseline, candidate, alternative="less").p_value == 1.0


def test_exact_p_value_for_mixed_differences() -> None:
    diffs = [0.5, -0.25, 1.0, 0.0, 0.75]
    result = paired_permutation_test([0.0] * 5, diffs)
    observed = abs(sum(diffs) / 5)
    patterns = list(itertools.product((1, -1), repeat=5))
    expected = sum(
        abs(sum(s * d for s, d in zip(signs, diffs, strict=True)) / 5) >= observed - 1e-12
        for signs in patterns
    ) / len(patterns)
    assert result.exact and result.p_value == pytest.approx(expected)


def test_identical_runs_are_not_different() -> None:
    values = [0.2, 0.9, 1.0, 0.0] * 10
    result = paired_permutation_test(values, values)
    assert result.mean_difference == 0 and result.p_value == 1.0


def test_a_real_drop_is_significant_and_noise_is_not() -> None:
    rng = np.random.default_rng(0)
    baseline = rng.uniform(0.5, 1.0, size=100)
    dropped = baseline - 0.1 + rng.normal(0, 0.05, size=100)
    result = paired_permutation_test(list(baseline), list(dropped), alternative="less")
    assert not result.exact and result.mean_difference == pytest.approx(-0.1, abs=0.02)
    assert result.p_value < 0.001
    assert result.p_value > 0  # the observed pattern is counted once
    noisy = baseline + rng.normal(0, 0.05, size=100)
    assert paired_permutation_test(list(baseline), list(noisy)).p_value > 0.05


def test_permutation_is_reproducible() -> None:
    a, b = [0.1 * i for i in range(30)], [0.1 * i + 0.05 for i in range(30)]
    assert paired_permutation_test(a, b) == paired_permutation_test(a, b)


@settings(max_examples=60, deadline=None)
@given(st.data())
def test_p_values_are_probabilities_and_two_sided_is_larger(data: st.DataObject) -> None:
    baseline = data.draw(scores)
    candidate = data.draw(
        st.lists(st.floats(0, 1, allow_nan=False), min_size=len(baseline), max_size=len(baseline))
    )
    two = paired_permutation_test(baseline, candidate, permutations=500)
    less = paired_permutation_test(baseline, candidate, alternative="less", permutations=500)
    greater = paired_permutation_test(baseline, candidate, alternative="greater", permutations=500)
    for result in (two, less, greater):
        assert 0 < result.p_value <= 1
    assert two.p_value >= min(less.p_value, greater.p_value) - 1e-9


@pytest.mark.parametrize(
    ("baseline", "candidate", "kwargs", "message"),
    [
        ([], [], {}, "non-empty"),
        ([0.1], [0.1, 0.2], {}, "differ in length"),
        ([0.1], [float("inf")], {}, "finite"),
        ([0.1], [0.2], {"permutations": 0}, "permutations"),
        ([0.1], [0.2], {"alternative": "sideways"}, "alternative"),
    ],
)
def test_permutation_rejects_bad_input(
    baseline: list[float], candidate: list[float], kwargs: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        paired_permutation_test(baseline, candidate, **kwargs)  # type: ignore[arg-type]


# --- pairing ---------------------------------------------------------------------------------


def test_pair_by_question_keeps_questions_scored_in_both() -> None:
    baseline = {"q3": 0.5, "q1": 1.0, "q2": None, "q4": 0.0}
    candidate = {"q1": 0.0, "q2": 1.0, "q3": 0.25, "q5": 1.0}
    assert pair_by_question(baseline, candidate) == (["q1", "q3"], [1.0, 0.5], [0.0, 0.25])
    assert pair_by_question({}, candidate) == ([], [], [])
