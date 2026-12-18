"""Pick the smoke subset: a small, type-stratified slice of the golden set for CI.

The subset keeps the golden set's mix of question types. Each type gets a share of
``size`` proportional to its count (largest-remainder rounding, ties broken in
`QUESTION_TYPES` order), and at least one question if it has any. Questions are drawn
with a seeded RNG, so the same golden set, size and seed always give the same subset.
The subset is written in golden-set order.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Mapping, Sequence

from ragjury.datagen.schema import QUESTION_TYPES, GoldenQuestion, QuestionType
from ragjury.exceptions import DatasetError

DEFAULT_SMOKE_SIZE = 25
DEFAULT_SMOKE_SEED = 42


def smoke_quotas(counts: Mapping[QuestionType, int], size: int) -> dict[QuestionType, int]:
    """Split ``size`` across question types in proportion to ``counts``.

    Every type that has questions gets at least one.

    Raises:
        DatasetError: If ``size`` is below the number of types present or above the total.
    """
    present = [kind for kind in QUESTION_TYPES if counts.get(kind, 0) > 0]
    total = sum(counts[kind] for kind in present)
    if not present:
        raise DatasetError("the golden set holds no questions")
    if not len(present) <= size <= total:
        msg = f"smoke size must be between {len(present)} and {total}, got {size}"
        raise DatasetError(msg)
    exact = {kind: counts[kind] * size / total for kind in present}
    quotas = {kind: int(exact[kind]) for kind in present}
    # Largest remainder: the leftover seats go to the biggest fractional parts. The sort
    # is stable, so ties keep `QUESTION_TYPES` order. Each seat stays within its count.
    leftover = size - sum(quotas.values())
    for kind in sorted(present, key=lambda k: exact[k] - quotas[k], reverse=True)[:leftover]:
        quotas[kind] += 1
    # Every type present gets at least one question, taken from the largest share.
    for kind in present:
        if quotas[kind] == 0:
            donor = max(present, key=lambda k: quotas[k])
            quotas[donor] -= 1
            quotas[kind] = 1
    return quotas


def smoke_subset(
    questions: Sequence[GoldenQuestion],
    size: int = DEFAULT_SMOKE_SIZE,
    seed: int = DEFAULT_SMOKE_SEED,
) -> list[GoldenQuestion]:
    """Draw a seeded, type-stratified subset of ``questions``, in their original order."""
    counts = Counter(question.type for question in questions)
    quotas = smoke_quotas(counts, size)
    rng = random.Random(seed)
    chosen: set[str] = set()
    for kind in QUESTION_TYPES:
        pool = [question.id for question in questions if question.type == kind]
        chosen.update(rng.sample(pool, quotas.get(kind, 0)))
    return [question for question in questions if question.id in chosen]
