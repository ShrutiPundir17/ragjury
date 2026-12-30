"""Compare two runs: per-metric changes, their significance and the config differences.

Each gated metric is compared on the questions both runs scored. The change is run B minus
run A, with a percentile bootstrap 95% CI over the paired per-question differences and a
two-sided paired permutation test, so a change is called better or worse only when it is
significant. Every function here is pure; the dashboard's Compare page draws the results.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from ragjury.analysis.stats import (
    ConfidenceInterval,
    bootstrap_ci,
    pair_by_question,
    paired_permutation_test,
)
from ragjury.gate.check import live_latencies
from ragjury.gate.config import GATED_METRICS
from ragjury.gate.snapshot import RunSnapshot

Verdict = Literal["better", "worse", "no significant change", "not comparable"]

DEFAULT_ALPHA = 0.05


@dataclass(frozen=True, slots=True)
class MetricDelta:
    """How one metric changed from run A to run B.

    Attributes:
        metric: Gated metric name, e.g. ``recall``.
        a: Run A's mean with its bootstrap CI over every question it scored, if any.
        b: The same for run B.
        paired: Questions both runs scored.
        change: Mean of B minus A over the paired questions, with its bootstrap CI.
        p_value: Two-sided paired permutation test of the change.
        verdict: ``better`` or ``worse`` when p < alpha, else ``no significant change``;
            ``not comparable`` when no question was scored in both runs.
    """

    metric: str
    a: ConfidenceInterval | None
    b: ConfidenceInterval | None
    paired: int
    change: ConfidenceInterval | None
    p_value: float | None
    verdict: Verdict


@dataclass(frozen=True, slots=True)
class LatencyDelta:
    """p95 latency of the answers really generated in each run, in ms.

    ``None`` for a run whose answers mostly came from the LLM cache; ``change`` is relative
    (B / A - 1) and needs both.
    """

    a: float | None
    b: float | None
    change: float | None


def _values(snapshot: RunSnapshot, metric: str) -> dict[str, float | None]:
    return {qid: getattr(q, metric) for qid, q in snapshot.questions.items()}


def _ci(values: Sequence[float | None]) -> ConfidenceInterval | None:
    present = [v for v in values if v is not None]
    return bootstrap_ci(present) if present else None


def compare_metric(
    metric: str, a: RunSnapshot, b: RunSnapshot, alpha: float = DEFAULT_ALPHA
) -> MetricDelta:
    """Compare one gated metric of run ``b`` against run ``a``."""
    a_values, b_values = _values(a, metric), _values(b, metric)
    _, before, after = pair_by_question(a_values, b_values)
    a_ci, b_ci = _ci(list(a_values.values())), _ci(list(b_values.values()))
    if not before:
        return MetricDelta(metric, a_ci, b_ci, 0, None, None, "not comparable")
    diffs = (np.asarray(after) - np.asarray(before)).tolist()
    change = bootstrap_ci(diffs)
    p_value = paired_permutation_test(before, after).p_value
    verdict: Verdict = "no significant change"
    if p_value < alpha and change.mean != 0:
        verdict = "better" if change.mean > 0 else "worse"
    return MetricDelta(metric, a_ci, b_ci, len(before), change, p_value, verdict)


def compare_runs(
    a: RunSnapshot,
    b: RunSnapshot,
    alpha: float = DEFAULT_ALPHA,
    metrics: Sequence[str] = GATED_METRICS,
) -> list[MetricDelta]:
    """`compare_metric` for each of ``metrics``, in order."""
    return [compare_metric(metric, a, b, alpha) for metric in metrics]


def compare_latency(a: RunSnapshot, b: RunSnapshot) -> LatencyDelta:
    """p95 latency of each run's generated answers and its relative change."""

    def p95(snapshot: RunSnapshot) -> float | None:
        live = live_latencies(snapshot)
        return None if live is None else float(np.percentile(live, 95))

    a_p95, b_p95 = p95(a), p95(b)
    change = None if a_p95 is None or b_p95 is None or a_p95 <= 0 else b_p95 / a_p95 - 1
    return LatencyDelta(a_p95, b_p95, change)


def comparison_notes(a: RunSnapshot, b: RunSnapshot) -> list[str]:
    """What makes the two runs' scores less comparable, in plain words."""
    notes = []
    if a.judge_model != b.judge_model:
        notes.append(
            f"Run A was judged by {a.judge_model or 'nobody'} and run B by "
            f"{b.judge_model or 'nobody'}, so judge scores may not be comparable."
        )
    if a.dataset_hash != b.dataset_hash:
        shared = len(a.questions.keys() & b.questions.keys())
        notes.append(f"Different golden-set files: compared on the {shared} questions they share.")
    if a.corpus_hash != b.corpus_hash:
        notes.append("The runs used different corpora.")
    if a.k != b.k:
        notes.append(f"Recall is at k = {a.k} in run A and k = {b.k} in run B.")
    return notes


def _flatten(config: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in config.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            flat.update(_flatten(value, f"{name}."))
        else:
            flat[name] = value
    return flat


def config_rows(a_json: str, b_json: str) -> list[tuple[str, Any, Any]]:
    """Every setting of two stored configs as ``(setting, A, B)``, nested keys dotted.

    A setting only one config has is ``None`` in the other. Rows keep the first config's
    order, then settings only the second has.
    """
    a, b = _flatten(json.loads(a_json)), _flatten(json.loads(b_json))
    keys = list(a) + [key for key in b if key not in a]
    return [(key, a.get(key), b.get(key)) for key in keys]


def config_diff(
    a_json: str, b_json: str, ignore: Sequence[str] = ("name",)
) -> list[tuple[str, Any, Any]]:
    """The `config_rows` whose values differ, leaving out ``ignore`` (the config's name)."""
    return [row for row in config_rows(a_json, b_json) if row[1] != row[2] and row[0] not in ignore]
