"""The quality gate: does a run meet the floors, and did it regress against the baseline?

For each metric in ``gate.yaml``:

- **Floor:** the run fails if its mean is below the metric's floor. Always applied.
- **Drop:** on the questions the run shares with the baseline, the run fails if the mean
  dropped by more than ``max_drop`` *and* a paired permutation test finds the drop
  significant (p < ``alpha``). This needs at least ``min_questions_for_test`` shared
  questions; with fewer (the 25-question smoke set on PRs) such a drop is a warning, shown
  with its confidence interval, and only the floors can fail.
- **Latency:** the run fails if its p95 latency rose by more than ``max_increase``
  (a warning on the smoke set). Answers from the LLM cache have no real latency, so the
  check is skipped when most answers in either run were cached.

A metric the run has no scores for (e.g. an unjudged run) fails: the gate never passes
what it could not measure. Everything here is pure; `render_markdown` writes the report.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

import numpy as np

from ragjury.analysis.stats import (
    ConfidenceInterval,
    bootstrap_ci,
    pair_by_question,
    paired_permutation_test,
)
from ragjury.gate.config import METRIC_NAMES

if TYPE_CHECKING:
    from ragjury.gate.config import GateConfig, GatedMetric, LatencyRule
    from ragjury.gate.snapshot import RunSnapshot

Status = Literal["pass", "warn", "fail", "skip"]
Rule = Literal["full", "floors only"]
_MIN_LIVE_SHARE = 0.5
_MIN_LATENCIES = 5
_ICON = {"pass": "✅ pass", "warn": "⚠️ warning", "fail": "❌ fail", "skip": "⚪ skipped"}


@dataclass(frozen=True, slots=True)
class MetricCheck:
    """The gate's verdict on one metric.

    Attributes:
        metric: The metric's key, e.g. ``recall`` or ``latency_p95``.
        status: ``pass``, ``warn``, ``fail`` or ``skip``.
        reason: Why, in a sentence.
        value: The run's mean with its 95% CI, over all its scored questions.
        floor: The floor, if the metric has one.
        baseline: The baseline's mean on the shared questions.
        candidate: The run's mean on the same shared questions.
        change: ``candidate - baseline`` (relative for latency).
        max_drop: The allowed drop (or rise, for latency).
        p_value: One-sided p-value of the drop.
        paired: Shared questions compared.
    """

    metric: str
    status: Status
    reason: str
    value: ConfidenceInterval | None = None
    floor: float | None = None
    baseline: float | None = None
    candidate: float | None = None
    change: float | None = None
    max_drop: float | None = None
    p_value: float | None = None
    paired: int = 0


@dataclass(frozen=True, slots=True)
class GateReport:
    """The gate's result for one run.

    Attributes:
        run: The checked run.
        baseline: The baseline run.
        rule: ``full``, or ``floors only`` when too few questions are shared to test drops.
        alpha: Significance level.
        checks: One per metric, then latency.
        notes: Differences between the runs that affect comparability.
    """

    run: RunSnapshot
    baseline: RunSnapshot
    rule: Rule
    alpha: float
    checks: tuple[MetricCheck, ...]
    notes: tuple[str, ...]

    @property
    def passed(self) -> bool:
        """Whether no check failed."""
        return all(check.status != "fail" for check in self.checks)


def _scores(snapshot: RunSnapshot, metric: str) -> dict[str, float | None]:
    return {qid: getattr(q, metric) for qid, q in snapshot.questions.items()}


def _shared(run: RunSnapshot, baseline: RunSnapshot) -> int:
    return len(set(run.questions) & set(baseline.questions))


def check_metric(
    metric: GatedMetric,
    run: RunSnapshot,
    baseline: RunSnapshot,
    *,
    floor: float,
    max_drop: float,
    rule: Rule,
    alpha: float,
) -> MetricCheck:
    """Apply the floor and drop rules to one metric."""
    check = MetricCheck(metric, "pass", "", floor=floor, max_drop=max_drop)
    values = [v for v in _scores(run, metric).values() if v is not None]
    if not values:
        hint = "" if metric == "recall" else " (judge the run first)"
        return replace(check, status="fail", reason=f"the run has no {metric} scores{hint}")
    value = bootstrap_ci(values)
    check = replace(check, value=value)
    # The comparison with the baseline is shown even when the floor fails: the PR comment
    # should say how far a metric fell, not only that it is below the floor.
    _, base, cand = pair_by_question(_scores(baseline, metric), _scores(run, metric))
    if base:
        base_mean, cand_mean = float(np.mean(base)), float(np.mean(cand))
        p = paired_permutation_test(base, cand, alternative="less").p_value
        check = replace(
            check,
            baseline=base_mean,
            candidate=cand_mean,
            change=cand_mean - base_mean,
            p_value=p,
            paired=len(base),
        )
    if value.mean < floor:
        return replace(
            check, status="fail", reason=f"{value.mean:.3f} is below the floor {floor:g}"
        )
    if not base:
        reason = "above the floor; no shared scored questions with the baseline to compare"
        return replace(check, reason=reason)
    drop = base_mean - cand_mean
    if drop <= max_drop + 1e-12:
        return replace(check, reason=f"above the floor; no drop beyond the allowed {max_drop:g}")
    what = f"dropped {drop:.3f} (allowed {max_drop:g}), p {_p(p) if p < 0.001 else f'= {p:.3f}'}"
    if rule == "floors only":
        return replace(
            check, status="warn", reason=f"{what}; too few shared questions to test, so a warning"
        )
    if p < alpha:
        return replace(check, status="fail", reason=f"{what}: a significant regression")
    return replace(check, status="warn", reason=f"{what}: not significant at alpha {alpha:g}")


def live_latencies(snapshot: RunSnapshot) -> list[float] | None:
    """Latencies of answers not served from the cache, or None if most were cached."""
    timed = [q for q in snapshot.questions.values() if q.latency_ms is not None]
    live = [q.latency_ms for q in timed if q.cached is False and q.latency_ms is not None]
    if len(live) < _MIN_LATENCIES or len(live) < _MIN_LIVE_SHARE * len(timed):
        return None
    return live


def check_latency(
    run: RunSnapshot, baseline: RunSnapshot, rule: LatencyRule, gate_rule: Rule
) -> MetricCheck:
    """Compare p95 latency of the answers that were really generated."""
    check = MetricCheck("latency_p95", "pass", "", max_drop=rule.max_increase)
    run_live, base_live = live_latencies(run), live_latencies(baseline)
    if run_live is None or base_live is None:
        which = "the run" if run_live is None else "the baseline"
        reason = f"most answers in {which} came from the LLM cache, so their latency is not real"
        return replace(check, status="skip", reason=reason)
    run_p95 = float(np.percentile(run_live, 95))
    base_p95 = float(np.percentile(base_live, 95))
    change = run_p95 / base_p95 - 1 if base_p95 > 0 else 0.0
    check = replace(check, baseline=base_p95, candidate=run_p95, change=change)
    allowed = f"allowed +{rule.max_increase:.0%}"
    if change <= rule.max_increase + 1e-12:
        return replace(check, reason=f"{change:+.0%} ({allowed})")
    status: Status = "warn" if gate_rule == "floors only" else "fail"
    return replace(check, status=status, reason=f"rose {change:+.0%} ({allowed})")


def _notes(run: RunSnapshot, baseline: RunSnapshot) -> list[str]:
    notes = []
    if run.judge_model != baseline.judge_model:
        notes.append(
            f"Judged by {run.judge_model or 'nobody'}, the baseline by "
            f"{baseline.judge_model or 'nobody'}: judge scores may not be "
            "comparable."
        )
    if run.corpus_hash != baseline.corpus_hash:
        notes.append("The corpus differs from the baseline's.")
    if run.k != baseline.k:
        notes.append(f"Recall is at k = {run.k}, the baseline's at k = {baseline.k}.")
    if run.dataset_hash != baseline.dataset_hash:
        notes.append(
            f"Different golden-set files: compared on the {_shared(run, baseline)} "
            "questions they share."
        )
    if run.config_hash == baseline.config_hash and run.run_id != baseline.run_id:
        notes.append("Same pipeline config as the baseline.")
    return notes


def check_gate(run: RunSnapshot, baseline: RunSnapshot, config: GateConfig) -> GateReport:
    """Run every check of ``config`` on ``run`` against ``baseline``."""
    rule: Rule = (
        "full" if _shared(run, baseline) >= config.min_questions_for_test else "floors only"
    )
    checks = [
        check_metric(
            metric, run, baseline, floor=t.floor, max_drop=t.max_drop, rule=rule, alpha=config.alpha
        )
        for metric, t in config.metrics.items()
    ]
    if config.latency is not None:
        checks.append(check_latency(run, baseline, config.latency, rule))
    return GateReport(
        run=run,
        baseline=baseline,
        rule=rule,
        alpha=config.alpha,
        checks=tuple(checks),
        notes=tuple(_notes(run, baseline)),
    )


def metric_name(metric: str, k: int) -> str:
    """The display name of a gated metric, with the run's cut-off for recall."""
    return f"Recall@{k}" if metric == "recall" else METRIC_NAMES.get(metric, metric)


def _num(value: float | None, pattern: str = ".3f") -> str:
    return "n/a" if value is None else format(value, pattern)


def _p(value: float | None) -> str:
    return "<0.001" if value is not None and value < 0.001 else _num(value)


def render_markdown(report: GateReport) -> str:
    """The gate report as Markdown, for ``gate_report.md`` and the PR comment."""
    run, base = report.run, report.baseline
    verdict = "✅ passed" if report.passed else "❌ failed"
    shared = _shared(run, base)
    if report.rule == "full":
        rule = f"full rule: {shared} shared questions, drops tested at alpha {report.alpha:g}"
    else:
        rule = (
            f"floors only: {shared} shared questions are too few to test drops, so "
            "drops are warnings"
        )
    lines = [
        f"## RAGJury quality gate: {verdict}",
        "",
        f"Run `{run.run_id}` (config `{run.config_name}`) against baseline `{base.run_id}` "
        f"(config `{base.config_name}`) · {rule}.",
        "",
        "| Metric | Run [95% CI] | Floor | Baseline → run (shared) | Change | p | Result |",
        "|---|---|---|---|---|---|---|",
    ]
    for c in report.checks:
        if c.metric == "latency_p95":
            value = "n/a"
            pair = (
                f"{_num(c.baseline, '.0f')} → {_num(c.candidate, '.0f')} ms"
                if c.baseline is not None
                else "n/a"
            )
            change = _num(c.change, "+.0%")
        else:
            value = (
                "n/a"
                if c.value is None
                else f"{c.value.mean:.3f} [{c.value.low:.3f}, {c.value.high:.3f}] (n={c.value.n})"
            )
            pair = (
                "n/a"
                if c.baseline is None
                else f"{c.baseline:.3f} → {_num(c.candidate)} (n={c.paired})"
            )
            change = _num(c.change, "+.3f")
        name = metric_name(c.metric, run.k)
        lines.append(
            f"| {name} | {value} | {_num(c.floor, 'g')} | {pair} | {change} "
            f"| {_p(c.p_value)} | {_ICON[c.status]} |"
        )
    lines += ["", *[f"- **{metric_name(c.metric, run.k)}:** {c.reason}" for c in report.checks]]
    if report.notes:
        lines += ["", "Notes:", "", *[f"- {note}" for note in report.notes]]
    return "\n".join(lines) + "\n"
