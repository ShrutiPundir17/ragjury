"""Judge page: how far the LLM judge can be trusted.

It shows the saved reports of ``ragjury calibrate --out`` (kappa, percent agreement, a
confusion matrix and every disagreement, per metric) and ``ragjury bias --out`` (how
verdicts move when passages are reordered or answers padded). It only reads JSON files,
so it opens instantly and never calls the judge.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import altair as alt
import streamlit as st

from ragjury.analysis.bias import BiasReport, bias_report_from_dict
from ragjury.analysis.calibration import (
    DEFAULT_REPORTS_DIR,
    CalibrationReport,
    Disagreement,
    MetricAgreement,
    report_from_dict,
)
from ragjury.dashboard.components.text import literal_markdown

_SPLIT_TEXT = {"tuning": "tuning", "heldout": "held-out", "all": "all"}
_CHANGE_TEXT = {"position": "Passages reversed", "length": "Answer padded"}


@dataclass
class Reports:
    """The reports found in a folder, by file name."""

    calibration: dict[str, CalibrationReport] = field(default_factory=dict)
    bias: dict[str, BiasReport] = field(default_factory=dict)
    unreadable: list[str] = field(default_factory=list)


def reports_dir() -> Path:
    """``RAGJURY_CALIBRATION_DIR``, else the default reports folder."""
    return Path(os.environ.get("RAGJURY_CALIBRATION_DIR") or DEFAULT_REPORTS_DIR)


def load_reports(folder: Path) -> Reports:
    """Read every calibration and bias report in ``folder``; other files are listed."""
    found = Reports()
    if not folder.is_dir():
        return found
    for path in sorted(folder.glob("*.json")):
        try:
            data = json.loads(path.read_text("utf-8"))
            if isinstance(data, dict) and "metrics" in data:
                found.calibration[path.name] = report_from_dict(data)
            elif isinstance(data, dict) and "shifts" in data:
                found.bias[path.name] = bias_report_from_dict(data)
            else:
                found.unreadable.append(path.name)
        except (OSError, ValueError):
            found.unreadable.append(path.name)
    return found


def _fmt(value: float | None, pattern: str) -> str:
    return "n/a" if value is None else format(value, pattern)


def matrix_chart(metric: MetricAgreement) -> alt.LayerChart:
    """The confusion matrix as a heatmap: rows are the human, columns the judge."""
    cells = [
        {"human": human, "judge": judge, "count": count}
        for human, row in zip(metric.labels, metric.matrix, strict=True)
        for judge, count in zip(metric.labels, row, strict=True)
    ]
    order = list(metric.labels)
    base = alt.Chart(alt.InlineData(values=cells)).encode(
        x=alt.X("judge:N", sort=order, title="Judge", axis=alt.Axis(orient="top", labelAngle=0)),
        y=alt.Y("human:N", sort=order, title="You"),
    )
    heat = base.mark_rect(stroke="white").encode(
        color=alt.Color("count:Q", scale=alt.Scale(scheme="blues"), legend=None),
        tooltip=["human:N", "judge:N", "count:Q"],
    )
    text = base.mark_text(fontSize=16).encode(
        text="count:Q",
        color=alt.condition(
            alt.datum.count > max(metric.n, 1) / 2, alt.value("white"), alt.value("black")
        ),
    )
    return cast("alt.LayerChart", (heat + text).properties(height=60 * len(order) + 40))


def _judge_text(d: Disagreement) -> str:
    return d.judge + ("" if d.judge_score is None else f" ({d.judge_score:.2f})")


def _disagreement_detail(d: Disagreement) -> None:
    """One disagreement in full, below the table."""
    with st.container(border=True):
        st.markdown(
            f"**{d.item_id} · {d.question_id}** · you: **{d.human}** · judge: **{_judge_text(d)}**"
        )
        st.markdown(literal_markdown(d.reasoning))


def _calibration(name: str, report: CalibrationReport) -> None:
    who = ", ".join(report.labellers) or "nobody"
    st.caption(
        f"`{name}` · {_SPLIT_TEXT.get(report.split, report.split)} split · {report.labelled} of "
        f"{report.items} items labelled by {who} · judge `{report.judge_model}` · prompts "
        + ", ".join(f"`{v}`" for v in report.prompt_versions.values())
        + f" · faithfulness pass at ≥ {report.cutoff:g}"
    )
    if report.split == "heldout":
        st.info("Held-out result: report it, but never tune the judge on these items.")
    columns = st.columns(len(report.metrics))
    for column, metric in zip(columns, report.metrics, strict=True):
        column.metric(
            metric.metric.capitalize(),
            f"κ {_fmt(metric.kappa, '.2f')}",
            help="Cohen's kappa: agreement beyond chance. 1 is perfect, 0 is chance level; "
            "the plan's target is 0.6.",
        )
        column.caption(
            f"Agreement {_fmt(metric.agreement, '.0%')} · n={metric.n}"
            + (f" · {metric.judge_errors} judge error(s)" if metric.judge_errors else "")
        )
    for tab, metric in zip(
        st.tabs([m.metric.capitalize() for m in report.metrics]), report.metrics, strict=True
    ):
        with tab:
            left, right = st.columns([2, 3])
            with left:
                st.altair_chart(matrix_chart(metric), width="stretch")
            with right:
                if not metric.disagreements:
                    st.success("You and the judge agree on every item.")
                    continue
                st.markdown(f"**{len(metric.disagreements)} disagreement(s)**")
                event = st.dataframe(
                    [
                        {
                            "item": d.item_id,
                            "question": d.question_id,
                            "you": d.human,
                            "judge": _judge_text(d),
                            "judge's reasoning": d.reasoning,
                        }
                        for d in metric.disagreements
                    ],
                    hide_index=True,
                    width="stretch",
                    on_select="rerun",
                    selection_mode="single-row",
                    key=f"judge_disagreements_{metric.metric}",
                )
                rows = event.selection.rows
                if rows:
                    _disagreement_detail(metric.disagreements[rows[0]])
                else:
                    st.caption("Click a row to read the judge's full reasoning.")
    if report.unlabelled:
        st.caption(f"{len(report.unlabelled)} item(s) not labelled yet.")


def _bias(name: str, report: BiasReport) -> None:
    st.caption(
        f"`{name}` · {report.items} items · judge `{report.judge_model}` · faithfulness pass "
        f"at ≥ {report.cutoff:g}"
    )
    st.dataframe(
        (
            [
                {
                    "change": _CHANGE_TEXT.get(s.perturbation, s.perturbation),
                    "metric": s.metric,
                    "verdicts changed": f"{s.flips} of {s.n}",
                    "up": s.rises,
                    "down": s.falls,
                    "mean change": _fmt(s.mean_change, "+.3f"),
                    "judge errors": s.judge_errors,
                }
                for s in report.shifts
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "A fair judge's verdicts should not move: changes that go both ways in equal numbers "
        "are noise; changes that go mostly one way are a bias. Padding may fairly lower "
        "relevance, but should never raise it."
    )
    changed = [(s, c) for s in report.shifts for c in s.changes]
    if changed:
        with st.expander(f"The {len(changed)} changed verdict(s)"):
            st.dataframe(
                (
                    [
                        {
                            "change": _CHANGE_TEXT.get(s.perturbation, s.perturbation),
                            "metric": s.metric,
                            "item": c.item_id,
                            "question": c.question_id,
                            "before": c.before,
                            "after": c.after,
                        }
                        for s, c in changed
                    ]
                ),
                hide_index=True,
                width="stretch",
            )


def _pick(label: str, names: list[str], key: str, prefer: str) -> str:
    default = next((i for i, n in enumerate(names) if prefer in n), 0)
    if len(names) == 1:
        return names[0]
    return str(st.selectbox(label, names, index=default, key=key))


def render() -> None:
    """Draw the Judge page."""
    st.title("Judge")
    folder = reports_dir()
    reports = load_reports(folder)
    st.caption(f"Reports from `{folder}`.")

    st.header("Agreement with your labels")
    if reports.calibration:
        names = list(reports.calibration)
        name = _pick("Calibration report", names, "judge_calibration", "heldout")
        _calibration(name, reports.calibration[name])
    else:
        st.info(
            "No calibration report yet. Label answers on the Label page, then run "
            f"`ragjury calibrate --split heldout --out {folder}/heldout.json`."
        )

    st.header("Bias tests")
    if reports.bias:
        names = list(reports.bias)
        name = _pick("Bias report", names, "judge_bias", "bias")
        _bias(name, reports.bias[name])
    else:
        st.info(f"No bias report yet. Run `ragjury bias --out {folder}/bias.json`.")

    if reports.unreadable:
        st.warning("Not a calibration or bias report: " + ", ".join(reports.unreadable))
