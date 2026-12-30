"""The gate's thresholds, read from ``configs/gate.yaml``."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ragjury.exceptions import RAGJuryError

DEFAULT_GATE_CONFIG = Path("configs/gate.yaml")

GatedMetric = Literal["recall", "faithfulness", "correctness", "refusal"]
GATED_METRICS: tuple[GatedMetric, ...] = ("recall", "faithfulness", "correctness", "refusal")
METRIC_NAMES: dict[str, str] = {
    "recall": "Recall@k",
    "faithfulness": "Faithfulness",
    "correctness": "Correctness (pass rate)",
    "refusal": "Refusal accuracy",
    "latency_p95": "p95 latency",
}


class GateConfigError(RAGJuryError):
    """The gate config is missing or invalid."""


class _Strict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Threshold(_Strict):
    """One metric's rule.

    Attributes:
        floor: The run fails if the metric's mean is below this.
        max_drop: The run fails if the metric drops by more than this against the baseline,
            significantly (full rule only).
    """

    floor: float = Field(ge=0, le=1)
    max_drop: float = Field(ge=0, le=1)


class LatencyRule(_Strict):
    """The latency rule.

    Attributes:
        max_increase: Largest allowed relative rise in p95 latency, e.g. 0.30 for +30%.
    """

    max_increase: float = Field(gt=0)


class GateConfig(_Strict):
    """The quality gate's settings.

    Attributes:
        baseline: The baseline snapshot, relative to the config file.
        alpha: Significance level for drops.
        min_questions_for_test: With fewer paired questions than this (e.g. the 25-question
            smoke set) only the floors can fail; drops are listed as warnings.
        metrics: Floor and allowed drop per metric.
        latency: The p95 latency rule; ``None`` turns it off.
    """

    baseline: Path
    alpha: float = Field(default=0.05, gt=0, lt=1)
    min_questions_for_test: int = Field(default=50, ge=1)
    metrics: dict[GatedMetric, Threshold]
    latency: LatencyRule | None = None


def load_gate_config(path: Path = DEFAULT_GATE_CONFIG) -> GateConfig:
    """Load the gate config; its ``baseline`` path is resolved against the file's folder.

    Raises:
        GateConfigError: If the file is missing, not YAML, or invalid.
    """
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise GateConfigError(f"cannot read gate config {path}: {error}") from error
    except yaml.YAMLError as error:
        raise GateConfigError(f"invalid YAML in {path}: {error}") from error
    if not isinstance(raw, dict):
        raise GateConfigError(f"gate config {path} must be a YAML mapping")
    try:
        config = GateConfig.model_validate(raw)
    except ValidationError as error:
        raise GateConfigError(f"invalid gate config {path}:\n{error}") from error
    return config.model_copy(update={"baseline": path.parent / config.baseline})
