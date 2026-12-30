"""Estimate what a run would cost on a hosted API, from its stored token counts.

Runs use a local model and cost nothing, so cost is an estimate: the generator's tokens
priced at a reference API's list price (``configs/prices.yaml``). Everything except
`load_price` is pure.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ragjury.exceptions import ConfigError

DEFAULT_PRICES = Path("configs/prices.yaml")


class Price(BaseModel):
    """A list price per million tokens, and where it came from.

    Attributes:
        model: The priced model and host, as shown on the dashboard.
        input_per_million: US dollars per million prompt tokens.
        output_per_million: US dollars per million generated tokens.
        source: The price page.
        checked: When the price was read from ``source``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = Field(min_length=1)
    input_per_million: float = Field(ge=0)
    output_per_million: float = Field(ge=0)
    source: str = Field(min_length=1)
    checked: date


def load_price(path: Path = DEFAULT_PRICES) -> Price:
    """Load the reference price.

    Raises:
        ConfigError: If the file is missing, not a YAML mapping, or invalid.
    """
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"cannot read prices {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"prices {path} must be a YAML mapping")
    try:
        return Price.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"invalid prices {path}:\n{exc}") from exc


def answer_cost(tokens_in: int, tokens_out: int, price: Price) -> float:
    """The cost in US dollars of one answer."""
    return (tokens_in * price.input_per_million + tokens_out * price.output_per_million) / 1e6


def cost_per_100(tokens: Iterable[tuple[int | None, int | None]], price: Price) -> float | None:
    """Mean cost of 100 answers, over the answers with token counts; ``None`` if none have.

    Answers without counts (failed ones) are left out rather than counted as free.
    """
    costs = [
        answer_cost(tokens_in, tokens_out, price)
        for tokens_in, tokens_out in tokens
        if tokens_in is not None and tokens_out is not None
    ]
    return 100 * math.fsum(costs) / len(costs) if costs else None
