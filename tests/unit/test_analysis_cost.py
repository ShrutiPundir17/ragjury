"""Tests for the cost estimate."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from ragjury.analysis.cost import DEFAULT_PRICES, Price, answer_cost, cost_per_100, load_price
from ragjury.exceptions import ConfigError

PRICE = Price(
    model="m", input_per_million=0.2, output_per_million=1.0, source="s", checked=date(2026, 1, 1)
)


def test_the_repository_price_loads() -> None:
    price = load_price(Path(__file__).parents[2] / DEFAULT_PRICES)
    assert price.input_per_million > 0 and price.output_per_million > 0
    assert price.source.startswith("https://")


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("- a list", "must be a YAML mapping"),
        ("model: [unclosed", "invalid YAML"),
        (
            "model: m\ninput_per_million: -1\noutput_per_million: 1\n"
            "source: s\nchecked: 2026-01-01",
            "invalid prices",
        ),
        ("model: m\nsurprise: 1", "invalid prices"),
    ],
)
def test_bad_price_files(tmp_path: Path, text: str, match: str) -> None:
    path = tmp_path / "prices.yaml"
    path.write_text(text)
    with pytest.raises(ConfigError, match=match):
        load_price(path)


def test_missing_price_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="cannot read prices"):
        load_price(tmp_path / "none.yaml")


def test_answer_cost() -> None:
    assert answer_cost(1_000_000, 0, PRICE) == pytest.approx(0.2)
    assert answer_cost(2000, 500, PRICE) == pytest.approx((2000 * 0.2 + 500 * 1.0) / 1e6)


def test_cost_per_100_skips_answers_without_counts() -> None:
    tokens = [(1000, 100), (None, None), (3000, 300), (5, None)]
    # Mean of the two counted answers, times 100.
    expected = 100 * (answer_cost(1000, 100, PRICE) + answer_cost(3000, 300, PRICE)) / 2
    assert cost_per_100(tokens, PRICE) == pytest.approx(expected)
    assert cost_per_100([(None, None)], PRICE) is None
    assert cost_per_100([], PRICE) is None
