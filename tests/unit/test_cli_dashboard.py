"""Tests for how `ragjury dashboard` starts Streamlit."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from ragjury import cli


@pytest.fixture
def launched(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    calls: list[list[str]] = []

    def fake_call(command: list[str], env: dict[str, str]) -> int:
        calls.append(command)
        return 0

    monkeypatch.setattr("ragjury.cli.subprocess.call", fake_call)
    return calls


def _address(command: list[str]) -> str:
    return command[command.index("--server.address") + 1]


def test_dashboard_listens_on_localhost_by_default(launched: list[list[str]]) -> None:
    result = CliRunner().invoke(cli.app, ["dashboard", "--port", "8600"])
    assert result.exit_code == 0, result.output
    assert _address(launched[0]) == "localhost"
    assert "--server.port" in launched[0] and "8600" in launched[0]
    assert "http://localhost:8600" in result.output


def test_dashboard_host_is_opt_in(launched: list[list[str]]) -> None:
    result = CliRunner().invoke(cli.app, ["dashboard", "--host", "0.0.0.0"])
    assert result.exit_code == 0, result.output
    assert _address(launched[0]) == "0.0.0.0"
    assert "http://localhost:8501" in result.output  # a usable link, not 0.0.0.0
