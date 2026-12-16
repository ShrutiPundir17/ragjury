"""Tests for ragjury.env."""

from __future__ import annotations

from pathlib import Path

from ragjury.env import load_dotenv, parse_dotenv


def test_parse_dotenv() -> None:
    text = """
# comment
GROQ_API_KEY=gsk_abc
export GEMINI_API_KEY = "with spaces # kept"
SINGLE='quoted'
INLINE=value # trailing comment
EMPTY=
not a line
1BAD=x
"""
    assert parse_dotenv(text) == {
        "GROQ_API_KEY": "gsk_abc",
        "GEMINI_API_KEY": "with spaces # kept",
        "SINGLE": "quoted",
        "INLINE": "value",
        "EMPTY": "",
    }


def test_load_dotenv_never_overrides_and_skips_empty(tmp_path: Path) -> None:
    path = tmp_path / ".env"
    path.write_text("A=from-file\nB=from-file\nC=\n")
    environ = {"A": "from-ci"}
    assert load_dotenv(path, environ) == ["B"]
    assert environ == {"A": "from-ci", "B": "from-file"}


def test_missing_file(tmp_path: Path) -> None:
    environ: dict[str, str] = {}
    assert load_dotenv(tmp_path / "missing", environ) == []
    assert environ == {}
