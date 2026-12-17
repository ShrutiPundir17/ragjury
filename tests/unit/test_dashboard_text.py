"""Tests for showing stored text literally in Streamlit Markdown."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from ragjury.dashboard.components.text import literal_markdown


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('equal to "__main__"', 'equal to \\"\\_\\_main\\_\\_\\"'),
        ("run $ uv add x $ now", "run \\$ uv add x \\$ now"),
        ("a **b** :red[c] :rocket:", "a \\*\\*b\\*\\* \\:red\\[c\\] \\:rocket\\:"),
        ("# not a heading", "\\# not a heading"),
        ("<b>tag</b>", "\\<b\\>tag\\<\\/b\\>"),
        ("plain words", "plain words"),
    ],
)
def test_markdown_characters_are_escaped(text: str, expected: str) -> None:
    assert literal_markdown(text) == expected


def test_code_spans_are_kept_as_code() -> None:
    text = 'if `__name__` is "__main__" use ``a `b` c``'
    assert literal_markdown(text) == 'if `__name__` is \\"\\_\\_main\\_\\_\\" use ``a `b` c``'


def test_unclosed_backtick_is_escaped() -> None:
    assert literal_markdown("a `b") == "a \\`b"


@given(st.text())
def test_removing_the_escapes_gives_back_the_text(text: str) -> None:
    # Outside code spans every escape is a backslash before punctuation, so undoing the
    # escapes must restore the input exactly: no character is lost or added.
    escaped = literal_markdown(text)
    restored, i = [], 0
    while i < len(escaped):
        if escaped[i] == "\\" and i + 1 < len(escaped):
            restored.append(escaped[i + 1])
            i += 2
        else:
            restored.append(escaped[i])
            i += 1
    if "`" not in text:
        assert "".join(restored) == text
