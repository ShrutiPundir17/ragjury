"""Show stored text exactly as written inside Streamlit's Markdown elements."""

import re

_CODE_SPAN = re.compile(r"(`+)(.+?)\1", re.DOTALL)
_PUNCTUATION = re.compile(r"([!-/:-@\[-`{-~])")


def literal_markdown(text: str) -> str:
    """Escape Markdown so ``text`` displays as written, keeping `code` spans as code.

    Streamlit renders headings, alerts and captions as Markdown, with extras such as
    ``$…$`` maths, ``:emoji:`` codes and ``:red[…]`` colours. Golden-set questions quote
    code, so ``"__main__"`` would otherwise display as a bold "main". Every ASCII
    punctuation character outside backtick code spans is backslash-escaped, which
    CommonMark always renders as the plain character.
    """
    parts: list[str] = []
    position = 0
    for match in _CODE_SPAN.finditer(text):
        parts.append(_PUNCTUATION.sub(r"\\\1", text[position : match.start()]))
        parts.append(match.group(0))
        position = match.end()
    parts.append(_PUNCTUATION.sub(r"\\\1", text[position:]))
    return "".join(parts)
