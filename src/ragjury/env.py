"""Load ``KEY=value`` lines from a ``.env`` file into the environment."""

from __future__ import annotations

import os
import re
from collections.abc import MutableMapping
from pathlib import Path

_LINE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$")


def parse_dotenv(text: str) -> dict[str, str]:
    """Parse ``.env`` text: ``KEY=value`` lines, ``#`` comments, optional quotes and ``export``.

    Unquoted values lose a trailing `` # comment``; quoted values are kept as written.
    """
    values: dict[str, str] = {}
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        match = _LINE.match(line)
        if not match:
            continue
        key, value = match.groups()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        else:
            value = re.sub(r"\s+#.*$", "", value)
        values[key] = value
    return values


def load_dotenv(
    path: Path = Path(".env"), environ: MutableMapping[str, str] | None = None
) -> list[str]:
    """Set variables from ``path`` that are not already set; empty values are skipped.

    Real environment variables always win, so CI secrets override a local file.

    Returns:
        Names of the variables that were set.
    """
    target = os.environ if environ is None else environ
    if not path.is_file():
        return []
    loaded = []
    for key, value in parse_dotenv(path.read_text(encoding="utf-8")).items():
        if value and key not in target:
            target[key] = value
            loaded.append(key)
    return loaded
