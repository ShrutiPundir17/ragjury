"""Load a Markdown corpus into documents with heading-path sections.

Each file becomes a `Document`: its YAML front matter is removed from the text and kept as
metadata, and its body is split into `Section`s at ATX headings (``#`` to ``######``).
Every section records the path of headings above it, e.g. ``("CORS", "Use CORSMiddleware")``,
and its character offsets in the document text. The sections cover the text exactly, in
order, so chunkers built on them never lose a character.

Headings inside fenced code blocks are ignored. Setext headings (underlined with ``===`` or
``---``) are not treated as headings.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from ragjury.exceptions import CorpusError

DEFAULT_PATTERNS: tuple[str, ...] = ("*.md", "*.markdown")
"""File name patterns `load_corpus` reads, searched recursively."""

_HEADING = re.compile(r"^ {0,3}(#{1,6})(?:[ \t]+(.*?))?[ \t]*$")
_CLOSING_HASHES = re.compile(r"(?:^|[ \t]+)#+$")
_ATTR_LIST = re.compile(r"[ \t]*\{[ \t]*[#.:][^{}]*\}$")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_FRONT_MATTER_OPEN = "---"
_FRONT_MATTER_CLOSE = ("---", "...")


@dataclass(frozen=True, slots=True)
class Section:
    """A run of document text under one heading.

    Attributes:
        heading_path: Headings from the top level down to this section's own heading;
            empty for text before the first heading.
        level: Level of this section's heading (1-6), or 0 for text before any heading.
        start: Offset of the first character in `Document.text`.
        end: Offset just past the last character in `Document.text`.
        text: ``Document.text[start:end]``, including the heading line itself.
    """

    heading_path: tuple[str, ...]
    level: int
    start: int
    end: int
    text: str


@dataclass(frozen=True, slots=True)
class Document:
    """A Markdown document with its front matter removed.

    Attributes:
        doc_id: Stable id: the file's path relative to the corpus root, with ``/``.
        title: Front matter ``title``, else the first level-1 heading, else the file stem.
        text: Document body without front matter, with Unix line endings.
        metadata: Parsed front matter; empty when the file has none.
        sections: Consecutive sections that together cover ``text`` exactly.
        content_hash: SHA-256 hex digest of ``text``.
    """

    doc_id: str
    title: str
    text: str
    metadata: Mapping[str, Any] = field(default_factory=dict)
    sections: tuple[Section, ...] = ()
    content_hash: str = ""


def parse_markdown(text: str, doc_id: str) -> Document:
    """Parse Markdown text into a `Document`.

    Args:
        text: Raw file contents, front matter included.
        doc_id: Id to give the document, normally its path relative to the corpus root.

    Returns:
        The parsed document.

    Raises:
        CorpusError: If the front matter is not valid YAML or not a mapping.
    """
    normalized = text.removeprefix("﻿").replace("\r\n", "\n").replace("\r", "\n")
    metadata, body = _split_front_matter(normalized, doc_id)
    sections = _split_sections(body)
    return Document(
        doc_id=doc_id,
        title=_title(metadata, sections, doc_id),
        text=body,
        metadata=metadata,
        sections=sections,
        content_hash=hashlib.sha256(body.encode("utf-8")).hexdigest(),
    )


def load_markdown(path: Path, root: Path) -> Document:
    """Read one Markdown file.

    Args:
        path: The file to read.
        root: Corpus root; the document id is ``path`` relative to it.

    Returns:
        The parsed document.

    Raises:
        CorpusError: If the file cannot be read, is not UTF-8, is outside ``root``, or has
            invalid front matter.
    """
    try:
        doc_id = path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError as exc:
        msg = f"{path} is not inside the corpus root {root}"
        raise CorpusError(msg) from exc
    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        msg = f"cannot read {doc_id}: {exc}"
        raise CorpusError(msg) from exc
    return parse_markdown(raw, doc_id)


def load_corpus(root: Path, patterns: Sequence[str] = DEFAULT_PATTERNS) -> list[Document]:
    """Read every Markdown file under ``root``, recursively, sorted by document id.

    Args:
        root: Corpus folder.
        patterns: Glob patterns of the files to read.

    Returns:
        The documents, sorted by ``doc_id`` so the order never depends on the file system.

    Raises:
        CorpusError: If ``root`` is not a folder, holds no matching files, or any file fails
            to load.
    """
    if not root.is_dir():
        msg = f"corpus root {root} is not a folder"
        raise CorpusError(msg)
    paths = {path for pattern in patterns for path in root.rglob(pattern) if path.is_file()}
    if not paths:
        msg = f"no files matching {list(patterns)} under {root}"
        raise CorpusError(msg)
    documents = [load_markdown(path, root) for path in paths]
    return sorted(documents, key=lambda document: document.doc_id)


def corpus_hash(documents: Iterable[Document]) -> str:
    """Return a SHA-256 hex digest that identifies a corpus's ids and contents.

    It does not depend on the order of ``documents``, so runs can store it to prove they
    tested the same corpus.
    """
    digest = hashlib.sha256()
    for doc_id, content_hash in sorted((d.doc_id, d.content_hash) for d in documents):
        digest.update(f"{doc_id}\0{content_hash}\n".encode())
    return digest.hexdigest()


def _split_front_matter(text: str, doc_id: str) -> tuple[dict[str, Any], str]:
    lines = text.split("\n")
    if lines[0].rstrip() != _FRONT_MATTER_OPEN:
        return {}, text
    for index in range(1, len(lines)):
        if lines[index].rstrip() in _FRONT_MATTER_CLOSE:
            break
    else:
        return {}, text
    try:
        parsed = yaml.safe_load("\n".join(lines[1:index]))
    except yaml.YAMLError as exc:
        msg = f"invalid front matter in {doc_id}: {exc}"
        raise CorpusError(msg) from exc
    if parsed is None:
        parsed = {}
    if not isinstance(parsed, dict):
        msg = f"front matter in {doc_id} must be a mapping, got {type(parsed).__name__}"
        raise CorpusError(msg)
    body = "\n".join(lines[index + 1 :]).lstrip("\n")
    return {str(key): value for key, value in parsed.items()}, body


def _clean_heading(raw: str) -> str:
    title = _CLOSING_HASHES.sub("", raw.strip())
    return _ATTR_LIST.sub("", title).strip()


def _closes(marker: str, opening: str, line: str) -> bool:
    """Return whether ``line`` (starting with ``marker``) closes the fence ``opening``."""
    same_kind = marker[0] == opening[0] and len(marker) >= len(opening)
    return same_kind and not line.strip(" `~")


def _split_sections(text: str) -> tuple[Section, ...]:
    boundaries: list[tuple[int, int, tuple[str, ...]]] = []
    stack: list[tuple[int, str]] = []
    fence: str | None = None
    offset = 0
    for line in text.splitlines(keepends=True):
        content = line.rstrip("\n")
        fence_match = _FENCE.match(content)
        if fence is not None:
            if fence_match and _closes(fence_match.group(1), fence, content):
                fence = None
        elif fence_match:
            fence = fence_match.group(1)
        else:
            heading = _HEADING.match(content)
            if heading:
                level = len(heading.group(1))
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, _clean_heading(heading.group(2) or "")))
                boundaries.append((offset, level, tuple(title for _, title in stack)))
        offset += len(line)

    if not boundaries or boundaries[0][0] > 0:
        boundaries.insert(0, (0, 0, ()))
    sections = []
    for index, (start, level, path) in enumerate(boundaries):
        end = boundaries[index + 1][0] if index + 1 < len(boundaries) else len(text)
        sections.append(Section(path, level, start, end, text[start:end]))
    return tuple(sections)


def _title(metadata: Mapping[str, Any], sections: Sequence[Section], doc_id: str) -> str:
    front_matter_title = metadata.get("title")
    if isinstance(front_matter_title, str) and front_matter_title.strip():
        return front_matter_title.strip()
    for section in sections:
        if section.level == 1 and section.heading_path[-1]:
            return section.heading_path[-1]
    return Path(doc_id).stem
