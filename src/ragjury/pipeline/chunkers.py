"""Split documents into chunks: fixed-token, recursive and heading-aware.

All three chunkers share one interface, `Chunker.chunk(document)`, and pick their
boundaries in character offsets of `Document.text`, so every chunk's text is an exact slice
of its document. Sizes are counted in tokens by a pluggable `Tokenizer`.

Guarantees, checked by the unit tests:

* No lost text: every token of the document is inside at least one chunk.
* Bounded size: no chunk holds more than ``chunk_size`` tokens.
* Overlap: consecutive fixed-token chunks share exactly ``overlap`` tokens; recursive and
  heading-aware chunks share at most ``overlap`` tokens, made of whole segments.
* Stable ids: ``<doc_id>#chunk_<n>``, numbered from 0 in document order.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol

from ragjury.config import ChunkerName, PipelineConfig
from ragjury.exceptions import ConfigError
from ragjury.pipeline.loaders import Document

Span = tuple[int, int]
"""A half-open range ``[start, end)`` of character offsets."""

RECURSIVE_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ")
"""Separators the recursive chunkers try in order, from paragraphs down to words."""


@dataclass(frozen=True, slots=True)
class Chunk:
    """A piece of a document that the retriever indexes.

    Attributes:
        chunk_id: Stable id, ``<doc_id>#chunk_<index>``.
        doc_id: Id of the source document.
        index: Position of the chunk in its document, from 0.
        text: ``Document.text[start:end]``.
        start: Offset of the first character in the document text.
        end: Offset just past the last character in the document text.
        heading_path: Heading path of the section where the chunk starts.
        token_count: Number of tokens in ``text``.
    """

    chunk_id: str
    doc_id: str
    index: int
    text: str
    start: int
    end: int
    heading_path: tuple[str, ...]
    token_count: int


class Tokenizer(Protocol):
    """Finds the tokens in a text, as character spans."""

    def token_spans(self, text: str) -> list[Span]:
        """Return the ``[start, end)`` offsets of each token, in order."""
        ...


class RegexTokenizer:
    """Counts words and single punctuation marks as tokens.

    It needs no model download, so tests and CI stay offline. Subword tokenizers such as the
    embedder's WordPiece produce at least as many tokens for English text, so a chunk sized
    with this tokenizer may need trimming to fit a model's limit; plug in the model's own
    tokenizer when exact counts matter.
    """

    _TOKEN = re.compile(r"\w+|[^\w\s]")

    def token_spans(self, text: str) -> list[Span]:
        """Return the spans of every word and punctuation mark in ``text``."""
        return [match.span() for match in self._TOKEN.finditer(text)]


class Chunker(Protocol):
    """Splits a document into chunks."""

    def chunk(self, document: Document) -> list[Chunk]:
        """Return the document's chunks in order."""
        ...

    def chunk_all(self, documents: Iterable[Document]) -> list[Chunk]:
        """Chunk every document, keeping document order."""
        ...


class _TokenIndex:
    """Token positions of one text, for fast counting over character ranges."""

    def __init__(self, spans: Sequence[Span]) -> None:
        self.starts = [start for start, _ in spans]

    def count(self, start: int, end: int) -> int:
        """Return the number of tokens that start in ``[start, end)``."""
        return bisect_left(self.starts, end) - bisect_left(self.starts, start)

    def first_at_or_after(self, offset: int) -> int:
        """Return the index of the first token starting at or after ``offset``."""
        return bisect_left(self.starts, offset)


class _BaseChunker(ABC):
    """Validates sizes and turns character spans into numbered `Chunk`s."""

    def __init__(self, chunk_size: int, overlap: int, tokenizer: Tokenizer | None = None) -> None:
        if chunk_size <= 0:
            msg = f"chunk_size must be positive, got {chunk_size}"
            raise ConfigError(msg)
        if not 0 <= overlap < chunk_size:
            msg = f"overlap must be in [0, chunk_size), got {overlap} with chunk_size {chunk_size}"
            raise ConfigError(msg)
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.tokenizer: Tokenizer = tokenizer or RegexTokenizer()

    def chunk(self, document: Document) -> list[Chunk]:
        """Return the document's chunks in order, with stable ids."""
        index = _TokenIndex(self.tokenizer.token_spans(document.text))
        if not index.starts:
            return []
        section_starts = [section.start for section in document.sections]
        chunks = []
        for number, (start, end) in enumerate(self._spans(document, index)):
            section = document.sections[bisect_right(section_starts, start) - 1]
            chunks.append(
                Chunk(
                    chunk_id=f"{document.doc_id}#chunk_{number}",
                    doc_id=document.doc_id,
                    index=number,
                    text=document.text[start:end],
                    start=start,
                    end=end,
                    heading_path=section.heading_path,
                    token_count=index.count(start, end),
                )
            )
        return chunks

    def chunk_all(self, documents: Iterable[Document]) -> list[Chunk]:
        """Chunk every document, keeping document order."""
        return [chunk for document in documents for chunk in self.chunk(document)]

    @abstractmethod
    def _spans(self, document: Document, index: _TokenIndex) -> list[Span]:
        """Return chunk spans in order; each holds at least one token."""


class FixedTokenChunker(_BaseChunker):
    """Windows of ``chunk_size`` tokens; each window starts ``chunk_size - overlap`` later.

    Boundaries fall at token starts, so text between tokens goes to the earlier chunk and
    nothing is lost. This is the reference chunker for marking gold passages.
    """

    def _spans(self, document: Document, index: _TokenIndex) -> list[Span]:
        return _token_windows(index, 0, len(document.text), self.chunk_size, self.overlap)


class RecursiveChunker(_BaseChunker):
    """Splits on paragraphs, then lines, sentences and words, and packs the pieces.

    Pieces are packed greedily up to ``chunk_size`` tokens. Each new chunk repeats the
    previous chunk's last whole pieces, up to ``overlap`` tokens.
    """

    def __init__(
        self,
        chunk_size: int,
        overlap: int,
        tokenizer: Tokenizer | None = None,
        separators: Sequence[str] = RECURSIVE_SEPARATORS,
    ) -> None:
        super().__init__(chunk_size, overlap, tokenizer)
        self.separators = tuple(separators)

    def _spans(self, document: Document, index: _TokenIndex) -> list[Span]:
        return self._pack_range(document.text, index, 0, len(document.text))

    def _pack_range(self, text: str, index: _TokenIndex, start: int, end: int) -> list[Span]:
        segments = _split_recursive(text, index, start, end, self.separators, self.chunk_size)
        return _pack(segments, index.count, self.chunk_size, self.overlap)


class HeadingChunker(RecursiveChunker):
    """Chunks each section on its own, so no chunk crosses a heading.

    Long sections are split like `RecursiveChunker`; overlap stays within a section.
    """

    def _spans(self, document: Document, index: _TokenIndex) -> list[Span]:
        spans: list[Span] = []
        for section in document.sections:
            spans.extend(self._pack_range(document.text, index, section.start, section.end))
        return spans


_REGISTRY: dict[ChunkerName, type[_BaseChunker]] = {
    "fixed": FixedTokenChunker,
    "recursive": RecursiveChunker,
    "heading": HeadingChunker,
}


def make_chunker(config: PipelineConfig, tokenizer: Tokenizer | None = None) -> Chunker:
    """Build the chunker a pipeline config names.

    Args:
        config: Pipeline config; uses ``chunker``, ``chunk_size`` and ``overlap``.
        tokenizer: Token counter; defaults to `RegexTokenizer`.

    Returns:
        The configured chunker.
    """
    return _REGISTRY[config.chunker](config.chunk_size, config.overlap, tokenizer)


def _token_windows(index: _TokenIndex, start: int, end: int, size: int, overlap: int) -> list[Span]:
    """Split ``[start, end)`` into windows of ``size`` tokens that share ``overlap``."""
    first = index.first_at_or_after(start)
    last = index.first_at_or_after(end)
    if first == last:
        return []
    step = size - overlap
    spans = []
    for window_start in range(first, last, step):
        window_end = window_start + size
        span_start = start if window_start == first else index.starts[window_start]
        span_end = end if window_end >= last else index.starts[window_end]
        spans.append((span_start, span_end))
        if window_end >= last:
            break
    return spans


def _split_recursive(
    text: str,
    index: _TokenIndex,
    start: int,
    end: int,
    separators: Sequence[str],
    size: int,
) -> list[Span]:
    """Split ``[start, end)`` into consecutive segments of at most ``size`` tokens."""
    if index.count(start, end) <= size:
        return [(start, end)]
    if not separators:
        return _token_windows(index, start, end, size, 0)
    separator, rest = separators[0], separators[1:]
    pieces = _split_after(text, start, end, separator)
    if len(pieces) == 1:
        return _split_recursive(text, index, start, end, rest, size)
    segments: list[Span] = []
    for piece_start, piece_end in pieces:
        segments.extend(_split_recursive(text, index, piece_start, piece_end, rest, size))
    return segments


def _split_after(text: str, start: int, end: int, separator: str) -> list[Span]:
    """Cut ``[start, end)`` just after each ``separator``, keeping it with the piece before."""
    pieces = []
    piece_start = start
    position = text.find(separator, start, end)
    while position != -1:
        cut = position + len(separator)
        if cut < end:
            pieces.append((piece_start, cut))
            piece_start = cut
        position = text.find(separator, cut, end)
    pieces.append((piece_start, end))
    return pieces


def _pack(
    segments: Sequence[Span], count: Callable[[int, int], int], size: int, overlap: int
) -> list[Span]:
    """Greedily join consecutive segments into chunks of at most ``size`` tokens.

    Segments without tokens are kept inside chunks, so no text between tokens is lost, but a
    chunk is only emitted if it holds at least one token. Each new chunk starts with the last
    whole segments of the previous one, up to ``overlap`` tokens, as long as at least one new
    segment still fits.
    """
    counts = [count(start, end) for start, end in segments]
    spans: list[Span] = []
    first = 0
    while first < len(segments):
        last, total = first, 0
        while last < len(segments) and total + counts[last] <= size:
            total += counts[last]
            last += 1
        if total > 0:
            spans.append((segments[first][0], segments[last - 1][1]))
        if last >= len(segments):
            break
        carry, carried = last, 0
        while (
            carry - 1 > first
            and carried + counts[carry - 1] + counts[last] <= size
            and carried + counts[carry - 1] <= overlap
        ):
            carried += counts[carry - 1]
            carry -= 1
        first = carry
    return spans
