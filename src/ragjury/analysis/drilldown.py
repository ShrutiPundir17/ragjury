"""Line up one answer's retrieved chunks with the question's gold evidence.

A chunk counts as gold when it overlaps a gold span, the same span-overlap rule the
retrieval metrics use, so the page agrees with recall@k. Everything here is pure.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

from ragjury.datagen.schema import GoldSpan
from ragjury.metrics.retrieval import overlaps
from ragjury.pipeline.chunkers import Chunk


@dataclass(frozen=True, slots=True)
class ShownChunk:
    """One retrieved chunk, ready to show.

    Attributes:
        rank: Position in the retrieved list, from 1.
        chunk_id: Its id, ``<doc_id>#chunk_<index>``.
        chunk: The chunk, or ``None`` when the current corpus does not hold it.
        gold: Character ranges of ``chunk.text`` that overlap gold spans, sorted and
            merged; empty when the chunk holds no gold evidence.
        cited: Whether the answer cites it.
    """

    rank: int
    chunk_id: str
    chunk: Chunk | None
    gold: tuple[tuple[int, int], ...]
    cited: bool

    @property
    def is_gold(self) -> bool:
        """Whether the chunk overlaps any gold span."""
        return bool(self.gold)


def gold_ranges(chunk: Chunk, spans: Sequence[GoldSpan]) -> tuple[tuple[int, int], ...]:
    """The parts of ``chunk.text`` that overlap ``spans``, as sorted, merged ranges."""
    ranges = sorted(
        (max(span.start, chunk.start) - chunk.start, min(span.end, chunk.end) - chunk.start)
        for span in spans
        if overlaps(span, chunk)
    )
    merged: list[tuple[int, int]] = []
    for start, end in ranges:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return tuple(merged)


def shown_chunks(
    retrieved_ids: Sequence[str],
    chunks: Mapping[str, Chunk],
    spans: Sequence[GoldSpan],
    citations: Collection[str] = (),
) -> list[ShownChunk]:
    """The retrieved chunks in rank order, each with its gold ranges and citation mark."""
    shown = []
    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        chunk = chunks.get(chunk_id)
        shown.append(
            ShownChunk(
                rank=rank,
                chunk_id=chunk_id,
                chunk=chunk,
                gold=gold_ranges(chunk, spans) if chunk is not None else (),
                cited=chunk_id in citations,
            )
        )
    return shown


def missed_spans(shown: Sequence[ShownChunk], spans: Sequence[GoldSpan]) -> list[GoldSpan]:
    """The gold spans that no retrieved chunk overlaps, in their original order."""
    found = [item.chunk for item in shown if item.chunk is not None]
    return [span for span in spans if not any(overlaps(span, chunk) for chunk in found)]
