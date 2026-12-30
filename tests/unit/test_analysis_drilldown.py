"""Tests for lining up retrieved chunks with gold evidence."""

from __future__ import annotations

from ragjury.analysis.drilldown import gold_ranges, missed_spans, shown_chunks
from ragjury.dashboard.components.text import highlighted_html
from ragjury.datagen.schema import GoldSpan
from ragjury.pipeline.chunkers import Chunk


def chunk(start: int, end: int, doc: str = "doc.md", index: int = 0) -> Chunk:
    return Chunk(
        chunk_id=f"{doc}#chunk_{index}",
        doc_id=doc,
        index=index,
        text="x" * (end - start),
        start=start,
        end=end,
        heading_path=(),
        token_count=1,
    )


def span(start: int, end: int, doc: str = "doc.md") -> GoldSpan:
    return GoldSpan(doc_id=doc, start=start, end=end, text="y" * (end - start))


def test_gold_ranges_are_relative_clipped_and_merged() -> None:
    c = chunk(10, 30)
    spans = [span(25, 40), span(5, 15), span(12, 20), span(0, 10), span(10, 20, doc="other.md")]
    # [5,15) and [12,20) merge into [0,10) of the chunk; [25,40) is clipped to [15,20);
    # [0,10) ends where the chunk starts, and the other document never counts.
    assert gold_ranges(c, spans) == ((0, 10), (15, 20))


def test_touching_ranges_merge() -> None:
    assert gold_ranges(chunk(0, 10), [span(0, 4), span(4, 6)]) == ((0, 6),)


def test_shown_chunks_keep_rank_and_mark_gold_and_citations() -> None:
    chunks = {"doc.md#chunk_0": chunk(0, 10), "doc.md#chunk_1": chunk(10, 20, index=1)}
    shown = shown_chunks(
        ["doc.md#chunk_1", "gone.md#chunk_0", "doc.md#chunk_0"],
        chunks,
        [span(2, 4)],
        citations=["doc.md#chunk_1"],
    )
    assert [(s.rank, s.chunk_id, s.is_gold, s.cited) for s in shown] == [
        (1, "doc.md#chunk_1", False, True),
        (2, "gone.md#chunk_0", False, False),
        (3, "doc.md#chunk_0", True, False),
    ]
    assert shown[1].chunk is None


def test_missed_spans_are_those_no_chunk_reaches() -> None:
    shown = shown_chunks(["doc.md#chunk_0"], {"doc.md#chunk_0": chunk(0, 10)}, [])
    spans = [span(2, 4), span(50, 60), span(0, 3, doc="other.md")]
    assert missed_spans(shown, spans) == [spans[1], spans[2]]


def test_highlighted_html_escapes_and_marks() -> None:
    assert highlighted_html("a <b> & c", [(2, 5)]) == "a <mark>&lt;b&gt;</mark> &amp; c"
    assert highlighted_html("<x>", []) == "&lt;x&gt;"
