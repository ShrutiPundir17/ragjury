"""Tests for ragjury.pipeline.chunkers."""

from __future__ import annotations

import itertools

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from ragjury.config import ChunkerName, PipelineConfig
from ragjury.exceptions import ConfigError
from ragjury.pipeline.chunkers import (
    Chunk,
    FixedTokenChunker,
    HeadingChunker,
    RecursiveChunker,
    RegexTokenizer,
    make_chunker,
)
from ragjury.pipeline.loaders import Document, parse_markdown

CHUNKERS: dict[str, type[FixedTokenChunker] | type[RecursiveChunker]] = {
    "fixed": FixedTokenChunker,
    "recursive": RecursiveChunker,
    "heading": HeadingChunker,
}
TOKENIZER = RegexTokenizer()

GUIDE = """\
# Guide

First paragraph has some words. It has two sentences.

Second paragraph is here.

## Install

Run pip install fastapi to get started quickly.

## Use

Create an app. Add a route. Run the server.
"""


def token_spans(text: str) -> list[tuple[int, int]]:
    return TOKENIZER.token_spans(text)


def shared_tokens(previous: Chunk, current: Chunk, document: Document) -> int:
    """Count tokens inside both chunks' character ranges."""
    return sum(
        1
        for start, _ in token_spans(document.text)
        if max(previous.start, current.start) <= start < min(previous.end, current.end)
    )


def check_invariants(chunks: list[Chunk], document: Document, size: int) -> None:
    for number, chunk in enumerate(chunks):
        assert chunk.chunk_id == f"{document.doc_id}#chunk_{number}"
        assert chunk.index == number
        assert chunk.doc_id == document.doc_id
        assert chunk.text == document.text[chunk.start : chunk.end]
        assert 0 < chunk.token_count <= size
        assert chunk.token_count == len(token_spans(chunk.text))
    for start, end in token_spans(document.text):
        assert any(c.start <= start and end <= c.end for c in chunks), "token lost"
    for previous, current in itertools.pairwise(chunks):
        assert previous.start < current.start
        assert previous.end <= current.end


markdown_lines = st.lists(
    st.sampled_from(
        ["# A", "## B", "### C", "", "word word word.", "one two", "x. y. z.", "```", "  "]
    )
    | st.text(alphabet="ab .,\n#", max_size=30),
    max_size=40,
)
sizes = st.integers(min_value=1, max_value=20).flatmap(
    lambda size: st.tuples(st.just(size), st.integers(min_value=0, max_value=size - 1))
)


class TestInvariants:
    @settings(max_examples=150)
    @given(lines=markdown_lines, size_overlap=sizes, name=st.sampled_from(list(CHUNKERS)))
    def test_no_lost_text_bounded_size_stable_ids(
        self, lines: list[str], size_overlap: tuple[int, int], name: str
    ) -> None:
        size, overlap = size_overlap
        document = parse_markdown("\n".join(lines), "docs/page.md")
        chunks = CHUNKERS[name](size, overlap).chunk(document)
        check_invariants(chunks, document, size)

    @given(lines=markdown_lines, size_overlap=sizes, name=st.sampled_from(list(CHUNKERS)))
    def test_deterministic(
        self, lines: list[str], size_overlap: tuple[int, int], name: str
    ) -> None:
        document = parse_markdown("\n".join(lines), "a.md")
        chunker = CHUNKERS[name](*size_overlap)
        assert chunker.chunk(document) == chunker.chunk(document)

    @given(lines=markdown_lines, size_overlap=sizes)
    def test_fixed_overlap_is_exact(self, lines: list[str], size_overlap: tuple[int, int]) -> None:
        size, overlap = size_overlap
        document = parse_markdown("\n".join(lines), "a.md")
        chunks = FixedTokenChunker(size, overlap).chunk(document)
        for previous, current in itertools.pairwise(chunks):
            assert shared_tokens(previous, current, document) == overlap

    @given(
        lines=markdown_lines,
        size_overlap=sizes,
        name=st.sampled_from(["recursive", "heading"]),
    )
    def test_recursive_overlap_is_at_most_overlap(
        self, lines: list[str], size_overlap: tuple[int, int], name: str
    ) -> None:
        size, overlap = size_overlap
        document = parse_markdown("\n".join(lines), "a.md")
        chunks = CHUNKERS[name](size, overlap).chunk(document)
        for previous, current in itertools.pairwise(chunks):
            assert shared_tokens(previous, current, document) <= overlap

    @given(lines=markdown_lines, size_overlap=sizes)
    def test_heading_chunks_never_cross_sections(
        self, lines: list[str], size_overlap: tuple[int, int]
    ) -> None:
        document = parse_markdown("\n".join(lines), "a.md")
        for chunk in HeadingChunker(*size_overlap).chunk(document):
            assert any(s.start <= chunk.start and chunk.end <= s.end for s in document.sections)


class TestFixedTokenChunker:
    def test_without_overlap_chunks_join_back_into_the_text(self) -> None:
        document = parse_markdown(GUIDE, "guide.md")
        chunks = FixedTokenChunker(7, 0).chunk(document)
        assert "".join(chunk.text for chunk in chunks) == document.text
        assert [chunk.token_count for chunk in chunks[:-1]] == [7] * (len(chunks) - 1)

    def test_windows_step_by_size_minus_overlap(self) -> None:
        document = parse_markdown("a b c d e f g h i j", "a.md")
        texts = [chunk.text.strip() for chunk in FixedTokenChunker(4, 1).chunk(document)]
        assert texts == ["a b c d", "d e f g", "g h i j"]


class TestRecursiveChunker:
    def test_prefers_paragraph_boundaries(self) -> None:
        document = parse_markdown(GUIDE, "guide.md")
        for chunk in RecursiveChunker(40, 0).chunk(document)[:-1]:
            assert chunk.text.endswith("\n\n")

    def test_small_document_is_one_chunk(self) -> None:
        chunks = RecursiveChunker(512, 64).chunk(parse_markdown(GUIDE, "guide.md"))
        assert len(chunks) == 1
        assert chunks[0].text == parse_markdown(GUIDE, "guide.md").text

    def test_overlap_repeats_whole_sentences(self) -> None:
        text = "One two three. Four five six. Seven eight nine. Ten eleven twelve."
        chunks = RecursiveChunker(9, 4).chunk(parse_markdown(text, "a.md"))
        assert [chunk.text for chunk in chunks] == [
            "One two three. Four five six. ",
            "Four five six. Seven eight nine. ",
            "Seven eight nine. Ten eleven twelve.",
        ]

    def test_long_word_runs_fall_back_to_token_windows(self) -> None:
        document = parse_markdown("a" + " b" * 30, "a.md")
        chunks = RecursiveChunker(10, 0).chunk(document)
        assert [chunk.token_count for chunk in chunks] == [10, 10, 10, 1]


class TestHeadingChunker:
    def test_one_chunk_per_section_with_heading_paths(self) -> None:
        chunks = HeadingChunker(512, 64).chunk(parse_markdown(GUIDE, "guide.md"))
        assert [chunk.heading_path for chunk in chunks] == [
            ("Guide",),
            ("Guide", "Install"),
            ("Guide", "Use"),
        ]
        assert chunks[1].text.startswith("## Install")

    def test_fixed_chunks_get_the_heading_path_where_they_start(self) -> None:
        chunks = FixedTokenChunker(512, 0).chunk(parse_markdown("Intro.\n# A\nBody\n", "a.md"))
        assert chunks[0].heading_path == ()


class TestInterface:
    @pytest.mark.parametrize("name", list(CHUNKERS))
    def test_make_chunker_follows_config(self, name: ChunkerName) -> None:
        chunker = make_chunker(PipelineConfig(chunker=name, chunk_size=128, overlap=16))
        assert type(chunker) is CHUNKERS[name]

    @pytest.mark.parametrize("name", list(CHUNKERS))
    def test_empty_and_blank_documents_give_no_chunks(self, name: str) -> None:
        chunker = CHUNKERS[name](10, 2)
        assert chunker.chunk(parse_markdown("", "a.md")) == []
        assert chunker.chunk(parse_markdown(" \n\n \n", "a.md")) == []

    @pytest.mark.parametrize(("size", "overlap"), [(0, 0), (-5, 0), (10, 10), (10, -1)])
    def test_rejects_bad_sizes(self, size: int, overlap: int) -> None:
        with pytest.raises(ConfigError):
            FixedTokenChunker(size, overlap)

    def test_chunk_all_keeps_ids_unique_across_documents(self) -> None:
        documents = [parse_markdown(GUIDE, "a.md"), parse_markdown(GUIDE, "b.md")]
        chunks = RecursiveChunker(10, 2).chunk_all(documents)
        assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)
        assert chunks[0].chunk_id == "a.md#chunk_0"

    def test_custom_tokenizer(self) -> None:
        class CharTokenizer:
            def token_spans(self, text: str) -> list[tuple[int, int]]:
                return [(i, i + 1) for i, char in enumerate(text) if not char.isspace()]

        chunks = FixedTokenChunker(3, 0, CharTokenizer()).chunk(parse_markdown("abcdef", "a.md"))
        assert [chunk.text for chunk in chunks] == ["abc", "def"]
