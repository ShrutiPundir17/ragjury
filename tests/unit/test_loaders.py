"""Tests for ragjury.pipeline.loaders."""

from __future__ import annotations

from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from ragjury.exceptions import CorpusError
from ragjury.pipeline.loaders import (
    Document,
    corpus_hash,
    load_corpus,
    load_markdown,
    parse_markdown,
)

CORS_DOC = """\
---
title: CORS (Cross-Origin Resource Sharing)
tags: [security, middleware]
---

# CORS (Cross-Origin Resource Sharing) { #cors-cross-origin-resource-sharing }

Intro text.

## Use `CORSMiddleware` { #use-corsmiddleware }

Add the middleware.

```python
# not a heading: inside a code fence
app.add_middleware(CORSMiddleware)
```

### Wildcards ###

Avoid `*` with credentials.

## More info

See the docs.
"""


def paths(document: Document) -> list[tuple[str, ...]]:
    return [section.heading_path for section in document.sections]


def write(root: Path, relative: str, text: str) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


class TestFrontMatter:
    def test_is_removed_from_text_and_kept_as_metadata(self) -> None:
        document = parse_markdown(CORS_DOC, "tutorial/cors.md")
        assert document.text.startswith("# CORS")
        assert "tags:" not in document.text
        assert document.metadata == {
            "title": "CORS (Cross-Origin Resource Sharing)",
            "tags": ["security", "middleware"],
        }

    def test_missing_front_matter_leaves_text_alone(self) -> None:
        document = parse_markdown("# Title\n\nBody\n", "a.md")
        assert document.metadata == {}
        assert document.text == "# Title\n\nBody\n"

    def test_empty_front_matter(self) -> None:
        document = parse_markdown("---\n---\nBody\n", "a.md")
        assert (document.metadata, document.text) == ({}, "Body\n")

    def test_dots_close_front_matter(self) -> None:
        assert parse_markdown("---\na: 1\n...\nBody\n", "a.md").metadata == {"a": 1}

    def test_unclosed_front_matter_is_treated_as_text(self) -> None:
        document = parse_markdown("---\nnot closed\n", "a.md")
        assert (document.metadata, document.text) == ({}, "---\nnot closed\n")

    def test_invalid_yaml_raises(self) -> None:
        with pytest.raises(CorpusError, match=r"invalid front matter in a\.md"):
            parse_markdown("---\na: [1\n---\nBody\n", "a.md")

    def test_non_mapping_raises(self) -> None:
        with pytest.raises(CorpusError, match="must be a mapping"):
            parse_markdown("---\n- a\n- b\n---\nBody\n", "a.md")


class TestHeadingPaths:
    def test_nested_paths_with_anchors_and_closing_hashes_removed(self) -> None:
        cors = "CORS (Cross-Origin Resource Sharing)"
        assert paths(parse_markdown(CORS_DOC, "cors.md")) == [
            (cors,),
            (cors, "Use `CORSMiddleware`"),
            (cors, "Use `CORSMiddleware`", "Wildcards"),
            (cors, "More info"),
        ]

    def test_headings_in_code_fences_are_ignored(self) -> None:
        text = "# A\n~~~\n# not\n```\n# still not\n~~~\n## B\n"
        assert paths(parse_markdown(text, "a.md")) == [("A",), ("A", "B")]

    def test_longer_fence_needs_longer_close(self) -> None:
        text = "# A\n````\n```\n# not\n````\n## B\n"
        assert paths(parse_markdown(text, "a.md")) == [("A",), ("A", "B")]

    def test_text_before_first_heading_has_empty_path(self) -> None:
        document = parse_markdown("Preamble.\n\n# A\nBody\n", "a.md")
        assert paths(document) == [(), ("A",)]
        assert document.sections[0].level == 0
        assert document.sections[0].text == "Preamble.\n\n"

    def test_skipped_levels_and_sibling_reset(self) -> None:
        text = "# A\n### Deep\n## B\n# C\n"
        assert paths(parse_markdown(text, "a.md")) == [
            ("A",),
            ("A", "Deep"),
            ("A", "B"),
            ("C",),
        ]

    @pytest.mark.parametrize(
        "line",
        ["#hashtag", "    # indented code", "####### seven", "Setext\n==="],
    )
    def test_non_headings(self, line: str) -> None:
        assert paths(parse_markdown(line + "\n", "a.md")) == [()]

    def test_heading_text_keeps_inner_hashes(self) -> None:
        assert paths(parse_markdown("## C# and F#\n", "a.md")) == [("C# and F#",)]

    def test_section_text_includes_its_heading(self) -> None:
        section = parse_markdown("# A\nBody\n## B\nMore\n", "a.md").sections[1]
        assert section.text == "## B\nMore\n"
        assert section.level == 2


class TestTitle:
    def test_front_matter_title_wins(self) -> None:
        assert parse_markdown(CORS_DOC, "cors.md").title.startswith("CORS")

    def test_first_h1_when_no_front_matter_title(self) -> None:
        assert parse_markdown("Intro\n## Sub\n# Main\n", "x.md").title == "Main"

    def test_file_stem_as_fallback(self) -> None:
        assert parse_markdown("No headings.\n", "guide/first-steps.md").title == "first-steps"


class TestTextIsPreserved:
    def test_line_endings_and_bom_are_normalized(self) -> None:
        document = parse_markdown("﻿# A\r\nBody\rEnd\r\n", "a.md")
        assert document.text == "# A\nBody\nEnd\n"

    def test_empty_document(self) -> None:
        document = parse_markdown("", "a.md")
        assert document.text == ""
        assert len(document.sections) == 1

    @given(
        st.lists(
            st.sampled_from(
                ["# H1", "## H2", "### H3", "text", "", "```", "~~~", "   # x", "#", "a # b"]
            )
            | st.text(alphabet="#`~ ab\n", max_size=12)
        )
    )
    def test_sections_cover_text_exactly(self, lines: list[str]) -> None:
        document = parse_markdown("\n".join(lines), "a.md")
        assert "".join(section.text for section in document.sections) == document.text
        assert document.sections[0].start == 0
        assert document.sections[-1].end == len(document.text)
        for previous, current in zip(document.sections, document.sections[1:], strict=False):
            assert previous.end == current.start
        for section in document.sections:
            assert section.text == document.text[section.start : section.end]


class TestLoadCorpus:
    def test_reads_recursively_sorted_with_relative_ids(self, tmp_path: Path) -> None:
        write(tmp_path, "tutorial/cors.md", CORS_DOC)
        write(tmp_path, "advanced/b.markdown", "# B\n")
        write(tmp_path, "a.md", "# A\n")
        write(tmp_path, "notes.txt", "ignored")
        documents = load_corpus(tmp_path)
        assert [d.doc_id for d in documents] == ["a.md", "advanced/b.markdown", "tutorial/cors.md"]

    def test_custom_patterns(self, tmp_path: Path) -> None:
        write(tmp_path, "a.md", "# A\n")
        write(tmp_path, "b.markdown", "# B\n")
        assert [d.doc_id for d in load_corpus(tmp_path, ["*.md"])] == ["a.md"]

    def test_missing_root(self, tmp_path: Path) -> None:
        with pytest.raises(CorpusError, match="is not a folder"):
            load_corpus(tmp_path / "missing")

    def test_no_matching_files(self, tmp_path: Path) -> None:
        write(tmp_path, "notes.txt", "x")
        with pytest.raises(CorpusError, match="no files matching"):
            load_corpus(tmp_path)

    def test_non_utf8_file(self, tmp_path: Path) -> None:
        (tmp_path / "bad.md").write_bytes(b"# Caf\xe9\n")
        with pytest.raises(CorpusError, match=r"cannot read bad\.md"):
            load_corpus(tmp_path)

    def test_file_outside_root(self, tmp_path: Path) -> None:
        outside = write(tmp_path, "outside.md", "# X\n")
        with pytest.raises(CorpusError, match="not inside the corpus root"):
            load_markdown(outside, tmp_path / "corpus")


class TestCorpusHash:
    def test_order_does_not_matter(self) -> None:
        a, b = parse_markdown("# A\n", "a.md"), parse_markdown("# B\n", "b.md")
        assert corpus_hash([a, b]) == corpus_hash([b, a])

    def test_content_and_ids_matter(self) -> None:
        base = corpus_hash([parse_markdown("# A\n", "a.md")])
        assert corpus_hash([parse_markdown("# A!\n", "a.md")]) != base
        assert corpus_hash([parse_markdown("# A\n", "b.md")]) != base

    def test_front_matter_does_not_matter(self) -> None:
        plain = parse_markdown("# A\n", "a.md")
        with_front_matter = parse_markdown("---\nx: 1\n---\n# A\n", "a.md")
        assert corpus_hash([plain]) == corpus_hash([with_front_matter])
