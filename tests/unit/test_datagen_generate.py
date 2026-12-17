"""Tests for ragjury.datagen.generate, with a scripted fake LLM and fake embeddings."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError
from typer.testing import CliRunner

from ragjury import cli
from ragjury.datagen import generate as gen
from ragjury.datagen.generate import (
    DEFAULT_COUNTS,
    MAX_FAILURES_IN_A_ROW,
    ChunkSampler,
    DatagenConfig,
    QuestionGenerator,
    Rejection,
    copies_wording,
    format_passages,
    load_datagen_config,
    load_generation_prompt,
    locate_quote,
    parse_reply,
    prose_words,
    rejection_summary,
    write_rejections,
)
from ragjury.datagen.schema import GENERATED_TYPES, GoldenQuestion, read_questions
from ragjury.exceptions import ConfigError, ProviderError
from ragjury.pipeline.chunkers import Chunk, FixedTokenChunker, RegexTokenizer
from ragjury.pipeline.embedders import Vectors
from ragjury.pipeline.loaders import Document, parse_markdown
from ragjury.providers.base import Completion, CompletionRequest
from ragjury.providers.client import LLMClient
from ragjury.providers.retry import RetryPolicy
from tests.fakes import FakeEncoder, FakeProvider

PROSE = (
    "FastAPI lets you declare request handlers with plain Python functions and type hints. "
    "The framework reads those hints to validate input, convert data and document the API. "
)

DOCS = {
    "cors.md": "# CORS\n\n## Setup\n\nUse CORSMiddleware to allow cross-origin requests. "
    + PROSE * 3
    + "\n\n## Defaults\n\nThe default max_age is 600 seconds for preflight caching. "
    + PROSE * 3,
    "tasks.md": "# Background tasks\n\nAdd a BackgroundTasks parameter to run work later. "
    + PROSE * 3
    + "\n\n```python\ntasks.add_task(write_log, message)\n```\n",
    "files.md": "# Files\n\nDeclare UploadFile to receive uploaded files in a request. "
    + PROSE * 3,
    "short.md": "# Short\n\nToo short to use.\n",
}


def documents() -> list[Document]:
    return [parse_markdown(text, doc_id) for doc_id, text in sorted(DOCS.items())]


def chunks(size: int = 60, overlap: int = 10) -> list[Chunk]:
    return FixedTokenChunker(size, overlap, RegexTokenizer()).chunk_all(documents())


def by_id(items: Sequence[Chunk]) -> dict[str, Chunk]:
    return {chunk.chunk_id: chunk for chunk in items}


class TopicEmbedder:
    """Embeds each chunk by its document, so chunks of one document are near-identical."""

    model_name = "fake/topic"
    _AXES = ("cors.md", "tasks.md", "files.md", "short.md")

    def __init__(self, items: Sequence[Chunk]) -> None:
        self.doc_of = {chunk.text: chunk.doc_id for chunk in items}

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        rows = []
        for text in texts:
            vector = np.full(len(self._AXES), 0.3, dtype=np.float32)
            vector[self._AXES.index(self.doc_of[text])] = 1.0
            rows.append(vector / np.linalg.norm(vector))
        return np.array(rows, dtype=np.float32)

    def embed_queries(self, texts: Sequence[str]) -> Vectors:
        return self.embed_documents(texts)


def reply(
    question: str = "Which middleware allows requests from other origins?",
    answer: str = "CORSMiddleware.",
    evidence: Sequence[tuple[str, str]] = (
        ("P1", "Use CORSMiddleware to allow cross-origin requests."),
    ),
    difficulty: str = "easy",
) -> str:
    return json.dumps(
        {
            "question": question,
            "answer": answer,
            "difficulty": difficulty,
            "evidence": [{"passage": p, "quote": q} for p, q in evidence],
        }
    )


QUOTE_P1 = "<quote P1>"
"""In a scripted reply, replaced by the first eight words of the passage the model is shown."""


class QuotingProvider(FakeProvider):
    """A `FakeProvider` whose replies can quote the passage in the prompt."""

    def complete(self, request: CompletionRequest) -> Completion:
        completion = super().complete(request)
        passage = request.prompt.split("[P1] ", 1)[1].split("\n", 1)[1]
        quote = " ".join(passage.split()[:8])
        return replace(completion, text=completion.text.replace(QUOTE_P1, quote))


def client(script: Sequence[str | Exception]) -> tuple[LLMClient, FakeProvider]:
    fake = QuotingProvider("ollama", script)
    return LLMClient({"ollama": fake}, env={}, retry=RetryPolicy(max_attempts=1)), fake


def quoting(question: str = "Which middleware allows requests from other origins?") -> str:
    """A reply that quotes whatever passage the model is shown."""
    return reply(question=question, evidence=[("P1", QUOTE_P1)])


def cors_chunk(items: Sequence[Chunk]) -> Chunk:
    return next(c for c in items if "Use CORSMiddleware" in c.text)


class TestConfig:
    def test_defaults_are_the_plans_250_candidates(self) -> None:
        config = DatagenConfig()
        assert sum(config.counts.values()) == 250
        assert set(config.counts) == set(GENERATED_TYPES)
        assert config.counts == DEFAULT_COUNTS

    def test_shipped_config_matches_the_defaults(self) -> None:
        path = Path(__file__).parents[2] / "configs" / "datagen" / "default.yaml"
        assert load_datagen_config(path) == DatagenConfig()

    @pytest.mark.parametrize("question_type", ["unanswerable", "adversarial"])
    def test_hand_written_types_cannot_be_generated(self, question_type: str) -> None:
        with pytest.raises(ValidationError, match="written by hand"):
            DatagenConfig(counts={question_type: 3})  # type: ignore[dict-item]

    def test_rejects_bad_values(self) -> None:
        with pytest.raises(ValidationError, match=">= 0"):
            DatagenConfig(counts={"factual": -1})
        with pytest.raises(ValidationError):
            DatagenConfig(prompt_version="1")
        with pytest.raises(ValidationError):
            DatagenConfig(attempts_per_candidate=0.5)

    def test_load_errors(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="cannot read"):
            load_datagen_config(tmp_path / "missing.yaml")
        bad = tmp_path / "bad.yaml"
        bad.write_text("counts: [1, 2\n")
        with pytest.raises(ConfigError, match="invalid datagen config"):
            load_datagen_config(bad)
        bad.write_text("unknown: 1\n")
        with pytest.raises(ConfigError, match="invalid datagen config"):
            load_datagen_config(bad)

    def test_empty_file_means_defaults(self, tmp_path: Path) -> None:
        empty = tmp_path / "empty.yaml"
        empty.write_text("")
        assert load_datagen_config(empty) == DatagenConfig()


V1_HASHES = {
    "factual": "3772c1871893",
    "multi_hop": "17838cb629fe",
    "comparison": "8b8f62e646b3",
    "procedural": "24cd44717c40",
    "numeric": "da393f639f02",
}
"""Pinned hashes of the released v1 prompts: never edit a released prompt."""


class TestPrompts:
    @pytest.mark.parametrize("version", ["v1", "v2"])
    @pytest.mark.parametrize("question_type", GENERATED_TYPES)
    def test_every_generated_type_has_a_prompt(self, question_type: Any, version: str) -> None:
        prompt = load_generation_prompt(question_type, version)
        assert prompt.prompt_id == f"{question_type}_{version}"
        assert len(prompt.sha256) == 64
        assert '"evidence"' in prompt.system
        rendered = prompt.render("[P1] T\ncode: {x} costs $5 and $passages")
        assert "{x} costs $5 and $passages" in rendered
        assert "$passages\n" not in rendered.split("[P1]")[0]

    @pytest.mark.parametrize("question_type", GENERATED_TYPES)
    def test_v2_only_adds_the_escaping_rule(self, question_type: Any) -> None:
        v1, v2 = (load_generation_prompt(question_type, v) for v in ("v1", "v2"))
        assert v1.user == v2.user
        assert 'host=\\"0.0.0.0\\"' in v2.system and "host=\\" not in v1.system
        assert v2.system.replace(v1.system.split("\n\nReturn only")[0], "").startswith("\n- ")

    def test_v1_prompts_are_unchanged(self) -> None:
        hashes = {t: load_generation_prompt(t, "v1").sha256[:12] for t in GENERATED_TYPES}
        assert hashes == V1_HASHES

    def test_prompts_differ_by_type(self) -> None:
        hashes = {load_generation_prompt(t).sha256 for t in GENERATED_TYPES}
        assert len(hashes) == len(GENERATED_TYPES)

    def test_missing_prompt(self) -> None:
        with pytest.raises(ConfigError, match="cannot load generation prompt factual_v9"):
            load_generation_prompt("factual", "v9")

    def test_prompt_without_placeholder(self, monkeypatch: pytest.MonkeyPatch) -> None:
        class Fake:
            def joinpath(self, name: str) -> Fake:
                return self

            def read_text(self, encoding: str) -> str:
                return "system: s\nuser: no placeholder\n"

        monkeypatch.setattr(
            gen, "resources", type("R", (), {"files": staticmethod(lambda package: Fake())})
        )
        with pytest.raises(ConfigError, match=r"no \$passages placeholder"):
            load_generation_prompt("factual")


class TestHelpers:
    def test_format_passages(self) -> None:
        a, b = chunks()[:2]
        text = format_passages([a, b])
        assert text.startswith(f"[P1] {' > '.join(a.heading_path)}\n")
        assert f"\n\n[P2] {' > '.join(b.heading_path)}\n" in text

    def test_format_passages_without_headings_uses_the_doc_id(self) -> None:
        chunk = Chunk("d.md#chunk_0", "d.md", 0, "text", 0, 4, (), 1)
        assert format_passages([chunk]) == "[P1] d.md\ntext"

    def test_prose_words_ignores_code(self) -> None:
        assert prose_words("Two words\n```python\nlots of code words here\n```\nand more") == 4
        assert prose_words("```\nunclosed fence code") == 0

    @pytest.mark.parametrize(
        "text",
        [
            '{"a": 1}',
            '```json\n{"a": 1}\n```',
            'Sure! Here it is: {"a": 1} Hope that helps.',
        ],
    )
    def test_parse_reply(self, text: str) -> None:
        assert parse_reply(text) == {"a": 1}

    @pytest.mark.parametrize("text", ["no json", "[1, 2]", "{broken", ""])
    def test_parse_reply_rejects(self, text: str) -> None:
        with pytest.raises(ValueError, match="no JSON object"):
            parse_reply(text)

    def test_copies_wording(self) -> None:
        source = cors_chunk(chunks())
        assert copies_wording(
            "Why use CORSMiddleware to allow cross-origin requests here?", [source]
        )
        assert not copies_wording("Which middleware handles other origins?", [source])


class TestLocateQuote:
    TEXT = "Intro.\n\n* Use **CORSMiddleware** to allow\n  cross-origin `requests`.\nEnd."

    def test_exact(self) -> None:
        text = "Alpha beta gamma delta."
        assert locate_quote("beta gamma delta", text) == (6, 22)

    def test_ignores_whitespace_and_markup(self) -> None:
        span = locate_quote("Use CORSMiddleware to allow cross-origin requests.", self.TEXT)
        assert span is not None
        assert self.TEXT[span[0] : span[1]] == (
            "Use **CORSMiddleware** to allow\n  cross-origin `requests`."
        )

    def test_strips_surrounding_quotes(self) -> None:
        assert locate_quote('"beta gamma delta"', "Alpha beta gamma delta.") == (6, 22)

    def test_short_quotes_are_not_located(self) -> None:
        assert locate_quote("beta gamma", "Alpha beta gamma delta.") is None

    def test_a_long_code_line_is_located(self) -> None:
        text = "Pin it:\n\nfastapi>=0.45.0,<0.46.0\n"
        assert locate_quote("fastapi>=0.45.0,<0.46.0", text) == (9, 32)

    def test_missing_quote(self) -> None:
        assert locate_quote("this sentence is not there", self.TEXT) is None

    @given(
        st.lists(st.sampled_from(["word", "code", "*", "`", " ", "\n", "x1", "."]), max_size=60),
        st.data(),
    )
    def test_any_substring_is_found_as_itself_or_an_equivalent(
        self, parts: list[str], data: st.DataObject
    ) -> None:
        text = "".join(parts)
        start = data.draw(st.integers(0, len(text)))
        end = data.draw(st.integers(start, len(text)))
        quote = text[start:end]
        span = locate_quote(quote, text)
        normalized = " ".join(quote.replace("*", "").replace("`", "").split())
        if span is None:
            assert len(normalized.split()) < 3 and len(normalized) < 20
        else:
            found = text[span[0] : span[1]]
            assert " ".join(found.replace("*", "").replace("`", "").split()) == normalized


class TestChunkSampler:
    def sampler(self, items: Sequence[Chunk] | None = None, **kwargs: Any) -> ChunkSampler:
        items = list(items or chunks())
        options = {"seed": 1, "min_words": 20, **kwargs}
        return ChunkSampler(items, TopicEmbedder(items), **options)

    def test_skips_short_chunks(self) -> None:
        sampler = self.sampler()
        assert sampler.eligible == sum(prose_words(c.text) >= 20 for c in chunks())
        assert all(c.doc_id != "short.md" for c in sampler._order)

    def test_single_chunk_types_rotate_documents_and_never_repeat(self) -> None:
        sampler = self.sampler()
        picks = []
        while (group := sampler.next("factual")) is not None:
            picks.extend(group)
        ids = [c.chunk_id for c in picks]
        assert len(ids) == len(set(ids)) == sampler.eligible
        assert len({c.doc_id for c in picks[:3]}) == 3

    def test_same_seed_same_order(self) -> None:
        def first_five(seed: int) -> list[str]:
            sampler = self.sampler(seed=seed)
            return [sampler.next("factual")[0].chunk_id for _ in range(5)]  # type: ignore[index]

        assert first_five(7) == first_five(7)
        assert first_five(7) != first_five(8) or first_five(7) != first_five(9)

    def test_numeric_prefers_chunks_with_values(self) -> None:
        group = self.sampler().next("numeric")
        assert group is not None
        assert "600" in group[0].text

    def test_procedural_prefers_steps_or_code(self) -> None:
        group = self.sampler().next("procedural")
        assert group is not None
        assert "```" in group[0].text

    def test_multi_hop_pairs_chunks_from_other_documents(self) -> None:
        sampler = self.sampler()
        sizes = []
        for _ in range(3):
            group = sampler.next("multi_hop")
            assert group is not None
            assert len({c.doc_id for c in group}) == len(group)
            sizes.append(len(group))
        assert sizes == [2, 2, 3]

    def test_comparison_may_pair_other_sections_of_one_document(self) -> None:
        cors = [c for c in chunks() if c.doc_id == "cors.md"]
        setup = next(c for c in cors if c.heading_path[-1] == "Setup")
        defaults = next(c for c in cors if c.heading_path[-1] == "Defaults")
        # FakeEncoder hashes text, so the two sections are related but not duplicates.
        pair = [setup, defaults]
        group = ChunkSampler(pair, FakeEncoder(), seed=1, min_words=0).next("comparison")
        assert group is not None
        assert {c.chunk_id for c in group} == {setup.chunk_id, defaults.chunk_id}
        assert ChunkSampler(pair, FakeEncoder(), seed=1, min_words=0).next("multi_hop") is None

    def test_near_duplicates_are_not_partners(self) -> None:
        items = [c for c in chunks() if c.doc_id in ("cors.md", "tasks.md")]

        class Same(TopicEmbedder):
            def embed_documents(self, texts: Sequence[str]) -> Vectors:
                return np.full((len(texts), 2), 1 / np.sqrt(2), dtype=np.float32)

        sampler = ChunkSampler(items, Same(items), seed=1, min_words=0)
        assert sampler.next("multi_hop") is None

    def test_partners_come_from_different_documents(self) -> None:
        items = [c for c in chunks() if c.doc_id in ("cors.md", "tasks.md", "files.md")]
        anchor = next(c for c in items if c.doc_id == "cors.md")
        tasks = [c for c in items if c.doc_id == "tasks.md"]
        assert len(tasks) >= 2
        angle = {"cors.md": 0.0, "tasks.md": 0.5, "files.md": 1.0}

        class Ranked(TopicEmbedder):
            """Both tasks.md chunks rank above files.md for the cors.md anchor."""

            def embed_documents(self, texts: Sequence[str]) -> Vectors:
                rows = [
                    [np.cos(angle[self.doc_of[t]]), np.sin(angle[self.doc_of[t]])] for t in texts
                ]
                return np.array(rows, dtype=np.float32)

        sampler = ChunkSampler(items, Ranked(items), seed=1, min_words=0)
        partners = sampler._partners(anchor, 2, other_document=True)
        assert [p.doc_id for p in partners] == ["tasks.md", "files.md"]

    def test_embeds_once(self) -> None:
        items = chunks()
        encoder = FakeEncoder()
        sampler = ChunkSampler(items, encoder, seed=1, min_words=20)
        sampler.next("comparison")
        sampler.next("comparison")
        assert len(encoder.calls) == 1


class TestGenerator:
    def generator(
        self, script: Sequence[str | Exception], **counts: int
    ) -> tuple[QuestionGenerator, FakeProvider]:
        items = chunks()
        llm, fake = client(script)
        config = DatagenConfig(counts=counts or {"factual": 1}, min_words=20)  # type: ignore[arg-type]
        return QuestionGenerator(llm, config, items, TopicEmbedder(items)), fake

    def test_builds_a_candidate_with_exact_spans(self) -> None:
        generator, fake = self.generator([])
        items = chunks()
        source = cors_chunk(items)
        prompt = load_generation_prompt("factual")
        result = generator.build_candidate("factual", prompt, [source], reply())
        assert isinstance(result, GoldenQuestion)
        assert result.id.startswith("cand-") and result.reviewed_by is None
        assert result.answerable and result.source == "synthetic"
        span = result.gold_spans[0]
        document = next(d for d in documents() if d.doc_id == "cors.md")
        assert document.text[span.start : span.end] == span.text
        assert span.text == "Use CORSMiddleware to allow cross-origin requests."
        overlapping = [
            c.chunk_id
            for c in items
            if c.doc_id == "cors.md" and c.start < span.end and span.start < c.end
        ]
        assert result.gold_chunk_ids == tuple(overlapping)
        assert result.generation is not None
        assert result.generation.prompt_id == "factual_v1"
        assert result.generation.source_chunk_ids == (source.chunk_id,)
        assert result.generation.flags == ()
        assert fake.requests == []

    def test_quote_in_a_mislabelled_passage_is_still_found(self) -> None:
        generator, _ = self.generator([])
        items = chunks()
        other = next(c for c in items if c.doc_id == "files.md")
        result = generator.build_candidate(
            "comparison",
            load_generation_prompt("comparison"),
            [other, cors_chunk(items)],
            reply(
                question="How do CORS setup and file uploads differ?",
                evidence=[
                    ("P1", "Use CORSMiddleware to allow cross-origin requests."),
                    ("P9", "Declare UploadFile to receive uploaded files in a request."),
                ],
            ),
        )
        assert isinstance(result, GoldenQuestion)
        assert result.gold_doc_ids == ("cors.md", "files.md")

    @pytest.mark.parametrize(
        ("question_type", "text", "reason"),
        [
            ("factual", "not json at all", "invalid_reply"),
            ("factual", json.dumps({"question": "Q?"}), "invalid_reply"),
            ("factual", reply(difficulty="trivial"), "invalid_reply"),
            ("factual", reply(question="Tell me about CORS."), "not_a_question"),
            (
                "factual",
                reply(question="What does the passage say about CORS?"),
                "refers_to_source",
            ),
            ("factual", reply(question="What does P1 recommend?"), "refers_to_source"),
            (
                "factual",
                reply(evidence=[("P1", "a sentence that is not there")]),
                "quote_not_found",
            ),
            ("numeric", reply(answer="Several years."), "no_exact_value"),
        ],
    )
    def test_rejections(self, question_type: Any, text: str, reason: str) -> None:
        generator, _ = self.generator([])
        source = cors_chunk(chunks())
        prompt = load_generation_prompt(question_type)
        result = generator.build_candidate(question_type, prompt, [source], text)
        assert isinstance(result, Rejection)
        assert result.reason == reason
        assert result.reply == text
        assert result.source_chunk_ids == (source.chunk_id,)

    def test_multi_passage_types_need_two_passages_of_evidence(self) -> None:
        generator, _ = self.generator([])
        items = chunks()
        other = next(c for c in items if c.doc_id == "files.md")
        result = generator.build_candidate(
            "multi_hop", load_generation_prompt("multi_hop"), [cors_chunk(items), other], reply()
        )
        assert isinstance(result, Rejection)
        assert result.reason == "single_passage"

    def test_flags_for_the_reviewer(self) -> None:
        generator, _ = self.generator([])
        text = reply(
            question="Should I use CORSMiddleware to allow cross-origin requests?",
            evidence=[
                ("P1", "Use CORSMiddleware to allow cross-origin requests."),
                ("P1", "a quote the model made up entirely"),
            ],
        )
        result = generator.build_candidate(
            "factual", load_generation_prompt("factual"), [cors_chunk(chunks())], text
        )
        assert isinstance(result, GoldenQuestion)
        assert result.generation is not None
        assert result.generation.flags == ("dropped_quotes", "copied_wording")

    def test_generate_stops_at_the_count_and_sends_json_mode(self) -> None:
        generator, fake = self.generator([quoting(), quoting("Another one here?")])
        messages: list[str] = []
        report = generator.generate(progress=messages.append)
        assert len(report.candidates) == 1
        assert report.calls == 1 and report.cached_calls == 0
        assert report.exhausted == []
        assert messages == ["factual: 1/1 candidates"]
        request = fake.requests[0]
        assert request.json_mode and request.temperature == 0 and request.seed == 42
        assert request.max_tokens == 600
        assert request.system == load_generation_prompt("factual", "v2").system
        assert "[P1]" in request.prompt

    def test_generate_retries_after_rejections_and_records_them(self) -> None:
        generator, fake = self.generator(["garbage", quoting()])
        report = generator.generate()
        assert len(report.candidates) == 1
        assert [r.reason for r in report.rejections] == ["invalid_reply"]
        assert len(fake.requests) == 2
        sources = [r.prompt for r in fake.requests]
        assert sources[0] != sources[1]

    def test_duplicates_are_rejected(self) -> None:
        same = quoting("Which middleware allows requests from other origins?")
        near = quoting("Which middleware allows requests from the other origins?")
        generator, _ = self.generator([same, near, quoting("How do I upload files?")], factual=2)
        report = generator.generate()
        assert [r.reason for r in report.rejections] == ["duplicate"]
        assert len(report.candidates) == 2

    def test_runs_out_of_attempts(self) -> None:
        generator, fake = self.generator(["bad"] * 10)
        report = generator.generate()
        assert report.candidates == []
        assert report.exhausted == ["factual"]
        assert len(fake.requests) == 3  # 1 wanted x 3 attempts

    def test_runs_out_of_chunks(self) -> None:
        generator, fake = self.generator(["bad"] * 100, factual=50)
        report = generator.generate()
        assert report.exhausted == ["factual"]
        assert len(fake.requests) == generator.sampler.eligible

    def test_a_broken_prompt_fails_before_any_call(self) -> None:
        items = chunks()
        llm, fake = client([reply()])
        config = DatagenConfig(counts={"factual": 1}, prompt_version="v9")
        with pytest.raises(ConfigError, match="factual_v9"):
            QuestionGenerator(llm, config, items, TopicEmbedder(items)).generate()
        assert fake.requests == []

    def test_a_failing_draft_is_rejected_and_the_run_goes_on(self) -> None:
        looping = ProviderError("ollama: HTTP 500: token repeat limit reached")
        generator, fake = self.generator([looping, quoting()])
        report = generator.generate()
        assert len(report.candidates) == 1
        assert [r.reason for r in report.rejections] == ["provider_error"]
        assert "token repeat limit" in report.rejections[0].detail
        assert len(fake.requests) == 2

    def test_failures_in_a_row_stop_the_run(self) -> None:
        down = ProviderError("ollama: connection refused")
        generator, fake = self.generator([down] * MAX_FAILURES_IN_A_ROW, factual=5)
        with pytest.raises(ProviderError, match="connection refused"):
            generator.generate()
        assert len(fake.requests) == MAX_FAILURES_IN_A_ROW

    def test_a_success_resets_the_failure_count(self) -> None:
        down = ProviderError("blip")
        script: list[str | Exception] = [down, down, quoting(), down, down, quoting("Why?")]
        generator, _ = self.generator(script, factual=2)
        report = generator.generate()
        assert len(report.candidates) == 2
        assert [r.reason for r in report.rejections] == ["provider_error"] * 4


def test_rejections_file_and_summary(tmp_path: Path) -> None:
    rejections = [
        Rejection("factual", "quote_not_found", "d", ("a#chunk_0",), "r"),
        Rejection("numeric", "invalid_reply", "d", ("b#chunk_0",), "r"),
        Rejection("factual", "quote_not_found", "d", ("c#chunk_0",), "r"),
    ]
    path = tmp_path / "out" / "rejected.jsonl"
    write_rejections(path, rejections)
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert lines[0] == {
        "type": "factual",
        "reason": "quote_not_found",
        "detail": "d",
        "source_chunk_ids": ["a#chunk_0"],
        "reply": "r",
    }
    assert rejection_summary(rejections) == {"quote_not_found": 2, "invalid_reply": 1}


class TestGenerateCommand:
    def test_writes_candidates_and_rejections(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        corpus = tmp_path / "corpus"
        for doc_id, text in DOCS.items():
            (corpus / doc_id).parent.mkdir(parents=True, exist_ok=True)
            (corpus / doc_id).write_text(text)
        config = tmp_path / "datagen.yaml"
        config.write_text("counts:\n  factual: 1\nchunk_size: 60\noverlap: 10\nmin_words: 20\n")
        fake = QuotingProvider("ollama", ["not json", quoting()])
        monkeypatch.setattr(
            cli, "LLMClient", lambda cache: LLMClient({"ollama": fake}, cache=cache)
        )
        monkeypatch.setattr(cli, "make_embedder", lambda config, cache_path: FakeEncoder())
        out, rejected = tmp_path / "c.jsonl", tmp_path / "r.jsonl"
        result = CliRunner().invoke(
            cli.app,
            ["golden", "generate", "-c", str(config), "--corpus", str(corpus),
             "--out", str(out), "--rejected-out", str(rejected),
             "--cache-dir", str(tmp_path / "cache")],
        )  # fmt: skip
        assert result.exit_code == 0, result.output
        assert "Wrote 1 candidates" in result.output
        assert "Rejected 1 drafts (invalid_reply 1)" in result.output
        assert "LLM calls: 2 (0 from cache)" in result.output
        assert len(read_questions(out)) == 1
        assert json.loads(rejected.read_text())["reason"] == "invalid_reply"

    def test_missing_corpus(self, tmp_path: Path) -> None:
        result = CliRunner().invoke(
            cli.app, ["golden", "generate", "--corpus", str(tmp_path / "nope")]
        )
        assert result.exit_code == 1
        assert "make corpus" in result.output

    def test_bad_config(self, tmp_path: Path) -> None:
        corpus = tmp_path / "corpus"
        corpus.mkdir()
        result = CliRunner().invoke(
            cli.app,
            ["golden", "generate", "-c", str(tmp_path / "nope.yaml"), "--corpus", str(corpus)],
        )
        assert result.exit_code == 1
        assert "cannot read datagen config" in result.output

    def test_warns_when_a_type_falls_short(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        corpus = tmp_path / "corpus"
        corpus.mkdir()
        (corpus / "cors.md").write_text(DOCS["cors.md"])
        config = tmp_path / "datagen.yaml"
        config.write_text("counts:\n  numeric: 1\nchunk_size: 60\noverlap: 10\nmin_words: 20\n")
        fake = FakeProvider("ollama", ["bad"] * 10)
        monkeypatch.setattr(
            cli, "LLMClient", lambda cache: LLMClient({"ollama": fake}, cache=cache)
        )
        monkeypatch.setattr(cli, "make_embedder", lambda config, cache_path: FakeEncoder())
        result = CliRunner().invoke(
            cli.app,
            ["golden", "generate", "-c", str(config), "--corpus", str(corpus),
             "--out", str(tmp_path / "c.jsonl"), "--rejected-out", str(tmp_path / "r.jsonl"),
             "--cache-dir", str(tmp_path / "cache")],
        )  # fmt: skip
        assert result.exit_code == 0, result.output
        assert "Fewer candidates than asked for: numeric" in result.output
