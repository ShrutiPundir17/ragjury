"""Tests for ragjury.pipeline.generators. The LLM is a scripted fake."""

from __future__ import annotations

import pytest

from ragjury.config import PipelineConfig
from ragjury.exceptions import ConfigError, ProviderError
from ragjury.pipeline.chunkers import Chunk
from ragjury.pipeline.generators import (
    REFUSAL,
    LLMGenerator,
    available_prompts,
    format_context,
    is_refusal,
    load_prompt,
    make_generator,
    parse_citations,
)
from ragjury.pipeline.retrievers import RetrievedChunk
from ragjury.providers.client import LLMClient
from ragjury.providers.retry import RetryPolicy
from tests.fakes import FakeProvider

CORS = "tutorial/cors.md#chunk_3"
PATHS = "tutorial/path-params.md#chunk_0"


def hit(chunk_id: str, text: str, heading: tuple[str, ...] = (), rank: int = 1) -> RetrievedChunk:
    doc_id = chunk_id.split("#")[0]
    chunk = Chunk(chunk_id, doc_id, 0, text, 0, len(text), heading, len(text.split()))
    return RetrievedChunk(chunk, 0.9, rank)


CONTEXTS = [
    hit(CORS, "Use CORSMiddleware with allow_origins.\n", ("CORS", "Use CORSMiddleware")),
    hit(PATHS, "Declare path parameters with {item_id}.", ("Path Parameters",), rank=2),
]


def generator(script: list[str | Exception], **kwargs: object) -> tuple[LLMGenerator, FakeProvider]:
    fake = FakeProvider("ollama", script)
    client = LLMClient({"ollama": fake}, env={}, retry=RetryPolicy(max_attempts=1))
    return LLMGenerator(client, "qwen2.5:7b-instruct", **kwargs), fake  # type: ignore[arg-type]


class TestPrompts:
    def test_grounded_v1_is_shipped(self) -> None:
        assert "grounded_v1" in available_prompts()
        prompt = load_prompt("grounded_v1")
        assert REFUSAL in prompt.system
        assert len(prompt.sha256) == 64

    def test_render_substitutes_without_touching_braces(self) -> None:
        system, user = load_prompt("grounded_v1").render("What is {x}?", "code: {'a': 1} $HOME")
        assert "What is {x}?" in user
        assert "code: {'a': 1} $HOME" in user
        assert "$context" not in system + user

    @pytest.mark.parametrize("prompt_id", ["grounded_v99", "../secrets", "", "grounded v1"])
    def test_unknown_prompt(self, prompt_id: str) -> None:
        with pytest.raises(ConfigError, match="unknown prompt_id"):
            load_prompt(prompt_id)


class TestFormatContext:
    def test_lists_chunks_under_their_ids_in_rank_order(self) -> None:
        assert format_context(CONTEXTS) == (
            f"[{CORS}] CORS > Use CORSMiddleware\nUse CORSMiddleware with allow_origins.\n\n"
            f"[{PATHS}] Path Parameters\nDeclare path parameters with {{item_id}}."
        )

    def test_chunk_without_heading(self) -> None:
        assert format_context([hit("a.md#chunk_0", "text")]) == "[a.md#chunk_0]\ntext"


class TestParseCitations:
    def test_valid_and_made_up_ids(self) -> None:
        text = f"Use the middleware [{CORS}]. Also see [other.md#chunk_9] and [{CORS}]."
        assert parse_citations(text, [CORS, PATHS]) == ([CORS], ["other.md#chunk_9"])

    def test_several_ids_in_one_bracket(self) -> None:
        text = f"Both apply [{CORS}, {PATHS}; x.md#chunk_1]."
        assert parse_citations(text, [CORS, PATHS]) == ([CORS, PATHS], ["x.md#chunk_1"])

    def test_ignores_brackets_that_are_not_chunk_ids(self) -> None:
        text = "Set allow_origins=['*'] or see [the docs] and [1]."
        assert parse_citations(text, [CORS]) == ([], [])


class TestIsRefusal:
    @pytest.mark.parametrize(
        "text",
        [
            REFUSAL,
            "I don't know.",
            "  i do not know based on these documents",
            "I don\N{RIGHT SINGLE QUOTATION MARK}t know based on the provided documents.",
            '"I don\'t know based on the provided documents."',
        ],
    )
    def test_refusals(self, text: str) -> None:
        assert is_refusal(text)

    @pytest.mark.parametrize(
        "text", ["Use CORSMiddleware.", "If you don't know the origin, use a list.", ""]
    )
    def test_answers(self, text: str) -> None:
        assert not is_refusal(text)


class TestLLMGenerator:
    def test_sends_grounded_prompt_and_parses_the_answer(self) -> None:
        gen, fake = generator([f"Add CORSMiddleware [{CORS}]."], seed=42)
        result = gen.generate("  How do I add CORS? ", CONTEXTS)
        request = fake.requests[0]
        assert request.model == "qwen2.5:7b-instruct"
        assert request.system is not None and "Cite every passage" in request.system
        assert f"[{CORS}] CORS > Use CORSMiddleware" in request.prompt
        assert "Question: How do I add CORS?\n" in request.prompt
        assert (request.temperature, request.seed, request.max_tokens) == (0.0, 42, 512)
        assert result.text == f"Add CORSMiddleware [{CORS}]."
        assert result.citations == (CORS,)
        assert result.invalid_citations == ()
        assert not result.refused
        assert result.prompt_id == "grounded_v1"
        assert result.prompt_sha256 == load_prompt("grounded_v1").sha256
        assert result.completion is not None and result.completion.completion_tokens > 0

    def test_refusal_from_the_model(self) -> None:
        gen, _ = generator([REFUSAL])
        result = gen.generate("What is Kubernetes?", CONTEXTS)
        assert result.refused
        assert result.citations == ()

    def test_flags_made_up_citations(self) -> None:
        gen, _ = generator(["It works [made/up.md#chunk_7]."])
        result = gen.generate("q", CONTEXTS)
        assert result.invalid_citations == ("made/up.md#chunk_7",)

    def test_no_context_refuses_without_calling_the_model(self) -> None:
        gen, fake = generator([])
        result = gen.generate("anything", [])
        assert result.text == REFUSAL
        assert result.refused
        assert result.completion is None
        assert fake.requests == []

    def test_provider_errors_propagate(self) -> None:
        gen, _ = generator([ProviderError("model not found")])
        with pytest.raises(ProviderError, match="model not found"):
            gen.generate("q", CONTEXTS)

    def test_unknown_prompt_fails_at_construction(self) -> None:
        with pytest.raises(ConfigError):
            generator([], prompt_id="nope")


def test_make_generator_uses_config() -> None:
    client = LLMClient({"ollama": FakeProvider()}, env={})
    config = PipelineConfig(generator_model="llama3.1:8b", temperature=0.3, seed=7)
    gen = make_generator(config, client)
    assert isinstance(gen, LLMGenerator)
    assert (gen.model, gen.temperature, gen.seed) == ("llama3.1:8b", 0.3, 7)
    assert gen.prompt.prompt_id == "grounded_v1"
