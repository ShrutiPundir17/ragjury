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
GROUNDED_V1_SHA256 = "da764d8236d9dade7355787170dd0570de4aac09ff1689e68f2edf67bff86c03"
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
    @pytest.mark.parametrize("prompt_id", ["grounded_v1", "grounded_v2"])
    def test_shipped_prompts(self, prompt_id: str) -> None:
        assert prompt_id in available_prompts()
        prompt = load_prompt(prompt_id)
        assert REFUSAL in prompt.system
        assert len(prompt.sha256) == 64

    def test_render_substitutes_without_touching_braces(self) -> None:
        system, user = load_prompt("grounded_v2").render("What is {x}?", "code: {'a': 1} $HOME")
        assert "What is {x}?" in user
        assert "code: {'a': 1} $HOME" in user
        assert "$context" not in system + user

    @pytest.mark.parametrize("prompt_id", ["grounded_v99", "../secrets", "", "grounded v1"])
    def test_unknown_prompt(self, prompt_id: str) -> None:
        with pytest.raises(ConfigError, match="unknown prompt_id"):
            load_prompt(prompt_id)

    def test_v2_has_no_example_folder_to_copy(self) -> None:
        # v1's example "[docs/page.md#chunk_3]" made models prefix real ids with "docs/".
        assert "docs/page.md" in load_prompt("grounded_v1").system
        v2 = load_prompt("grounded_v2").system
        assert "#chunk_" not in v2  # no example id that could be copied as a citation
        assert "exactly as it is written on the passage's first line" in v2

    def test_ablation_prompts_add_one_rule_at_a_time(self) -> None:
        plain = load_prompt("plain_v1").system
        cite = load_prompt("cite_v1").system
        refuse = load_prompt("grounded_v2").system
        # plain_v1: no grounding, citation or refusal rule.
        assert "only" not in plain and "cite" not in plain and REFUSAL not in plain
        # cite_v1: grounding and citations, still no refusal rule.
        assert "Use only facts stated in the context" in cite
        assert "exactly as it is written on the passage's first line" in cite
        assert REFUSAL not in cite and "don't know" not in cite
        # grounded_v2 adds the refusal rule to cite_v1's rules.
        assert REFUSAL in refuse
        for rule in ("Use only facts stated in the context", "repeating its id"):
            assert rule in cite and rule in refuse

    def test_ablation_prompts_render(self) -> None:
        for prompt_id in ("plain_v1", "cite_v1"):
            system, user = load_prompt(prompt_id).render("What is CORS?", "[a.md#chunk_0]\ntext")
            assert "What is CORS?" in user and "[a.md#chunk_0]" in user and system

    def test_released_prompts_are_unchanged(self) -> None:
        # Stored runs reference these hashes; a new prompt version must get a new id.
        assert load_prompt("grounded_v1").sha256 == GROUNDED_V1_SHA256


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

    def test_extra_leading_folder_is_credited(self) -> None:
        body = "tutorial/body.md#chunk_0"
        text = "Declare a model [docs/tutorial/body.md#chunk_0]."
        assert parse_citations(text, [body, PATHS]) == ([body], [])

    def test_missing_leading_folder_is_credited(self) -> None:
        assert parse_citations("Use it [cors.md#chunk_3].", [CORS, PATHS]) == ([CORS], [])

    def test_ambiguous_short_id_is_not_credited(self) -> None:
        allowed = ["tutorial/index.md#chunk_0", "advanced/index.md#chunk_0"]
        assert parse_citations("See [index.md#chunk_0].", allowed) == ([], ["index.md#chunk_0"])

    def test_partial_names_do_not_match(self) -> None:
        # "rs.md" is the end of "tutorial/cors.md" but not a whole folder step.
        text = "See [rs.md#chunk_3] and [x/tutorial/cors.md#chunk_4]."
        assert parse_citations(text, [CORS]) == (
            [],
            ["rs.md#chunk_3", "x/tutorial/cors.md#chunk_4"],
        )

    def test_variants_of_one_id_count_once(self) -> None:
        text = f"A [{CORS}]. B [docs/{CORS}]."
        assert parse_citations(text, [CORS]) == ([CORS], [])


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
        assert request.system == load_prompt("grounded_v2").system
        assert f"[{CORS}] CORS > Use CORSMiddleware" in request.prompt
        assert "Question: How do I add CORS?\n" in request.prompt
        assert (request.temperature, request.seed, request.max_tokens) == (0.0, 42, 512)
        assert result.text == f"Add CORSMiddleware [{CORS}]."
        assert result.citations == (CORS,)
        assert result.invalid_citations == ()
        assert not result.refused
        assert result.prompt_id == "grounded_v2"
        assert result.prompt_sha256 == load_prompt("grounded_v2").sha256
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
    assert gen.prompt.prompt_id == "grounded_v2"
