"""Write an answer from retrieved chunks: grounded, cited, and "I don't know" when unsupported.

Prompts are versioned YAML files in ``ragjury/pipeline/prompts/`` (``grounded_v2.yaml``),
chosen by `PipelineConfig.prompt_id`. Each has a ``system`` and a ``user`` template with
``$context`` and ``$question`` placeholders. A released prompt is never edited in place;
a new version gets a new id, and every `Generation` records the prompt's SHA-256.

The context lists each chunk under its id::

    [tutorial/cors.md#chunk_3] CORS > Use CORSMiddleware
    <chunk text>

so the model can cite ids in square brackets. `parse_citations` extracts them and splits
them into ids that were in the context and ids the model made up.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from importlib import resources
from string import Template
from typing import TYPE_CHECKING, Protocol

import yaml

from ragjury.exceptions import ConfigError
from ragjury.pipeline.retrievers import RetrievedChunk
from ragjury.providers.base import Completion

if TYPE_CHECKING:
    from ragjury.config import PipelineConfig
    from ragjury.providers.client import LLMClient

REFUSAL = "I don't know based on the provided documents."
"""The exact reply the grounded prompts ask for when the context is insufficient."""

_PROMPT_PACKAGE = "ragjury.pipeline.prompts"
_BRACKETS = re.compile(r"\[([^\[\]]+)\]")
_CHUNK_ID = re.compile(r"\S+#chunk_\d+")
_REFUSAL_START = re.compile(r"^\W*i (?:don't|do not) know\b")


@dataclass(frozen=True, slots=True)
class PromptTemplate:
    """A versioned prompt.

    Attributes:
        prompt_id: File name without ``.yaml``, e.g. ``grounded_v1``.
        description: What the prompt is for.
        system: System message template.
        user: User message template with ``$context`` and ``$question``.
        sha256: Hash of the system and user templates, recorded with every answer.
    """

    prompt_id: str
    description: str
    system: str
    user: str
    sha256: str

    def render(self, question: str, context: str) -> tuple[str, str]:
        """Return the (system, user) messages for one question."""
        values = {"question": question, "context": context}
        return Template(self.system).substitute(values), Template(self.user).substitute(values)


def available_prompts() -> list[str]:
    """Return the ids of the prompts shipped with RAGJury, sorted."""
    files = resources.files(_PROMPT_PACKAGE).iterdir()
    return sorted(f.name.removesuffix(".yaml") for f in files if f.name.endswith(".yaml"))


@cache
def load_prompt(prompt_id: str) -> PromptTemplate:
    """Load a prompt by id.

    Raises:
        ConfigError: If no such prompt exists or the file is malformed.
    """
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", prompt_id) or prompt_id not in available_prompts():
        msg = f"unknown prompt_id {prompt_id!r}; available: {available_prompts()}"
        raise ConfigError(msg)
    text = resources.files(_PROMPT_PACKAGE).joinpath(f"{prompt_id}.yaml").read_text("utf-8")
    data = yaml.safe_load(text)
    if not isinstance(data, dict) or not all(
        isinstance(data.get(key), str) for key in ("system", "user")
    ):
        msg = f"prompt {prompt_id} must define string 'system' and 'user' templates"
        raise ConfigError(msg)
    for placeholder in ("$context", "$question"):
        if placeholder not in data["system"] + data["user"]:
            msg = f"prompt {prompt_id} never uses {placeholder}"
            raise ConfigError(msg)
    digest = hashlib.sha256(f"{data['system']}\0{data['user']}".encode()).hexdigest()
    return PromptTemplate(
        prompt_id=prompt_id,
        description=str(data.get("description", "")),
        system=data["system"],
        user=data["user"],
        sha256=digest,
    )


def format_context(contexts: Sequence[RetrievedChunk]) -> str:
    """Lay out retrieved chunks under their ids, in rank order."""
    blocks = []
    for hit in contexts:
        heading = " > ".join(hit.chunk.heading_path)
        header = f"[{hit.chunk.chunk_id}] {heading}".rstrip()
        blocks.append(f"{header}\n{hit.chunk.text.strip()}")
    return "\n\n".join(blocks)


def _resolve(chunk_id: str, allowed: Sequence[str]) -> str | None:
    """Map a cited id onto the one context id it names, or return ``None``.

    An exact match wins. Otherwise a citation that differs from exactly one context id only
    by whole leading folders counts as that id: ``docs/tutorial/body.md#chunk_0`` or
    ``body.md#chunk_0`` both name ``tutorial/body.md#chunk_0``. Ambiguous matches resolve
    to nothing, so a vague citation is never credited to a guessed chunk.
    """
    if chunk_id in allowed:
        return chunk_id
    matches = {
        candidate
        for candidate in allowed
        if chunk_id.endswith("/" + candidate) or candidate.endswith("/" + chunk_id)
    }
    return matches.pop() if len(matches) == 1 else None


def parse_citations(text: str, allowed: Sequence[str]) -> tuple[list[str], list[str]]:
    """Find the chunk ids cited in square brackets.

    Brackets may hold several ids separated by commas or semicolons. A citation that adds or
    drops leading folders of exactly one context id is credited to that id (see `_resolve`).

    Args:
        text: The model's answer.
        allowed: Ids that were in the context.

    Returns:
        ``(valid, invalid)``: context ids the answer cites, and cited ids that name no
        context chunk, each in order of first citation without repeats.
    """
    valid: list[str] = []
    invalid: list[str] = []
    for group in _BRACKETS.findall(text):
        for candidate in re.split(r"[,;]", group):
            chunk_id = candidate.strip()
            if not _CHUNK_ID.fullmatch(chunk_id):
                continue
            resolved = _resolve(chunk_id, allowed)
            if resolved is not None and resolved not in valid:
                valid.append(resolved)
            elif resolved is None and chunk_id not in invalid:
                invalid.append(chunk_id)
    return valid, invalid


def is_refusal(text: str) -> bool:
    """Return whether an answer declines, i.e. starts with "I don't know"."""
    normalized = text.strip().lower().replace("\N{RIGHT SINGLE QUOTATION MARK}", "'")
    return bool(_REFUSAL_START.match(normalized))


@dataclass(frozen=True, slots=True)
class Generation:
    """A generated answer and how it was produced.

    Attributes:
        text: The answer.
        citations: Cited chunk ids that were in the context.
        invalid_citations: Cited ids that were not in the context (made up by the model).
        refused: Whether the answer says "I don't know".
        prompt_id: Prompt used.
        prompt_sha256: Hash of that prompt's templates.
        completion: The LLM call, or ``None`` when no call was needed (no context).
    """

    text: str
    citations: tuple[str, ...]
    invalid_citations: tuple[str, ...]
    refused: bool
    prompt_id: str
    prompt_sha256: str
    completion: Completion | None


class Generator(Protocol):
    """Writes an answer to a question from retrieved chunks."""

    def generate(self, question: str, contexts: Sequence[RetrievedChunk]) -> Generation:
        """Return the answer to ``question`` using only ``contexts``."""
        ...


class LLMGenerator:
    """Answers with an LLM and a grounded prompt.

    With no retrieved chunks there is nothing to ground an answer in, so it refuses
    without calling the model.

    Args:
        client: LLM client.
        model: Model name, e.g. ``qwen2.5:7b-instruct`` or ``groq/llama-3.3-70b-versatile``.
        prompt_id: Prompt to use.
        temperature: Sampling temperature; 0 makes answers repeatable and cacheable.
        seed: Sampling seed, where the provider supports one.
        max_tokens: Cap on answer length.
    """

    def __init__(
        self,
        client: LLMClient,
        model: str,
        *,
        prompt_id: str = "grounded_v2",
        temperature: float = 0.0,
        seed: int | None = None,
        max_tokens: int | None = 512,
    ) -> None:
        self.client = client
        self.model = model
        self.prompt = load_prompt(prompt_id)
        self.temperature = temperature
        self.seed = seed
        self.max_tokens = max_tokens

    def generate(self, question: str, contexts: Sequence[RetrievedChunk]) -> Generation:
        """Return a cited answer, or a refusal if the chunks do not support one.

        Raises:
            ProviderError: If the LLM call fails after retries.
        """
        if not contexts:
            return Generation(
                text=REFUSAL,
                citations=(),
                invalid_citations=(),
                refused=True,
                prompt_id=self.prompt.prompt_id,
                prompt_sha256=self.prompt.sha256,
                completion=None,
            )
        system, user = self.prompt.render(question.strip(), format_context(contexts))
        completion = self.client.complete(
            user,
            self.model,
            system=system,
            temperature=self.temperature,
            seed=self.seed,
            max_tokens=self.max_tokens,
        )
        text = completion.text.strip()
        valid, invalid = parse_citations(text, [hit.chunk.chunk_id for hit in contexts])
        return Generation(
            text=text,
            citations=tuple(valid),
            invalid_citations=tuple(invalid),
            refused=is_refusal(text),
            prompt_id=self.prompt.prompt_id,
            prompt_sha256=self.prompt.sha256,
            completion=completion,
        )


def make_generator(config: PipelineConfig, client: LLMClient) -> Generator:
    """Build the generator a pipeline config describes.

    Uses ``generator_model``, ``prompt_id``, ``temperature`` and ``seed``.

    Raises:
        ConfigError: If ``prompt_id`` names no shipped prompt.
    """
    return LLMGenerator(
        client,
        config.generator_model,
        prompt_id=config.prompt_id,
        temperature=config.temperature,
        seed=config.seed,
    )
