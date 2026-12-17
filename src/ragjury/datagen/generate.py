"""Draft golden-set candidate questions with an LLM, one prompt per question type.

The corpus is cut by the reference chunker (fixed, 512 tokens, 64 overlap, counted with the
embedder's tokenizer). `ChunkSampler` picks source chunks: one for factual, procedural and
numeric questions, and an anchor plus its most similar chunks from elsewhere in the corpus
for multi-hop (2 or 3 chunks) and comparison (2 chunks) questions. Sources rotate through
the documents in a seeded order, so the questions cover the whole corpus and a rerun with
the same seed picks the same chunks.

The LLM returns JSON with the question, the answer and evidence quotes copied from the
passages. Every quote must be found in a passage; its position becomes an exact
`GoldSpan`. Drafts that break a rule are not thrown away silently: they are returned as
`Rejection` records with the reason, so the prompts can be improved. Accepted drafts are
candidates for human review, not golden questions yet.

Calls run at temperature 0, so they are cached: rerunning after an interruption only pays
for the drafts not made yet.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from string import Template
from typing import TYPE_CHECKING, Any

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from ragjury.datagen.schema import (
    GENERATED_TYPES,
    Difficulty,
    GenerationInfo,
    GoldenQuestion,
    GoldSpan,
    QuestionType,
)
from ragjury.exceptions import ConfigError, ProviderError

if TYPE_CHECKING:
    from ragjury.pipeline.chunkers import Chunk
    from ragjury.pipeline.embedders import Embedder, Vectors
    from ragjury.providers.client import LLMClient

_PROMPT_PACKAGE = "ragjury.datagen.prompts"

DEFAULT_COUNTS: dict[QuestionType, int] = {
    "factual": 88,
    "multi_hop": 59,
    "comparison": 35,
    "procedural": 44,
    "numeric": 24,
}
"""About 250 candidates, in the plan's golden-set proportions (30:20:12:15:8)."""

_QUOTE_MIN_WORDS = 3
_QUOTE_MIN_CHARS = 20
"""A quote must have three words or 20 characters (e.g. one line of code) to be located."""
_MARKUP = frozenset("*`")
"""Markdown emphasis and code marks that models often drop when quoting."""
_SAME_QUESTION = 0.8
"""Word-set overlap (Jaccard) at which two questions count as duplicates."""
_COPIED_WORDS = 6
_NEAR_DUPLICATE = 0.95
_GROUP_SIZES: dict[QuestionType, int] = {"multi_hop": 2, "comparison": 2}
_THREE_HOP_EVERY = 3
MAX_FAILURES_IN_A_ROW = 3
"""Drafts in a row that may fail at the provider before the run stops: the LLM is down."""
"""Every third multi-hop draft uses three chunks instead of two."""

_WORD = re.compile(r"[A-Za-z]{2,}")
_FENCE = re.compile(r"```.*?(?:```|\Z)", re.DOTALL)
_NUMBER = re.compile(r"\b\d+(?:\.\d+)?\b|\bdefault\b", re.IGNORECASE)
_STEPS = re.compile(r"```|^\s*\d+\.\s", re.MULTILINE)
_REFERS_TO_SOURCE = re.compile(
    r"\bP\d\b|\bpassages?\b|\b(?:above|following|given|provided) "
    r"(?:text|documentation|docs|context|excerpt)\b",
    re.IGNORECASE,
)


class DatagenConfig(BaseModel):
    """Settings for drafting candidates.

    Attributes:
        model: LLM that drafts the questions: ``<provider>/<model>`` or an Ollama name.
        counts: Candidates wanted per generated question type.
        seed: Seed for chunk sampling and the LLM.
        prompt_version: Version suffix of the prompts, e.g. ``v1`` for ``factual_v1``.
        embedder: Embedding model, for its tokenizer and to pair related chunks.
        chunk_size: Reference chunk size in tokens (capped at the embedder's window).
        overlap: Reference chunk overlap in tokens.
        min_words: Chunks with fewer prose words (outside code blocks) are not used.
        attempts_per_candidate: Drafts tried per wanted candidate before giving up on a type.
        max_tokens: Cap on each reply's length, so a model that loops stops early.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = Field(default="qwen2.5:7b-instruct", min_length=1)
    counts: dict[QuestionType, int] = Field(default_factory=lambda: dict(DEFAULT_COUNTS))
    seed: int = 42
    prompt_version: str = Field(default="v2", pattern=r"^v\d+$")
    embedder: str = "BAAI/bge-small-en-v1.5"
    chunk_size: int = Field(default=512, gt=0)
    overlap: int = Field(default=64, ge=0)
    min_words: int = Field(default=60, ge=0)
    attempts_per_candidate: float = Field(default=3.0, ge=1.0)
    max_tokens: int = Field(default=600, gt=0)

    @field_validator("counts")
    @classmethod
    def _generated_types_only(cls, counts: dict[QuestionType, int]) -> dict[QuestionType, int]:
        for question_type, count in counts.items():
            if question_type not in GENERATED_TYPES:
                msg = f"{question_type} questions are written by hand, not generated"
                raise ValueError(msg)
            if count < 0:
                msg = f"count for {question_type} must be >= 0"
                raise ValueError(msg)
        return counts


def load_datagen_config(path: Path) -> DatagenConfig:
    """Load a `DatagenConfig` from YAML.

    Raises:
        ConfigError: If the file is missing, is not YAML, or has invalid settings.
    """
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return DatagenConfig.model_validate(data)
    except OSError as exc:
        msg = f"cannot read datagen config {path}: {exc}"
        raise ConfigError(msg) from exc
    except (yaml.YAMLError, ValidationError) as exc:
        msg = f"invalid datagen config {path}: {exc}"
        raise ConfigError(msg) from exc


@dataclass(frozen=True, slots=True)
class GenerationPrompt:
    """A versioned question-generation prompt.

    Attributes:
        prompt_id: File name without ``.yaml``, e.g. ``factual_v1``.
        system: System message.
        user: User message template with ``$passages``.
        sha256: Hash of the system and user text.
    """

    prompt_id: str
    system: str
    user: str
    sha256: str

    def render(self, passages: str) -> str:
        """Return the user message for these formatted passages."""
        return Template(self.user).substitute(passages=passages)


def load_generation_prompt(question_type: QuestionType, version: str = "v1") -> GenerationPrompt:
    """Load the prompt for one question type.

    Raises:
        ConfigError: If the prompt does not exist or is malformed.
    """
    prompt_id = f"{question_type}_{version}"
    try:
        text = resources.files(_PROMPT_PACKAGE).joinpath(f"{prompt_id}.yaml").read_text("utf-8")
        data = yaml.safe_load(text)
        system, user = str(data["system"]), str(data["user"])
    except (OSError, yaml.YAMLError, KeyError, TypeError) as exc:
        msg = f"cannot load generation prompt {prompt_id}: {exc}"
        raise ConfigError(msg) from exc
    if "$passages" not in user:
        msg = f"generation prompt {prompt_id} has no $passages placeholder"
        raise ConfigError(msg)
    digest = hashlib.sha256(f"{system}\n---\n{user}".encode()).hexdigest()
    return GenerationPrompt(prompt_id, system, user, digest)


def format_passages(chunks: Sequence[Chunk]) -> str:
    """Label chunks P1, P2, ... with their section titles, for the generation prompt."""
    blocks = []
    for number, chunk in enumerate(chunks, start=1):
        title = " > ".join(chunk.heading_path) or chunk.doc_id
        blocks.append(f"[P{number}] {title}\n{chunk.text.strip()}")
    return "\n\n".join(blocks)


def prose_words(text: str) -> int:
    """Count the words of ``text`` outside fenced code blocks."""
    return len(_WORD.findall(_FENCE.sub(" ", text)))


class ChunkSampler:
    """Picks source chunks for each question type, spread across the corpus.

    Args:
        chunks: Reference chunks of the whole corpus.
        embedder: Used to pair related chunks for multi-hop and comparison questions.
        seed: Seed for the document order.
        min_words: Chunks with fewer prose words are skipped.
    """

    def __init__(
        self, chunks: Sequence[Chunk], embedder: Embedder, *, seed: int, min_words: int
    ) -> None:
        self.embedder = embedder
        eligible = [chunk for chunk in chunks if prose_words(chunk.text) >= min_words]
        self._order = _round_robin(eligible, random.Random(seed))
        self._used: set[str] = set()
        self._vectors: Vectors | None = None
        self._multi_hop_drafts = 0

    @property
    def eligible(self) -> int:
        """Number of chunks long enough to draft from."""
        return len(self._order)

    def next(self, question_type: QuestionType) -> list[Chunk] | None:
        """Return the source chunks for the next draft, or ``None`` when none are left.

        Each chunk is an anchor at most once. An anchor without enough related chunks is
        skipped.
        """
        size = _GROUP_SIZES.get(question_type, 1)
        if question_type == "multi_hop":
            self._multi_hop_drafts += 1
            if self._multi_hop_drafts % _THREE_HOP_EVERY == 0:
                size = 3
        while (anchor := self._take(_PREFERENCES.get(question_type))) is not None:
            if size == 1:
                return [anchor]
            other_document = question_type == "multi_hop"
            partners = self._partners(anchor, size - 1, other_document=other_document)
            if partners:
                return [anchor, *partners]
        return None

    def _take(self, prefer: Callable[[Chunk], bool] | None) -> Chunk | None:
        unused = [chunk for chunk in self._order if chunk.chunk_id not in self._used]
        preferred = [chunk for chunk in unused if prefer is None or prefer(chunk)]
        pool = preferred or unused
        if not pool:
            return None
        self._used.add(pool[0].chunk_id)
        return pool[0]

    def _partners(self, anchor: Chunk, count: int, *, other_document: bool) -> list[Chunk]:
        """Return the chunks most similar to ``anchor`` from other documents or sections."""
        vectors = self._embeddings()
        position = {chunk.chunk_id: row for row, chunk in enumerate(self._order)}
        similarity = vectors @ vectors[position[anchor.chunk_id]]
        partners: list[Chunk] = []
        for row in np.argsort(-similarity, kind="stable"):
            candidate = self._order[int(row)]
            same_place = candidate.doc_id == anchor.doc_id and (
                other_document or candidate.heading_path[:2] == anchor.heading_path[:2]
            )
            if similarity[row] >= _NEAR_DUPLICATE or same_place:
                continue
            if any(candidate.doc_id == partner.doc_id for partner in partners):
                continue
            partners.append(candidate)
            if len(partners) == count:
                return partners
        return []

    def _embeddings(self) -> Vectors:
        if self._vectors is None:
            self._vectors = self.embedder.embed_documents([chunk.text for chunk in self._order])
        return self._vectors


_PREFERENCES: dict[QuestionType, Callable[[Chunk], bool]] = {
    "numeric": lambda chunk: bool(_NUMBER.search(_FENCE.sub(" ", chunk.text))),
    "procedural": lambda chunk: bool(_STEPS.search(chunk.text)),
}


def _round_robin(chunks: Sequence[Chunk], rng: random.Random) -> list[Chunk]:
    """Order chunks so consecutive picks come from different documents, in a seeded order."""
    by_document: dict[str, list[Chunk]] = {}
    for chunk in chunks:
        by_document.setdefault(chunk.doc_id, []).append(chunk)
    documents = sorted(by_document)
    rng.shuffle(documents)
    for document in documents:
        rng.shuffle(by_document[document])
    order: list[Chunk] = []
    for depth in range(max((len(group) for group in by_document.values()), default=0)):
        order.extend(by_document[doc][depth] for doc in documents if depth < len(by_document[doc]))
    return order


class _Evidence(BaseModel):
    passage: str | int
    quote: str


class _Draft(BaseModel):
    question: str
    answer: str
    difficulty: Difficulty
    evidence: list[_Evidence] = Field(min_length=1)

    @field_validator("difficulty", mode="before")
    @classmethod
    def _lowercase(cls, value: Any) -> Any:
        return value.strip().lower() if isinstance(value, str) else value


@dataclass(frozen=True, slots=True)
class Rejection:
    """A draft that broke a rule, kept so the prompts can be improved.

    Attributes:
        type: Question type it was drafted for.
        reason: Short code, e.g. ``quote_not_found``.
        detail: Human-readable explanation.
        source_chunk_ids: Chunks shown to the model.
        reply: The model's raw reply.
    """

    type: QuestionType
    reason: str
    detail: str
    source_chunk_ids: tuple[str, ...]
    reply: str


@dataclass
class GenerationReport:
    """What a generation run produced.

    Attributes:
        candidates: Accepted drafts, awaiting human review.
        rejections: Drafts that broke a rule.
        calls: LLM calls made.
        cached_calls: Calls answered from the cache.
        exhausted: Types that ran out of chunks or attempts before reaching their count.
    """

    candidates: list[GoldenQuestion] = field(default_factory=list)
    rejections: list[Rejection] = field(default_factory=list)
    calls: int = 0
    cached_calls: int = 0
    exhausted: list[QuestionType] = field(default_factory=list)

    def count(self, question_type: QuestionType) -> int:
        """Return the number of candidates of one type."""
        return sum(candidate.type == question_type for candidate in self.candidates)


def parse_reply(text: str) -> dict[str, Any]:
    """Extract the JSON object from a model reply, tolerating code fences and chatter.

    Raises:
        ValueError: If no JSON object can be found.
    """
    stripped = text.strip()
    candidates = [stripped]
    start, end = stripped.find("{"), stripped.rfind("}")
    if 0 <= start < end:
        candidates.append(stripped[start : end + 1])
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    msg = "no JSON object in the reply"
    raise ValueError(msg)


def locate_quote(quote: str, text: str) -> tuple[int, int] | None:
    """Find ``quote`` in ``text`` and return its span in ``text``.

    Matching ignores differences in whitespace and in Markdown ``*`` and backtick marks,
    which models often drop or merge when copying. The span covers the original text,
    marks included. Quotes under three words and 20 characters are not located: they
    would match by chance.
    """
    needle, _ = _strip_markup(quote.strip().strip("\"'"))
    if len(needle.split()) < _QUOTE_MIN_WORDS and len(needle) < _QUOTE_MIN_CHARS:
        return None
    haystack, positions = _strip_markup(text)
    found = haystack.find(needle)
    if found < 0:
        return None
    return positions[found], positions[found + len(needle) - 1] + 1


def _strip_markup(text: str) -> tuple[str, list[int]]:
    """Drop Markdown marks and collapse whitespace, keeping each kept char's position."""
    kept: list[str] = []
    positions: list[int] = []
    for position, char in enumerate(text):
        if char in _MARKUP:
            continue
        if char.isspace():
            if not kept or kept[-1] == " ":
                continue
            char = " "
        kept.append(char)
        positions.append(position)
    if kept and kept[-1] == " ":
        kept.pop()
        positions.pop()
    return "".join(kept), positions


def copies_wording(question: str, sources: Sequence[Chunk]) -> bool:
    """Whether the question repeats six or more consecutive words from the sources."""
    words = re.findall(r"\w+", question.lower())
    source = " " + " ".join(re.findall(r"\w+", " ".join(c.text for c in sources).lower())) + " "
    return any(
        f" {' '.join(words[i : i + _COPIED_WORDS])} " in source
        for i in range(len(words) - _COPIED_WORDS + 1)
    )


class QuestionGenerator:
    """Drafts candidate questions from sampled chunks.

    Args:
        client: LLM client.
        config: Generation settings.
        chunks: Reference chunks of the whole corpus.
        embedder: Embedder used to pair related chunks.
    """

    def __init__(
        self,
        client: LLMClient,
        config: DatagenConfig,
        chunks: Sequence[Chunk],
        embedder: Embedder,
    ) -> None:
        self.client = client
        self.config = config
        self.chunks = list(chunks)
        self.sampler = ChunkSampler(
            self.chunks, embedder, seed=config.seed, min_words=config.min_words
        )
        self._by_document: dict[str, list[Chunk]] = {}
        for chunk in self.chunks:
            self._by_document.setdefault(chunk.doc_id, []).append(chunk)

    def generate(self, progress: Callable[[str], None] | None = None) -> GenerationReport:
        """Draft candidates for every type in ``config.counts``.

        Raises:
            ConfigError: If a prompt is missing.
            ProviderError: If `MAX_FAILURES_IN_A_ROW` drafts in a row fail at the LLM
                after retries, which means the LLM is down. A single failing draft, e.g.
                one where the model loops until the provider aborts it, is recorded as a
                ``provider_error`` rejection instead. Finished calls stay cached, so a
                rerun continues cheaply.
        """
        report = GenerationReport()
        seen: list[set[str]] = []
        failures_in_a_row = 0
        prompts = {
            question_type: load_generation_prompt(question_type, self.config.prompt_version)
            for question_type in self.config.counts
        }  # load every prompt first, so a broken one fails before any LLM call
        for question_type, wanted in self.config.counts.items():
            prompt = prompts[question_type]
            attempts = math.ceil(wanted * self.config.attempts_per_candidate)
            for _ in range(attempts):
                if report.count(question_type) >= wanted:
                    break
                sources = self.sampler.next(question_type)
                if sources is None:
                    break
                try:
                    result = self._draft(question_type, prompt, sources, report)
                except ProviderError as exc:
                    failures_in_a_row += 1
                    if failures_in_a_row >= MAX_FAILURES_IN_A_ROW:
                        raise
                    result = _reject(question_type, "provider_error", str(exc), sources, "")
                else:
                    failures_in_a_row = 0
                if isinstance(result, Rejection):
                    report.rejections.append(result)
                elif _is_duplicate(words := _words(result.question), seen):
                    report.rejections.append(
                        _reject(question_type, "duplicate", result.question, sources, "")
                    )
                else:
                    seen.append(words)
                    report.candidates.append(result)
            if report.count(question_type) < wanted:
                report.exhausted.append(question_type)
            if progress is not None:
                progress(f"{question_type}: {report.count(question_type)}/{wanted} candidates")
        return report

    def _draft(
        self,
        question_type: QuestionType,
        prompt: GenerationPrompt,
        sources: list[Chunk],
        report: GenerationReport,
    ) -> GoldenQuestion | Rejection:
        completion = self.client.complete(
            prompt.render(format_passages(sources)),
            self.config.model,
            system=prompt.system,
            seed=self.config.seed,
            max_tokens=self.config.max_tokens,
            json_mode=True,
        )
        report.calls += 1
        report.cached_calls += completion.cached
        return self.build_candidate(question_type, prompt, sources, completion.text)

    def build_candidate(
        self,
        question_type: QuestionType,
        prompt: GenerationPrompt,
        sources: Sequence[Chunk],
        reply: str,
    ) -> GoldenQuestion | Rejection:
        """Check one reply and turn it into a candidate, or say why it was rejected."""
        try:
            draft = _Draft.model_validate(parse_reply(reply))
        except (ValueError, ValidationError) as exc:
            return _reject(question_type, "invalid_reply", str(exc).splitlines()[0], sources, reply)
        question = " ".join(draft.question.split())
        if question_type == "numeric" and not re.search(r"\d", draft.answer):
            return _reject(question_type, "no_exact_value", draft.answer, sources, reply)
        if not question.endswith("?"):
            return _reject(question_type, "not_a_question", question, sources, reply)
        if _REFERS_TO_SOURCE.search(question):
            return _reject(question_type, "refers_to_source", question, sources, reply)
        spans, missing = self._spans(draft.evidence, sources)
        if not spans:
            return _reject(question_type, "quote_not_found", "no quote found in the passages",
                           sources, reply)  # fmt: skip
        used_chunks = {chunk_id for chunk_id, _ in spans}
        if len(sources) > 1 and len(used_chunks) < 2:
            return _reject(question_type, "single_passage",
                           "evidence comes from only one passage", sources, reply)  # fmt: skip
        gold = tuple(dict.fromkeys(span for _, span in spans))
        flags = []
        if missing:
            flags.append("dropped_quotes")
        if copies_wording(question, sources):
            flags.append("copied_wording")
        return GoldenQuestion(
            id=_candidate_id(question_type, question),
            question=question,
            expected_answer=" ".join(draft.answer.split()),
            type=question_type,
            difficulty=draft.difficulty,
            answerable=True,
            gold_doc_ids=tuple(sorted({span.doc_id for span in gold})),
            gold_chunk_ids=self._overlapping_chunks(gold),
            gold_spans=gold,
            source="synthetic",
            generation=GenerationInfo(
                model=self.config.model,
                prompt_id=prompt.prompt_id,
                prompt_sha256=prompt.sha256,
                source_chunk_ids=tuple(chunk.chunk_id for chunk in sources),
                flags=tuple(flags),
            ),
        )

    def _spans(
        self, evidence: Sequence[_Evidence], sources: Sequence[Chunk]
    ) -> tuple[list[tuple[str, GoldSpan]], int]:
        """Locate each quote, first in its labelled passage, then in the others."""
        spans: list[tuple[str, GoldSpan]] = []
        missing = 0
        for item in evidence:
            labelled = _passage_index(item.passage, len(sources))
            order = sorted(range(len(sources)), key=lambda index: index != labelled)
            for index in order:
                chunk = sources[index]
                found = locate_quote(item.quote, chunk.text)
                if found is not None:
                    start, end = chunk.start + found[0], chunk.start + found[1]
                    text = chunk.text[found[0] : found[1]]
                    spans.append((chunk.chunk_id, GoldSpan(doc_id=chunk.doc_id, start=start,
                                                           end=end, text=text)))  # fmt: skip
                    break
            else:
                missing += 1
        return spans, missing

    def _overlapping_chunks(self, spans: Sequence[GoldSpan]) -> tuple[str, ...]:
        ids = [
            chunk.chunk_id
            for span in spans
            for chunk in self._by_document.get(span.doc_id, [])
            if chunk.start < span.end and span.start < chunk.end
        ]
        return tuple(dict.fromkeys(ids))


def _passage_index(label: str | int, count: int) -> int | None:
    match = re.search(r"\d+", str(label))
    index = int(match.group()) - 1 if match else -1
    return index if 0 <= index < count else None


def _normalize(question: str) -> str:
    return " ".join(re.findall(r"\w+", question.lower()))


def _words(question: str) -> set[str]:
    return set(re.findall(r"\w+", question.lower()))


def _is_duplicate(words: set[str], seen: Sequence[set[str]]) -> bool:
    """Whether a question's words overlap an earlier question's by 80% or more (Jaccard)."""
    return any(len(words & other) / len(words | other) >= _SAME_QUESTION for other in seen)


def _candidate_id(question_type: QuestionType, question: str) -> str:
    digest = hashlib.sha256(f"{question_type}\n{_normalize(question)}".encode()).hexdigest()
    return f"cand-{digest[:12]}"


def _reject(
    question_type: QuestionType, reason: str, detail: str, sources: Sequence[Chunk], reply: str
) -> Rejection:
    return Rejection(
        question_type, reason, detail, tuple(chunk.chunk_id for chunk in sources), reply
    )


def write_rejections(path: Path, rejections: Sequence[Rejection]) -> None:
    """Write rejections as JSONL, creating parent folders."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = (
        json.dumps(
            {
                "type": r.type,
                "reason": r.reason,
                "detail": r.detail,
                "source_chunk_ids": list(r.source_chunk_ids),
                "reply": r.reply,
            },
            ensure_ascii=False,
        )
        for r in rejections
    )
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")


def rejection_summary(rejections: Sequence[Rejection]) -> Mapping[str, int]:
    """Count rejections by reason, most common first."""
    counts: dict[str, int] = {}
    for rejection in rejections:
        counts[rejection.reason] = counts.get(rejection.reason, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))
