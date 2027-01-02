"""Training pairs for fine-tuning the embedder and the reranker, kept apart from the golden set.

Questions are drafted by an LLM from corpus chunks that hold no golden-set gold text, so the
golden set measures models that never saw its evidence. Each kept question is paired with
the chunk it came from (the positive) and with hard negatives: chunks the base embedder
ranks highly that are not the positive, its neighbours or its section.

A question is dropped when:

- the reply is not valid JSON, or the question does not end with "?";
- it refers to "the passage" instead of standing alone;
- its supporting quote is not found in the chunk (the answer must be in the positive);
- it repeats an earlier question (80% word overlap);
- it is close to a golden-set question (cosine similarity of the base embedder at or
  above `GOLDEN_SIMILARITY`), which would leak the test set by paraphrase;
- both BM25 and the base embedder rank its positive first (nothing left to learn).

Documents, not chunks, are split into train and validation, so no validation chunk shares
a document with a training chunk.
"""

from __future__ import annotations

import hashlib
import html
import json
import random
import re
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ragjury.datagen.generate import locate_quote, parse_reply, prose_words
from ragjury.datagen.schema import GoldenQuestion
from ragjury.exceptions import ProviderError
from ragjury.pipeline.chunkers import Chunk
from ragjury.pipeline.embedders import Embedder
from ragjury.pipeline.retrievers import Retriever
from ragjury.providers.client import LLMClient

PROMPT_VERSION = "train_questions_v2"
QUESTIONS_PER_CHUNK = 8
MIN_WORDS = 40
VAL_FRACTION = 0.1
NEGATIVES = 4
NEGATIVE_DEPTH = 10
GOLDEN_SIMILARITY = 0.9
SAME_QUESTION = 0.8
MAX_TOKENS = 1000

Split = Literal["train", "val"]

SYSTEM = "You write search questions for training a retrieval model on technical documentation."
PROMPT = """Write {count} different questions that a developer might type into a search box
and that the documentation passage below answers.

Rules:
- Each question must be answerable from this passage alone.
- Make each question specific enough to have one answer in the whole FastAPI documentation:
  name the feature, class, function or parameter it is about.
- Each question must stand alone: never mention "the passage", "the text" or "the docs".
- Vary the questions: what, how, why, when, which option, which default.
- Use your own words; do not copy whole sentences from the passage.
- For each question give "quote": a phrase or sentence copied exactly, character for
  character, from the passage, that answers it.

Reply with JSON only: {{"questions": [{{"question": "...?", "quote": "..."}}]}}

Passage:
{passage}
"""

_REFERS_TO_SOURCE = re.compile(
    r"\bpassages?\b|\bthe (?:above|following|given|provided) "
    r"(?:text|documentation|docs|context|excerpt)\b|\bthis (?:text|section|page)\b",
    re.IGNORECASE,
)

Rejection = Literal[
    "invalid_reply",
    "not_a_question",
    "refers_to_source",
    "quote_not_found",
    "duplicate",
    "near_golden",
    "too_easy",
    "provider_error",
]


class Passage(BaseModel):
    """A chunk in a training pair."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    text: str


class TrainingPair(BaseModel):
    """One question with the chunk that answers it and chunks that do not.

    Attributes:
        id: Stable id from the question text and its chunk.
        question: The drafted question.
        positive: The chunk it was drafted from, which holds ``quote``.
        negatives: Hard negatives, best-ranked by the base embedder first.
        quote: The text in ``positive`` that answers the question.
        split: ``train`` or ``val``, decided by the positive's document.
    """

    model_config = ConfigDict(frozen=True)

    id: str
    question: str
    positive: Passage
    negatives: list[Passage] = Field(default_factory=list)
    quote: str
    split: Split


class _Draft(BaseModel):
    question: str
    quote: str


class _Reply(BaseModel):
    questions: list[_Draft]


@dataclass
class Draft:
    """A question that passed the per-reply checks, before the corpus-wide filters."""

    question: str
    quote: str
    chunk: Chunk


@dataclass
class TrainingReport:
    """What `TrainingDataBuilder.build` made and dropped."""

    pairs: list[TrainingPair] = field(default_factory=list)
    rejections: Counter[str] = field(default_factory=Counter)
    chunks: int = 0
    calls: int = 0
    cached_calls: int = 0

    def split(self, split: Split) -> list[TrainingPair]:
        """The pairs of one split."""
        return [pair for pair in self.pairs if pair.split == split]


def gold_chunk_ids(chunks: Iterable[Chunk], golden: Iterable[GoldenQuestion]) -> set[str]:
    """Ids of the chunks that overlap any golden-set gold span."""
    spans: dict[str, list[tuple[int, int]]] = {}
    for question in golden:
        for span in question.gold_spans:
            spans.setdefault(span.doc_id, []).append((span.start, span.end))
    return {
        chunk.chunk_id
        for chunk in chunks
        if any(
            start < chunk.end and end > chunk.start for start, end in spans.get(chunk.doc_id, [])
        )
    }


def training_chunks(
    chunks: Sequence[Chunk], golden: Iterable[GoldenQuestion], *, min_words: int = MIN_WORDS
) -> list[Chunk]:
    """Chunks to draft questions from: no gold text, and at least ``min_words`` of prose."""
    gold = gold_chunk_ids(chunks, golden)
    return [c for c in chunks if c.chunk_id not in gold and prose_words(c.text) >= min_words]


def split_documents(
    chunks: Iterable[Chunk], *, val_fraction: float = VAL_FRACTION, seed: int = 42
) -> dict[str, Split]:
    """Assign each document to ``train`` or ``val``; at least one goes to each when possible.

    Returns:
        The split of every document id.
    """
    documents = sorted({chunk.doc_id for chunk in chunks})
    random.Random(seed).shuffle(documents)
    val_count = round(len(documents) * val_fraction)
    if len(documents) > 1:
        val_count = min(max(val_count, 1), len(documents) - 1)
    return {doc: "val" if i < val_count else "train" for i, doc in enumerate(documents)}


def parse_drafts(reply: str, chunk: Chunk) -> tuple[list[Draft], list[Rejection]]:
    """Check one reply's questions against ``chunk``.

    Returns:
        The questions that passed, and a rejection reason for each one that did not.
    """
    try:
        parsed = _Reply.model_validate(parse_reply(reply))
    except (ValueError, ValidationError):
        return [], ["invalid_reply"]
    drafts: list[Draft] = []
    rejections: list[Rejection] = []
    for item in parsed.questions:
        question = " ".join(item.question.split())
        if not question.endswith("?"):
            rejections.append("not_a_question")
        elif _REFERS_TO_SOURCE.search(question):
            rejections.append("refers_to_source")
        elif not quote_found(item.quote, chunk.text):
            rejections.append("quote_not_found")
        else:
            drafts.append(Draft(question, " ".join(item.quote.split()), chunk))
    return drafts, rejections


_TAG = re.compile(r"<[^>]+>")
_QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": "'", "\u201d": "'", '"': "'"})


def _plain(text: str) -> str:
    """Text without HTML tags and entities, with one kind of quote mark."""
    return _TAG.sub("", html.unescape(text)).translate(_QUOTES)


def quote_found(quote: str, text: str) -> bool:
    """Whether ``quote`` is in ``text``.

    Whitespace, Markdown marks, HTML tags and entities and the kind of quote marks are
    ignored; too-short quotes never match (see `locate_quote`).
    """
    return locate_quote(quote, text) is not None or (
        locate_quote(_plain(quote), _plain(text)) is not None
    )


def _words(question: str) -> set[str]:
    return set(re.findall(r"\w+", question.lower()))


def drop_duplicates(drafts: Sequence[Draft]) -> tuple[list[Draft], int]:
    """Keep the first of questions whose words overlap by `SAME_QUESTION` or more.

    Returns:
        The kept drafts and how many were dropped.
    """
    kept: list[Draft] = []
    seen: list[set[str]] = []
    for draft in drafts:
        words = _words(draft.question)
        if words and any(len(words & o) / len(words | o) >= SAME_QUESTION for o in seen):
            continue
        seen.append(words)
        kept.append(draft)
    return kept, len(drafts) - len(kept)


def near_golden(
    questions: Sequence[str],
    golden: Sequence[str],
    embedder: Embedder,
    *,
    threshold: float = GOLDEN_SIMILARITY,
) -> list[bool]:
    """Whether each question is a near paraphrase of a golden-set question."""
    if not questions or not golden:
        return [False] * len(questions)
    a = _unit(np.asarray(embedder.embed_queries(list(questions)), dtype=np.float64))
    b = _unit(np.asarray(embedder.embed_queries(list(golden)), dtype=np.float64))
    return [bool(row.max() >= threshold) for row in a @ b.T]


def _unit(vectors: NDArray[np.float64]) -> NDArray[np.float64]:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    unit: NDArray[np.float64] = vectors / np.where(norms == 0, 1.0, norms)
    return unit


def related(a: Chunk, b: Chunk) -> bool:
    """Whether ``b`` is ``a``, overlaps it, or starts in the same section of the same page."""
    if a.doc_id != b.doc_id:
        return False
    return (a.start < b.end and b.start < a.end) or a.heading_path == b.heading_path


def hard_negatives(
    question: str,
    positive: Chunk,
    retriever: Retriever,
    *,
    count: int = NEGATIVES,
    depth: int = NEGATIVE_DEPTH,
) -> list[Chunk]:
    """The best-ranked chunks for ``question`` that are not related to ``positive``."""
    hits = retriever.retrieve(question, depth)
    return [hit.chunk for hit in hits if not related(positive, hit.chunk)][:count]


def is_easy(question: str, positive: Chunk, retrievers: Sequence[Retriever]) -> bool:
    """Whether every one of ``retrievers`` already ranks ``positive`` first for ``question``.

    With BM25 and the base embedder, such a question teaches the embedder nothing. One that
    only BM25 solves is kept: it is easy for keywords but not for the model being trained.
    """
    for retriever in retrievers:
        hits = retriever.retrieve(question, 1)
        if not hits or hits[0].chunk.chunk_id != positive.chunk_id:
            return False
    return bool(retrievers)


def pair_id(question: str, chunk_id: str) -> str:
    """A stable id for a question drafted from a chunk."""
    digest = hashlib.sha256(f"{chunk_id}\n{question.lower()}".encode()).hexdigest()
    return f"t-{digest[:12]}"


class TrainingDataBuilder:
    """Drafts questions from chunks with an LLM and turns them into training pairs.

    Args:
        client: LLM client.
        model: Model that drafts the questions.
        embedder: The base embedder, for the golden-set check.
        dense: Dense retriever over the negative pool, already indexed.
        keyword: BM25 retriever over the same pool, already indexed.
        golden: Golden-set questions, never used for training.
        per_chunk: Questions asked for per chunk.
        workers: LLM calls at the same time.
        seed: Seed of the LLM calls and the document split.
    """

    def __init__(
        self,
        client: LLMClient,
        model: str,
        embedder: Embedder,
        dense: Retriever,
        keyword: Retriever,
        golden: Sequence[GoldenQuestion],
        *,
        per_chunk: int = QUESTIONS_PER_CHUNK,
        workers: int = 4,
        seed: int = 42,
    ) -> None:
        self.client = client
        self.model = model
        self.embedder = embedder
        self.dense = dense
        self.keyword = keyword
        self.golden = list(golden)
        self.per_chunk = per_chunk
        self.workers = workers
        self.seed = seed

    def prompt(self, chunk: Chunk) -> str:
        """The drafting prompt for one chunk."""
        return PROMPT.format(count=self.per_chunk, passage=chunk.text)

    def build(
        self, chunks: Sequence[Chunk], progress: Callable[[str], None] | None = None
    ) -> TrainingReport:
        """Draft, filter and pair questions for ``chunks``.

        Raises:
            ProviderError: If every LLM call fails, which means the LLM is down.
        """
        report = TrainingReport(chunks=len(chunks))
        drafts: list[Draft] = []
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            for done, (chunk, reply) in enumerate(pool.map(self._draft, chunks), 1):
                if reply is None:
                    report.rejections["provider_error"] += 1
                else:
                    text, cached = reply
                    report.calls += 1
                    report.cached_calls += cached
                    kept, rejected = parse_drafts(text, chunk)
                    drafts.extend(kept)
                    report.rejections.update(rejected)
                if progress is not None and (done % 25 == 0 or done == len(chunks)):
                    progress(f"{done}/{len(chunks)} chunks drafted, {len(drafts)} questions")
        if chunks and report.calls == 0:
            raise ProviderError("every question-drafting call failed; is the LLM running?")
        drafts, duplicates = drop_duplicates(drafts)
        if duplicates:
            report.rejections["duplicate"] += duplicates
        close = near_golden([d.question for d in drafts], [q.question for q in self.golden],
                            self.embedder)  # fmt: skip
        splits = split_documents(chunks, seed=self.seed)
        for draft, is_close in zip(drafts, close, strict=True):
            if is_close:
                report.rejections["near_golden"] += 1
            elif is_easy(draft.question, draft.chunk, (self.keyword, self.dense)):
                report.rejections["too_easy"] += 1
            else:
                negatives = hard_negatives(draft.question, draft.chunk, self.dense)
                report.pairs.append(
                    TrainingPair(
                        id=pair_id(draft.question, draft.chunk.chunk_id),
                        question=draft.question,
                        positive=_passage(draft.chunk),
                        negatives=[_passage(c) for c in negatives],
                        quote=draft.quote,
                        split=splits[draft.chunk.doc_id],
                    )
                )
        return report

    def _draft(self, chunk: Chunk) -> tuple[Chunk, tuple[str, bool] | None]:
        try:
            completion = self.client.complete(
                self.prompt(chunk),
                self.model,
                system=SYSTEM,
                seed=self.seed,
                max_tokens=MAX_TOKENS,
                json_mode=True,
            )
        except ProviderError:
            return chunk, None
        return chunk, (completion.text, completion.cached)


def _passage(chunk: Chunk) -> Passage:
    return Passage(chunk_id=chunk.chunk_id, text=chunk.text)


def write_pairs(path: Path, pairs: Iterable[TrainingPair]) -> None:
    """Write pairs as JSON Lines, sorted by id so reruns give identical files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [pair.model_dump_json() for pair in sorted(pairs, key=lambda p: p.id)]
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")


def read_pairs(path: Path) -> list[TrainingPair]:
    """Read pairs written by `write_pairs`."""
    with path.open(encoding="utf-8") as handle:
        return [TrainingPair.model_validate(json.loads(line)) for line in handle if line.strip()]
