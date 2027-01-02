"""Tests for the fine-tuning training data builder."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from ragjury.datagen.schema import GoldenQuestion, GoldSpan
from ragjury.exceptions import ProviderError
from ragjury.pipeline.chunkers import Chunk
from ragjury.pipeline.embedders import Vectors
from ragjury.pipeline.retrievers import BM25Retriever, RetrievedChunk
from ragjury.providers.base import Completion, CompletionRequest
from ragjury.providers.client import LLMClient
from ragjury.training.data import (
    Draft,
    Passage,
    TrainingDataBuilder,
    TrainingPair,
    TrainingReport,
    drop_duplicates,
    gold_chunk_ids,
    hard_negatives,
    is_easy,
    near_golden,
    pair_id,
    parse_drafts,
    quote_found,
    read_pairs,
    related,
    split_documents,
    training_chunks,
    write_pairs,
)

PROSE = " ".join(["word"] * 45)


def chunk(
    doc: str,
    index: int,
    text: str = PROSE,
    start: int | None = None,
    heading: tuple[str, ...] = ("H",),
) -> Chunk:
    start = index * 1000 if start is None else start
    return Chunk(
        chunk_id=f"{doc}#chunk_{index}",
        doc_id=doc,
        index=index,
        text=text,
        start=start,
        end=start + len(text),
        heading_path=heading,
        token_count=len(text.split()),
    )


def golden(qid: str, spans: Sequence[GoldSpan], text: str = "golden question?") -> GoldenQuestion:
    return GoldenQuestion(
        id=qid,
        question=text,
        expected_answer="answer",
        type="factual",
        difficulty="easy",
        answerable=True,
        gold_doc_ids=tuple(sorted({s.doc_id for s in spans})),
        gold_spans=tuple(spans),
        source="human",
        reviewed_by="Tester",
    )


def gold_span(doc: str, start: int, end: int) -> GoldSpan:
    return GoldSpan(doc_id=doc, start=start, end=end, text="x" * (end - start))


def test_gold_chunks_are_those_overlapping_a_gold_span() -> None:
    chunks = [chunk("a.md", 0), chunk("a.md", 1), chunk("b.md", 0)]
    gold = [golden("q1", [gold_span("a.md", 1010, 1020)])]
    assert gold_chunk_ids(chunks, gold) == {"a.md#chunk_1"}
    # A span ending where a chunk starts does not overlap it.
    touching = [golden("q2", [gold_span("a.md", 200, 1000)])]
    assert gold_chunk_ids(chunks, touching) == {"a.md#chunk_0"}


def test_training_chunks_leave_out_gold_and_short_chunks() -> None:
    chunks = [chunk("a.md", 0), chunk("a.md", 1), chunk("b.md", 0, "too short")]
    gold = [golden("q1", [gold_span("a.md", 0, 10)])]
    assert [c.chunk_id for c in training_chunks(chunks, gold)] == ["a.md#chunk_1"]


def test_split_is_by_document_and_repeatable() -> None:
    chunks = [chunk(f"d{i}.md", j) for i in range(20) for j in range(3)]
    splits = split_documents(chunks, val_fraction=0.1, seed=1)
    assert len(splits) == 20 and list(splits.values()).count("val") == 2
    assert splits == split_documents(reversed(chunks), val_fraction=0.1, seed=1)
    assert split_documents([chunk("a.md", 0), chunk("b.md", 0)], val_fraction=0.0)
    assert list(split_documents([chunk("a.md", 0), chunk("b.md", 0)]).values()).count("val") == 1
    assert split_documents([chunk("a.md", 0)]) == {"a.md": "train"}


CODE_CHUNK = chunk(
    "a.md", 0, 'Set "max_age" to 600 seconds. Will watch <u>http://x</u> &#39;/app&#39; now.'
)


@pytest.mark.parametrize(
    ("quote", "found"),
    [
        ('Set "max_age" to 600 seconds.', True),
        ("Set 'max_age' to 600 seconds.", True),  # quote style
        ("Set \u201cmax_age\u201d to 600 seconds.", True),  # curly quotes
        ("Will watch http://x '/app' now.", True),  # tags and entities
        ("Set max_age to 900 seconds.", False),
        ("600", False),  # too short to trust
    ],
)
def test_quote_found(quote: str, found: bool) -> None:
    assert quote_found(quote, CODE_CHUNK.text) is found


def reply(*items: tuple[str, str]) -> str:
    return json.dumps({"questions": [{"question": q, "quote": s} for q, s in items]})


def test_parse_drafts_checks_each_question() -> None:
    source = chunk("a.md", 0, "The max_age option sets how long browsers cache CORS responses.")
    text = reply(
        ("What does the max_age option of CORSMiddleware set?", "sets how long browsers cache"),
        ("What does max_age set", "sets how long browsers cache"),
        ("What does the passage say about max_age?", "sets how long browsers cache"),
        ("How long is the CORS cache by default?", "defaults to ten minutes always"),
    )
    drafts, rejected = parse_drafts(text, source)
    assert [d.question for d in drafts] == ["What does the max_age option of CORSMiddleware set?"]
    assert rejected == ["not_a_question", "refers_to_source", "quote_not_found"]
    assert parse_drafts("not json", source) == ([], ["invalid_reply"])
    assert parse_drafts('{"questions": "nope"}', source) == ([], ["invalid_reply"])


def test_drop_duplicates_keeps_the_first() -> None:
    c = chunk("a.md", 0)
    drafts = [
        Draft("How do I enable CORS in FastAPI?", "q", c),
        Draft("How do I enable CORS in FastAPI apps?", "q", c),
        Draft("Which port does Uvicorn use by default?", "q", c),
    ]
    kept, dropped = drop_duplicates(drafts)
    assert [d.question for d in kept] == [drafts[0].question, drafts[2].question] and dropped == 1


class TableEmbedder:
    """Maps known texts to fixed vectors; anything else gets the last axis."""

    def __init__(self, table: dict[str, list[float]]) -> None:
        self.table = table

    @property
    def model_name(self) -> str:
        return "table"

    def _vec(self, texts: Sequence[str]) -> Vectors:
        return np.array([self.table.get(t, [0.0, 0.0, 1.0]) for t in texts], dtype=np.float32)

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        return self._vec(texts)

    def embed_queries(self, texts: Sequence[str]) -> Vectors:
        return self._vec(texts)


def test_near_golden_flags_paraphrases() -> None:
    embedder = TableEmbedder({"same?": [1, 0, 0], "close?": [0.95, 0.31, 0], "far?": [0, 1, 0],
                              "gold?": [1, 0, 0]})  # fmt: skip
    assert near_golden(["same?", "close?", "far?"], ["gold?"], embedder) == [True, True, False]
    assert near_golden(["same?"], [], embedder) == [False]
    assert near_golden([], ["gold?"], embedder) == []


class ListRetriever:
    """Returns chunks in a fixed order, whatever the query."""

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self.chunks = list(chunks)

    def index(self, chunks: Sequence[Chunk]) -> None:
        pass

    def retrieve(self, query: str, top_k: int) -> list[RetrievedChunk]:
        return [RetrievedChunk(c, 1.0 / (i + 1), i + 1) for i, c in enumerate(self.chunks[:top_k])]


def test_related_chunks_are_never_negatives() -> None:
    positive = chunk("a.md", 1, start=1000, heading=("Intro",))
    overlapping = chunk("a.md", 2, start=1020, heading=("Other",))
    same_section = chunk("a.md", 5, start=5000, heading=("Intro",))
    other_section = chunk("a.md", 6, start=6000, heading=("Other",))
    other_page = chunk("b.md", 1, start=1000, heading=("Intro",))
    assert related(positive, positive) and related(positive, overlapping)
    assert related(positive, same_section)
    assert not related(positive, other_section) and not related(positive, other_page)
    ranked = [positive, overlapping, same_section, other_page, other_section]
    negatives = hard_negatives("q?", positive, ListRetriever(ranked), count=4)
    assert [c.chunk_id for c in negatives] == ["b.md#chunk_1", "a.md#chunk_6"]
    assert len(hard_negatives("q?", positive, ListRetriever(ranked), count=1)) == 1


def test_easy_only_when_every_retriever_ranks_the_positive_first() -> None:
    a, b = chunk("a.md", 0), chunk("b.md", 0)
    assert is_easy("q?", a, [ListRetriever([a, b]), ListRetriever([a])])
    assert not is_easy("q?", a, [ListRetriever([a, b]), ListRetriever([b, a])])
    assert not is_easy("q?", a, [ListRetriever([])])
    assert not is_easy("q?", a, [])


def test_pairs_round_trip_sorted(tmp_path: Path) -> None:
    builder_chunks = [chunk("a.md", 0), chunk("b.md", 0)]
    pairs = [
        TrainingPair(id=pair_id(q, c.chunk_id), question=q,
                     positive=Passage(chunk_id=c.chunk_id, text=c.text), quote="w", split="train")
        for q, c in zip(["Zed?", "Alpha?"], builder_chunks, strict=True)
    ]  # fmt: skip
    path = tmp_path / "out" / "train.jsonl"
    write_pairs(path, pairs)
    assert read_pairs(path) == sorted(pairs, key=lambda p: p.id)
    assert pair_id("Q?", "a#chunk_0") == pair_id("q?", "a#chunk_0") != pair_id("Q?", "b")


class PassageProvider:
    """Replies by looking up which passage the prompt holds."""

    name = "ollama"

    def __init__(self, replies: dict[str, str | Exception]) -> None:
        self.replies = replies

    def complete(self, request: CompletionRequest) -> Completion:
        for marker, text in self.replies.items():
            if marker in request.prompt:
                if isinstance(text, Exception):
                    raise text
                return Completion(text=text, provider="ollama", model=request.model,
                                  prompt_tokens=1, completion_tokens=1, latency_ms=1.0)  # fmt: skip
        raise AssertionError("unexpected prompt")

    def close(self) -> None:
        pass


CORS_TEXT = "CORSMiddleware takes allow_origins, a list of origins that may call the API. "
CORS = chunk("cors.md", 0, CORS_TEXT + PROSE, heading=("CORS",))
PORT = chunk("run.md", 0, "Uvicorn listens on port 8000 unless you pass the port option. " + PROSE,
             heading=("Run",))  # fmt: skip
NOISE = chunk("other.md", 0, "Templates render HTML with Jinja2 and a request object. " + PROSE)


def build(
    replies: dict[str, str | Exception], gold_text: str = "unrelated golden?"
) -> TrainingReport:
    pool = [CORS, PORT, NOISE]
    keyword = BM25Retriever()
    keyword.index(pool)
    client = LLMClient({"ollama": PassageProvider(replies)}, cache=None)
    embedder = TableEmbedder(
        {gold_text: [1, 0, 0], "Which origins may call a FastAPI API?": [1, 0, 0]}
    )
    builder = TrainingDataBuilder(
        client, "qwen", embedder, ListRetriever([NOISE, PORT, CORS]), keyword,
        [golden("q1", [gold_span("x.md", 0, 5)], gold_text)], per_chunk=3, workers=2,
    )  # fmt: skip
    return builder.build([CORS, PORT])


def test_builder_makes_pairs_with_negatives_and_reasons() -> None:
    replies: dict[str, str | Exception] = {
        "allow_origins": reply(
            ("What does the allow_origins parameter of CORSMiddleware list?", "a list of origins"),
            ("Which origins may call a FastAPI API?", "a list of origins that may call"),
            ("What is CORS?", "nowhere in the chunk at all"),
        ),
        "port 8000": reply(
            ("Which port does Uvicorn listen on by default?", "listens on port 8000")
        ),
    }
    report = build(replies)
    assert report.calls == 2 and report.chunks == 2
    pairs = {p.question: p for p in report.pairs}
    assert set(pairs) == {
        "What does the allow_origins parameter of CORSMiddleware list?",
        "Which port does Uvicorn listen on by default?",
    }
    cors = pairs["What does the allow_origins parameter of CORSMiddleware list?"]
    assert cors.positive.chunk_id == "cors.md#chunk_0"
    assert [n.chunk_id for n in cors.negatives] == ["other.md#chunk_0", "run.md#chunk_0"]
    assert {p.split for p in report.pairs} == {"train", "val"}
    assert report.rejections == {"quote_not_found": 1, "near_golden": 1}


def test_builder_drops_questions_both_retrievers_solve() -> None:
    replies: dict[str, str | Exception] = {
        "allow_origins": reply(("Which origins does allow_origins list?", "a list of origins")),
        "port 8000": ProviderError("boom"),
    }
    pool = [CORS, PORT]
    keyword = BM25Retriever()
    keyword.index(pool)
    client = LLMClient({"ollama": PassageProvider(replies)}, cache=None)
    builder = TrainingDataBuilder(client, "qwen", TableEmbedder({}), ListRetriever([CORS]),
                                       keyword, [], workers=1)  # fmt: skip
    report = builder.build([CORS, PORT])
    assert report.pairs == [] and report.rejections == {"too_easy": 1, "provider_error": 1}


def test_builder_fails_when_the_llm_is_down() -> None:
    with pytest.raises(ProviderError, match="every question-drafting call failed"):
        build({"allow_origins": ProviderError("down"), "port 8000": ProviderError("down")})


def test_cli_train_data_writes_splits_and_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from ragjury import cli
    from ragjury.datagen.schema import write_questions

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    golden_path = tmp_path / "golden.jsonl"
    write_questions(golden_path, [golden("q1", [gold_span("gold.md", 0, 10)])])
    gold_chunk = chunk("gold.md", 0, "Gold text the golden set uses. " + PROSE)
    replies: dict[str, str | Exception] = {
        "allow_origins": reply(
            ("What does the allow_origins parameter of CORSMiddleware list?", "a list of origins")
        ),
        "port 8000": reply(
            ("Which port does Uvicorn listen on by default?", "listens on port 8000")
        ),
        "Jinja2": reply(),
    }
    monkeypatch.setattr(cli, "pipeline_chunks", lambda *a, **k: [CORS, PORT, NOISE, gold_chunk])
    monkeypatch.setattr(cli, "make_embedder", lambda *a, **k: TableEmbedder({}))
    monkeypatch.setattr(cli, "DenseRetriever", lambda embedder: ListRetriever([NOISE, PORT]))
    monkeypatch.setattr(
        cli, "LLMClient", lambda cache: LLMClient({"ollama": PassageProvider(replies)}, cache=None)
    )
    out = tmp_path / "training"
    result = CliRunner().invoke(
        cli.app,
        ["train", "data", "--golden", str(golden_path), "--corpus", str(corpus),
         "--out", str(out), "--cache-dir", str(tmp_path / "cache"), "--workers", "1"],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "Wrote " in result.output and "LLM calls: 3" in result.output
    pairs = read_pairs(out / "train.jsonl") + read_pairs(out / "val.jsonl")
    assert {p.positive.chunk_id for p in pairs} <= {"cors.md#chunk_0", "run.md#chunk_0"}
    report = json.loads((out / "report.json").read_text())
    assert report["gold_chunks_excluded"] == 1 and report["source_chunks"] == 3
    assert report["train_pairs"] + report["val_pairs"] == len(pairs)
