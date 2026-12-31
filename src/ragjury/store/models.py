"""Tables of the SQLite run store.

``runs`` holds one row per evaluation run with everything needed to reproduce it: the
full config and its hash, the hashes of the golden set and the corpus, and the git
commit. ``results`` holds one row per question of a run. Retrieval scores are filled by
the runner; the answer-quality columns (faithfulness, relevance, correctness,
refusal_correct) stay empty until the judge scores them. ``judgments`` keeps every
verdict behind those columns: the judge's reasoning, model and prompt version, or its
error. A missing score is ``NULL``, never 0, so a failure can never pass for a bad
answer.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from sqlalchemy import UniqueConstraint
from sqlmodel import Field, SQLModel

RunStatus = Literal["running", "completed", "partial", "failed"]
"""``partial``: the run finished but some questions failed; ``failed``: the run stopped."""


class Run(SQLModel, table=True):
    """One evaluation of one pipeline config over one golden set.

    Attributes:
        id: Run id, e.g. ``run-20261220-143012-3f9a``.
        created_at: When the run started (UTC).
        git_sha: Commit of the code that ran, if known.
        config_name: The config's ``name``.
        config_hash: `PipelineConfig.config_hash`; equal hashes mean equal settings.
        config_json: The full config as JSON.
        dataset_path: The golden-set file.
        dataset_hash: SHA-256 of the golden-set file.
        corpus_hash: `corpus_hash` of the documents.
        k: Retrieval cut-off the scores use (the config's ``top_k``).
        n_questions: Questions in the run.
        judge_model: Model that judged the answers, once judged.
        status: ``running``, ``completed``, ``partial`` or ``failed``.
        duration_s: Wall time of the run, once finished.
        error: Why the run failed, if it did.
        mode: ``retrieval`` for a retrieval-only run, which stores retrieved chunks and
            their scores but no answers; ``None`` for a full run (and for older runs).
    """

    __tablename__ = "runs"

    id: str = Field(primary_key=True)
    created_at: datetime
    git_sha: str | None = None
    config_name: str
    config_hash: str = Field(index=True)
    config_json: str
    dataset_path: str
    dataset_hash: str
    corpus_hash: str
    k: int
    n_questions: int
    judge_model: str | None = None
    status: str = "running"
    duration_s: float | None = None
    error: str | None = None
    mode: str | None = None


class Result(SQLModel, table=True):
    """One question's outcome in one run.

    Attributes:
        id: Row id.
        run_id: The run.
        question_id: Golden-set id, e.g. ``q017``.
        question_type: Golden-set type, for per-type slices.
        retrieved_ids: JSON list of retrieved chunk ids, best first.
        hit: Hit@k; ``None`` for questions without gold spans or on error.
        recall: Recall@k.
        precision: Precision@k.
        rr: Reciprocal rank within the top k.
        ndcg: nDCG@k.
        answer: The pipeline's answer.
        citations: JSON list of cited chunk ids.
        refused: Whether the answer declined ("I don't know").
        faithfulness: Judge score, 0-1; set by the judge.
        relevance: Judge score, 1-3; set by the judge.
        correctness: Judge verdict, ``pass``, ``partial`` or ``fail``; set by the judge.
        refusal_correct: For questions that should be declined, whether the answer
            declined or corrected the false premise; set by the judge.
        latency_ms: Wall time of the answer.
        retrieval_ms: Part of it spent retrieving.
        generation_ms: Part of it spent generating.
        tokens_in: Prompt tokens sent to the generator.
        tokens_out: Tokens the generator produced.
        cached: Whether the generator's reply came from the LLM cache.
        cost_usd_est: Estimated cost at API prices; not set yet.
        error: Why the pipeline failed on this question, if it did.
    """

    __tablename__ = "results"
    __table_args__ = (UniqueConstraint("run_id", "question_id"),)

    id: int | None = Field(default=None, primary_key=True)
    run_id: str = Field(foreign_key="runs.id", index=True)
    question_id: str
    question_type: str
    retrieved_ids: str = "[]"
    hit: float | None = None
    recall: float | None = None
    precision: float | None = None
    rr: float | None = None
    ndcg: float | None = None
    answer: str | None = None
    citations: str = "[]"
    refused: bool | None = None
    faithfulness: float | None = None
    relevance: int | None = None
    correctness: str | None = None
    refusal_correct: bool | None = None
    latency_ms: float | None = None
    retrieval_ms: float | None = None
    generation_ms: float | None = None
    tokens_in: int | None = None
    tokens_out: int | None = None
    cached: bool | None = None
    cost_usd_est: float | None = None
    error: str | None = None


class Judgment(SQLModel, table=True):
    """One metric's verdict on one result.

    Attributes:
        id: Row id.
        result_id: The judged result.
        metric: ``faithfulness``, ``relevance``, ``correctness`` or ``refusal``.
        score: Faithfulness 0-1, relevance 1-3 or refusal 1/0; ``NULL`` otherwise.
        verdict: Correctness verdict, if any.
        reasoning: The judge's explanation, or the rule that decided.
        details: JSON with structured output, e.g. faithfulness claims.
        judge_model: Model that judged, or ``rule``.
        prompt_version: Judge prompt used, e.g. ``faithfulness_v1``, or ``rule``.
        attempts: LLM calls made; above 1 means a reply had to be retried.
        latency_ms: Time spent judging.
        cached: Whether the accepted reply came from the LLM cache.
        error: Why no verdict was reached; then the score is ``NULL``.
    """

    __tablename__ = "judgments"

    id: int | None = Field(default=None, primary_key=True)
    result_id: int = Field(foreign_key="results.id", index=True)
    metric: str
    score: float | None = None
    verdict: str | None = None
    reasoning: str = ""
    details: str = "{}"
    judge_model: str
    prompt_version: str
    attempts: int = 0
    latency_ms: float | None = None
    cached: bool | None = None
    error: str | None = None


class CrossCheck(SQLModel, table=True):
    """One score from an outside evaluation tool, kept to cross-check the judge.

    Kept apart from `Judgment`, so judging a run again never clears its cross-check.

    Attributes:
        id: Row id.
        result_id: The scored result.
        metric: ``faithfulness`` or ``context_recall``.
        score: 0-1; ``NULL`` when the tool gave no score.
        tool: The tool and its version, e.g. ``ragas 0.4.4``.
        judge_model: The model the tool called.
        latency_ms: Time spent scoring.
        error: Why no score was reached; then the score is ``NULL``.
    """

    __tablename__ = "crosschecks"
    __table_args__ = (UniqueConstraint("result_id", "metric"),)

    id: int | None = Field(default=None, primary_key=True)
    result_id: int = Field(foreign_key="results.id", index=True)
    metric: str
    score: float | None = None
    tool: str
    judge_model: str
    latency_ms: float | None = None
    error: str | None = None
