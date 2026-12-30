"""Build small run stores for tests."""

from __future__ import annotations

from datetime import UTC, datetime

from ragjury.store.db import JudgedRow, RunStore
from ragjury.store.models import Judgment, Result, Run


def add_run(
    store: RunStore,
    run_id: str,
    *,
    hour: int,
    config: str = "baseline",
    recall: float = 1.0,
    faithfulness: float | None = 1.0,
    status: str = "completed",
    cached: bool = True,
    config_json: str = "{}",
    k: int = 5,
    dataset_hash: str = "d",
    dataset_path: str = "golden.jsonl",
    hit: float = 1.0,
    correctness: str | None = None,
    answer: str = "An answer.",
    tokens: tuple[int, int] | None = None,
) -> None:
    """A run of 10 answerable questions and 2 that should be declined.

    Answerable questions pass correctness except every fifth, unless ``correctness`` sets
    one verdict for all of them.
    """
    judged = faithfulness is not None
    store.add_run(
        Run(
            id=run_id,
            created_at=datetime(2026, 12, 30, hour, tzinfo=UTC),
            config_name=config,
            config_hash=f"hash-{config}",
            config_json=config_json,
            dataset_path=dataset_path,
            dataset_hash=dataset_hash,
            corpus_hash="c",
            k=k,
            n_questions=12,
            judge_model="judge-model" if judged else None,
            status=status,
        )
    )
    results = [
        Result(
            run_id=run_id,
            question_id=f"q{i:02d}",
            question_type="factual",
            hit=hit,
            recall=recall,
            faithfulness=faithfulness,
            correctness=(correctness or ("pass" if i % 5 else "fail")) if judged else None,
            answer=f"{answer} ({i})",
            retrieved_ids=f'["{"doc" if hit else "other"}.md#chunk_{i}"]',
            latency_ms=1000.0 + 100 * i,
            cached=cached,
            tokens_in=tokens[0] if tokens else None,
            tokens_out=tokens[1] if tokens else None,
        )
        for i in range(10)
    ]
    results += [
        Result(
            run_id=run_id,
            question_id=f"u{i}",
            question_type="unanswerable",
            correctness="fail" if judged else None,
            refusal_correct=(i == 0) if judged else None,
            latency_ms=900.0,
            cached=cached,
        )
        for i in range(2)
    ]
    store.add_results(results)


def add_reasoning(
    store: RunStore, run_id: str, question_id: str, metric: str, reasoning: str
) -> None:
    """Attach a judge verdict with ``reasoning`` to a stored result, keeping its scores."""
    result = next(r for r in store.results(run_id) if r.question_id == question_id)
    assert result.id is not None
    store.save_judged(
        [
            JudgedRow(
                result_id=result.id,
                faithfulness=result.faithfulness,
                relevance=result.relevance,
                correctness=result.correctness,
                refusal_correct=result.refusal_correct,
                judgments=[
                    Judgment(
                        result_id=result.id,
                        metric=metric,
                        verdict=result.correctness if metric == "correctness" else None,
                        reasoning=reasoning,
                        judge_model="judge-model",
                        prompt_version=f"{metric}_v1",
                    )
                ],
            )
        ]
    )
