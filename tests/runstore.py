"""Build small run stores for tests."""

from __future__ import annotations

from datetime import UTC, datetime

from ragjury.store.db import RunStore
from ragjury.store.models import Result, Run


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
) -> None:
    """A run of 10 answerable questions and 2 that should be declined."""
    judged = faithfulness is not None
    store.add_run(
        Run(
            id=run_id,
            created_at=datetime(2026, 12, 30, hour, tzinfo=UTC),
            config_name=config,
            config_hash=f"hash-{config}",
            config_json=config_json,
            dataset_path="golden.jsonl",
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
            hit=1.0,
            recall=recall,
            faithfulness=faithfulness,
            correctness=("pass" if i % 5 else "fail") if judged else None,
            latency_ms=1000.0 + 100 * i,
            cached=cached,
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
