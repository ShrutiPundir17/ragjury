"""Per-question scores of one run, as the gate compares them.

A snapshot is what the gate needs from a run and nothing more, so the baseline can be
committed as a small JSON file (``configs/gate_baseline.json``) and CI can check a fresh
run against it without the local run store.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ragjury.exceptions import RAGJuryError

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ragjury.store.db import RunStore


class SnapshotError(RAGJuryError):
    """A run snapshot is missing or malformed."""


@dataclass(frozen=True, slots=True)
class QuestionScores:
    """One question's gated scores; ``None`` where the metric does not apply or failed.

    Attributes:
        recall: Recall@k, for questions with gold spans.
        faithfulness: Judge's supported-claim share.
        correctness: 1 for a ``pass`` verdict, else 0, for questions the docs answer.
        refusal: 1 if a should-decline question was handled correctly, else 0.
        latency_ms: Wall time of the answer.
        cached: Whether the answer came from the LLM cache (its latency is not real).
    """

    recall: float | None = None
    faithfulness: float | None = None
    correctness: float | None = None
    refusal: float | None = None
    latency_ms: float | None = None
    cached: bool | None = None


@dataclass(frozen=True, slots=True)
class RunSnapshot:
    """A run's identity and per-question scores.

    Attributes:
        run_id: The run.
        config_name: Its pipeline config's name.
        config_hash: Its pipeline config's hash.
        dataset_hash: Hash of the golden-set file it ran on.
        corpus_hash: Hash of the documents.
        k: Retrieval cut-off of its recall (the config's ``top_k``).
        judge_model: Model that judged it, if judged.
        questions: Scores by question id.
    """

    run_id: str
    config_name: str
    config_hash: str
    dataset_hash: str
    corpus_hash: str
    k: int
    judge_model: str | None
    questions: Mapping[str, QuestionScores] = field(default_factory=dict)


def snapshot_from_store(store: RunStore, run_id: str) -> RunSnapshot:
    """Read a run's gated scores from the run store.

    Raises:
        SnapshotError: If the run is not in the store.
    """
    run = store.get_run(run_id)
    if run is None:
        raise SnapshotError(f"no run {run_id} in the run store")
    questions: dict[str, QuestionScores] = {}
    for r in store.results(run_id):
        # refusal_correct is set only for questions that should be declined, so the rest
        # are the ones the docs answer and correctness applies to.
        should_decline = r.refusal_correct is not None
        questions[r.question_id] = QuestionScores(
            recall=r.recall if r.hit is not None else None,
            faithfulness=r.faithfulness,
            correctness=(
                None if r.correctness is None or should_decline else float(r.correctness == "pass")
            ),
            refusal=None if r.refusal_correct is None else float(r.refusal_correct),
            latency_ms=None if r.error else r.latency_ms,
            cached=r.cached,
        )
    return RunSnapshot(
        run_id=run.id,
        config_name=run.config_name,
        config_hash=run.config_hash,
        dataset_hash=run.dataset_hash,
        corpus_hash=run.corpus_hash,
        k=run.k,
        judge_model=run.judge_model,
        questions=questions,
    )


def write_snapshot(path: Path, snapshot: RunSnapshot) -> None:
    """Write a snapshot as JSON, questions sorted, so diffs stay readable."""
    data = asdict(snapshot)
    data["questions"] = dict(sorted(data["questions"].items()))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")


def read_snapshot(path: Path) -> RunSnapshot:
    """Read a snapshot written by `write_snapshot`.

    Raises:
        SnapshotError: If the file is missing or is not a snapshot.
    """
    try:
        data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return RunSnapshot(
            run_id=str(data["run_id"]),
            config_name=str(data["config_name"]),
            config_hash=str(data["config_hash"]),
            dataset_hash=str(data["dataset_hash"]),
            corpus_hash=str(data["corpus_hash"]),
            k=int(data["k"]),
            judge_model=None if data["judge_model"] is None else str(data["judge_model"]),
            questions={
                str(qid): QuestionScores(**scores) for qid, scores in data["questions"].items()
            },
        )
    except OSError as error:
        raise SnapshotError(f"cannot read baseline {path}: {error}") from error
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise SnapshotError(f"{path} is not a run snapshot: {error!r}") from error
