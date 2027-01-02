"""Fine-tune the embedder and the reranker on pairs from `ragjury.training.data`.

The embedder learns with `MultipleNegativesRankingLoss`: for each question, its chunk must
score above the batch's other chunks and above its hard negatives. The reranker is a
cross-encoder trained with binary cross-entropy on (question, chunk, 1 or 0) rows. Both keep
the checkpoint that scores best on the validation pairs, and save the scores with the model.

The data helpers are pure and tested on their own; `train_embedder` and `train_reranker`
load models and need the ``train`` extra (``accelerate``), so they are covered by
integration tests only.
"""

from __future__ import annotations

import json
import random
import shutil
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ragjury.pipeline.embedders import default_prefixes
from ragjury.training.data import TrainingPair

EMBEDDER_BASE = "BAAI/bge-small-en-v1.5"
RERANKER_BASE = "BAAI/bge-reranker-base"
TRAINING_REPORT = "ragjury_training.json"


@dataclass(frozen=True)
class TrainSettings:
    """Hyperparameters of one fine-tuning run (the plan's defaults).

    Attributes:
        epochs: Passes over the training pairs.
        learning_rate: Peak learning rate.
        batch_size: Pairs per step; for the embedder every other pair in the batch is an
            extra negative.
        warmup_ratio: Share of steps spent warming the learning rate up.
        negatives: Hard negatives used per pair.
        seed: Seed for shuffling and initialisation.
        device: ``mps``, ``cuda`` or ``cpu``; ``None`` lets sentence-transformers choose.
    """

    epochs: int = 1
    learning_rate: float = 2e-5
    batch_size: int = 32
    warmup_ratio: float = 0.1
    negatives: int = 3
    seed: int = 42
    device: str | None = None


@dataclass
class TrainingResult:
    """What a fine-tuning run produced, saved next to the model as `TRAINING_REPORT`."""

    kind: str
    base_model: str
    output: str
    train_pairs: int
    val_pairs: int
    settings: dict[str, Any]
    before: dict[str, float] = field(default_factory=dict)
    after: dict[str, float] = field(default_factory=dict)
    skipped_pairs: int = 0
    prefixes: dict[str, str] = field(default_factory=dict)


def embedder_rows(
    pairs: Sequence[TrainingPair], negatives: int, query_prefix: str = ""
) -> tuple[dict[str, list[str]], int]:
    """Columns for `MultipleNegativesRankingLoss`: anchor, positive, negative_1..n.

    Pairs with fewer than ``negatives`` hard negatives are left out, because every row
    needs the same columns.

    Returns:
        The columns and how many pairs were left out.
    """
    columns: dict[str, list[str]] = {"anchor": [], "positive": []}
    for i in range(1, negatives + 1):
        columns[f"negative_{i}"] = []
    skipped = 0
    for pair in pairs:
        if len(pair.negatives) < negatives:
            skipped += 1
            continue
        columns["anchor"].append(query_prefix + pair.question)
        columns["positive"].append(pair.positive.text)
        for i, negative in enumerate(pair.negatives[:negatives], 1):
            columns[f"negative_{i}"].append(negative.text)
    return columns, skipped


def retrieval_eval_data(
    val: Sequence[TrainingPair], corpus_pairs: Sequence[TrainingPair]
) -> tuple[dict[str, str], dict[str, str], dict[str, set[str]]]:
    """Queries, corpus and relevant chunks for `InformationRetrievalEvaluator`.

    The corpus is every passage that appears in ``corpus_pairs`` (positives and negatives of
    both splits), so validation questions are ranked against the same kind of distractors
    they will meet in the harness.
    """
    corpus: dict[str, str] = {}
    for pair in corpus_pairs:
        for passage in (pair.positive, *pair.negatives):
            corpus.setdefault(passage.chunk_id, passage.text)
    queries = {pair.id: pair.question for pair in val}
    relevant = {pair.id: {pair.positive.chunk_id} for pair in val}
    return queries, corpus, relevant


def reranker_rows(pairs: Sequence[TrainingPair], negatives: int) -> dict[str, list[Any]]:
    """Columns for `BinaryCrossEntropyLoss`: query, passage and a 1 or 0 label."""
    columns: dict[str, list[Any]] = {"query": [], "passage": [], "label": []}
    for pair in pairs:
        rows = [(pair.positive.text, 1.0)] + [(n.text, 0.0) for n in pair.negatives[:negatives]]
        for text, label in rows:
            columns["query"].append(pair.question)
            columns["passage"].append(text)
            columns["label"].append(label)
    return columns


def reranker_eval_samples(val: Sequence[TrainingPair]) -> list[dict[str, Any]]:
    """Samples for `CrossEncoderRerankingEvaluator`; pairs without negatives are skipped."""
    return [
        {
            "query": pair.question,
            "positive": [pair.positive.text],
            "negative": [n.text for n in pair.negatives],
        }
        for pair in val
        if pair.negatives
    ]


def shuffled(pairs: Sequence[TrainingPair], seed: int) -> list[TrainingPair]:
    """A seeded shuffle, so a rerun sees the same order."""
    out = list(pairs)
    random.Random(seed).shuffle(out)
    return out


def _metric(scores: dict[str, float], *names: str) -> dict[str, float]:
    """Pick scores by key suffix, e.g. ``recall@5`` from ``val_cosine_recall@5``."""
    picked: dict[str, float] = {}
    for key, value in scores.items():
        for name in names:
            if key.endswith(name):
                picked[name] = round(float(value), 4)
    return picked


def write_result(result: TrainingResult) -> None:
    """Save the run's settings and scores next to the model."""
    path = Path(result.output) / TRAINING_REPORT
    path.write_text(json.dumps(asdict(result), indent=2) + "\n", encoding="utf-8")


def train_embedder(  # pragma: no cover - loads and trains a real model
    train: Sequence[TrainingPair],
    val: Sequence[TrainingPair],
    output: Path,
    *,
    base_model: str = EMBEDDER_BASE,
    settings: TrainSettings = TrainSettings(),
    progress: Callable[[str], None] | None = None,
) -> TrainingResult:
    """Fine-tune a sentence-transformers embedder and save the best checkpoint.

    The query prefix the base model expects is added to every question and stored in the
    saved model's ``prompts``, so `default_prefixes` finds it for the local folder.
    """
    from datasets import Dataset
    from sentence_transformers.base.sampler import BatchSamplers
    from sentence_transformers.sentence_transformer import (
        SentenceTransformer,
        SentenceTransformerTrainer,
        SentenceTransformerTrainingArguments,
    )
    from sentence_transformers.sentence_transformer.evaluation import (
        InformationRetrievalEvaluator,
    )
    from sentence_transformers.sentence_transformer.losses import MultipleNegativesRankingLoss

    report = progress or (lambda message: None)
    query_prefix, document_prefix = default_prefixes(base_model)
    model = SentenceTransformer(base_model, device=settings.device)
    rows, skipped = embedder_rows(shuffled(train, settings.seed), settings.negatives, query_prefix)
    queries, corpus, relevant = retrieval_eval_data(val, [*train, *val])
    evaluator = InformationRetrievalEvaluator(
        {q: query_prefix + text for q, text in queries.items()},
        {c: document_prefix + text for c, text in corpus.items()},
        relevant,
        name="val",
        accuracy_at_k=[1, 5],
        precision_recall_at_k=[5],
        mrr_at_k=[10],
        ndcg_at_k=[10],
        show_progress_bar=False,
    )
    wanted = ("recall@5", "mrr@10", "ndcg@10", "accuracy@1")
    before = _metric(evaluator(model), *wanted)
    report(f"Before: {before}")
    args = SentenceTransformerTrainingArguments(
        output_dir=str(output / "checkpoints"),
        num_train_epochs=settings.epochs,
        per_device_train_batch_size=settings.batch_size,
        learning_rate=settings.learning_rate,
        warmup_steps=settings.warmup_ratio,  # a float below 1 is a share of the steps
        seed=settings.seed,
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="eval_val_cosine_mrr@10",
        logging_steps=20,
        report_to="none",
        use_cpu=settings.device == "cpu",
    )
    trainer = SentenceTransformerTrainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_dict(rows),
        loss=MultipleNegativesRankingLoss(model),
        evaluator=evaluator,
    )
    trainer.train()
    after = _metric(evaluator(model), *wanted)
    report(f"After: {after}")
    model.prompts = {"query": query_prefix, "document": document_prefix}
    model.save(str(output))
    result = TrainingResult(
        kind="embedder",
        base_model=base_model,
        output=str(output),
        train_pairs=len(rows["anchor"]),
        val_pairs=len(val),
        settings=asdict(settings),
        before=before,
        after=after,
        skipped_pairs=skipped,
        prefixes={"query": query_prefix, "document": document_prefix},
    )
    write_result(result)
    shutil.rmtree(output / "checkpoints", ignore_errors=True)
    return result


def train_reranker(  # pragma: no cover - loads and trains a real model
    train: Sequence[TrainingPair],
    val: Sequence[TrainingPair],
    output: Path,
    *,
    base_model: str = RERANKER_BASE,
    settings: TrainSettings = TrainSettings(batch_size=16),
    progress: Callable[[str], None] | None = None,
) -> TrainingResult:
    """Fine-tune a cross-encoder reranker and save the best checkpoint."""
    from datasets import Dataset
    from sentence_transformers.cross_encoder import (
        CrossEncoder,
        CrossEncoderTrainer,
        CrossEncoderTrainingArguments,
    )
    from sentence_transformers.cross_encoder.evaluation import CrossEncoderRerankingEvaluator
    from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss

    report = progress or (lambda message: None)
    model = CrossEncoder(base_model, device=settings.device)
    rows = reranker_rows(shuffled(train, settings.seed), settings.negatives)
    evaluator = CrossEncoderRerankingEvaluator(
        reranker_eval_samples(val), at_k=10, name="val", show_progress_bar=False
    )
    wanted = ("mrr@10", "ndcg@10", "map")
    before = _metric(evaluator(model), *wanted)
    report(f"Before: {before}")
    args = CrossEncoderTrainingArguments(
        output_dir=str(output / "checkpoints"),
        num_train_epochs=settings.epochs,
        per_device_train_batch_size=settings.batch_size,
        learning_rate=settings.learning_rate,
        warmup_steps=settings.warmup_ratio,  # a float below 1 is a share of the steps
        seed=settings.seed,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="eval_val_mrr@10",
        logging_steps=20,
        report_to="none",
        use_cpu=settings.device == "cpu",
    )
    trainer = CrossEncoderTrainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_dict(rows),
        loss=BinaryCrossEntropyLoss(model),
        evaluator=evaluator,
    )
    trainer.train()
    after = _metric(evaluator(model), *wanted)
    report(f"After: {after}")
    model.save(str(output))
    result = TrainingResult(
        kind="reranker",
        base_model=base_model,
        output=str(output),
        train_pairs=len(train),
        val_pairs=len(val),
        settings=asdict(settings),
        before=before,
        after=after,
    )
    write_result(result)
    shutil.rmtree(output / "checkpoints", ignore_errors=True)
    return result
