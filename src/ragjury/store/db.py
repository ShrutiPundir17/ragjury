"""Open the run store and read or write runs and results.

All writes go through one `RunStore`. The runner and the judge call it from their main
thread only, so SQLite never sees two writers.

Opening a database made by an older version adds any new nullable columns, so earlier
runs stay readable as the schema grows.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import Engine, event, text
from sqlmodel import Session, SQLModel, col, create_engine, delete, select, update

from ragjury.store.models import CrossCheck, Judgment, Result, Run

DEFAULT_DB_PATH = Path("runs.db")


@dataclass(frozen=True, slots=True)
class JudgedRow:
    """The judge's scores for one result and the verdicts behind them.

    Attributes:
        result_id: The judged result.
        faithfulness: Supported-claim share, if judged.
        relevance: 1-3, if judged.
        correctness: ``pass``, ``partial`` or ``fail``, if judged.
        refusal_correct: Refusal outcome for questions that should be declined.
        judgments: One row per verdict, including errors.
    """

    result_id: int
    faithfulness: float | None
    relevance: int | None
    correctness: str | None
    refusal_correct: bool | None
    judgments: Sequence[Judgment]


class RunStore:
    """The SQLite file holding every run.

    Args:
        path: Database file; created, with its tables, if missing.
    """

    def __init__(self, path: Path = DEFAULT_DB_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.engine: Engine = create_engine(f"sqlite:///{path}")
        event.listen(self.engine, "connect", _enable_foreign_keys)
        SQLModel.metadata.create_all(self.engine)
        _add_missing_columns(self.engine)

    def add_run(self, run: Run) -> None:
        """Insert a new run."""
        with self._session() as session:
            session.add(run)
            session.commit()

    def add_results(self, results: Iterable[Result]) -> None:
        """Insert results in one transaction."""
        with self._session() as session:
            session.add_all(list(results))
            session.commit()

    def finish_run(
        self, run_id: str, status: str, duration_s: float, error: str | None = None
    ) -> Run:
        """Set a run's final status and duration.

        Raises:
            KeyError: If the run does not exist.
        """
        with self._session() as session:
            run = session.get(Run, run_id)
            if run is None:
                raise KeyError(run_id)
            run.status = status
            run.duration_s = duration_s
            run.error = error
            session.add(run)
            session.commit()
            session.refresh(run)
            return run

    def get_run(self, run_id: str) -> Run | None:
        """Return one run, or ``None``."""
        with self._session() as session:
            return session.get(Run, run_id)

    def list_runs(self) -> list[Run]:
        """Return every run, newest first."""
        with self._session() as session:
            return list(session.exec(select(Run).order_by(col(Run.created_at).desc())).all())

    def results(self, run_id: str) -> Sequence[Result]:
        """Return a run's results, ordered by question id."""
        with self._session() as session:
            query = select(Result).where(Result.run_id == run_id).order_by(col(Result.question_id))
            return session.exec(query).all()

    def start_judging(self, run_id: str, judge_model: str) -> None:
        """Clear a run's earlier judgments and scores and record the new judge model.

        Raises:
            KeyError: If the run does not exist.
        """
        with self._session() as session:
            run = session.get(Run, run_id)
            if run is None:
                raise KeyError(run_id)
            result_ids = select(Result.id).where(Result.run_id == run_id)
            session.exec(delete(Judgment).where(col(Judgment.result_id).in_(result_ids)))
            session.exec(
                update(Result)
                .where(col(Result.run_id) == run_id)
                .values(faithfulness=None, relevance=None, correctness=None, refusal_correct=None)
            )
            run.judge_model = judge_model
            session.add(run)
            session.commit()

    def save_judged(self, rows: Iterable[JudgedRow]) -> None:
        """Store judge scores and their verdicts in one transaction.

        Raises:
            KeyError: If a result does not exist.
        """
        with self._session() as session:
            for row in rows:
                result = session.get(Result, row.result_id)
                if result is None:
                    raise KeyError(row.result_id)
                result.faithfulness = row.faithfulness
                result.relevance = row.relevance
                result.correctness = row.correctness
                result.refusal_correct = row.refusal_correct
                session.add(result)
                session.add_all(list(row.judgments))
            session.commit()

    def judgments(self, result_id: int) -> Sequence[Judgment]:
        """Return a result's verdicts in the order they were stored."""
        with self._session() as session:
            query = (
                select(Judgment).where(Judgment.result_id == result_id).order_by(col(Judgment.id))
            )
            return session.exec(query).all()

    def start_crosscheck(self, run_id: str) -> None:
        """Clear a run's earlier cross-check scores.

        Raises:
            KeyError: If the run does not exist.
        """
        with self._session() as session:
            if session.get(Run, run_id) is None:
                raise KeyError(run_id)
            result_ids = select(Result.id).where(Result.run_id == run_id)
            session.exec(delete(CrossCheck).where(col(CrossCheck.result_id).in_(result_ids)))
            session.commit()

    def save_crosschecks(self, rows: Iterable[CrossCheck]) -> None:
        """Store cross-check scores in one transaction.

        Raises:
            KeyError: If a row's result does not exist.
        """
        with self._session() as session:
            for row in rows:
                if session.get(Result, row.result_id) is None:
                    raise KeyError(row.result_id)
                session.add(row)
            session.commit()

    def crosschecks(self, run_id: str) -> Sequence[CrossCheck]:
        """Return a run's cross-check scores, ordered by result and metric."""
        with self._session() as session:
            query = (
                select(CrossCheck)
                .join(Result, col(Result.id) == col(CrossCheck.result_id))
                .where(Result.run_id == run_id)
                .order_by(col(CrossCheck.result_id), col(CrossCheck.metric))
            )
            return session.exec(query).all()

    def _session(self) -> Session:
        # Rows stay readable after their session closes: callers get plain values back.
        return Session(self.engine, expire_on_commit=False)

    def close(self) -> None:
        """Release the database connections."""
        self.engine.dispose()


def _add_missing_columns(engine: Engine) -> None:
    """Add model columns that an older database lacks; all new columns are nullable."""
    with engine.begin() as connection:
        for table in SQLModel.metadata.sorted_tables:
            rows = connection.execute(text(f'PRAGMA table_info("{table.name}")')).all()
            existing = {row[1] for row in rows}
            for column in table.columns:
                if column.name in existing:
                    continue
                kind = column.type.compile(dialect=engine.dialect)
                connection.execute(
                    text(f'ALTER TABLE "{table.name}" ADD COLUMN "{column.name}" {kind}')
                )


def _enable_foreign_keys(connection: object, _record: object) -> None:
    cursor = connection.cursor()  # type: ignore[attr-defined]
    cursor.execute("PRAGMA foreign_keys = ON")
    cursor.close()
