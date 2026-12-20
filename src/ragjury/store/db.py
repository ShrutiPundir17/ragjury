"""Open the run store and read or write runs and results.

All writes go through one `RunStore`. The runner calls it from its main thread only, so
SQLite never sees two writers.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

from sqlalchemy import Engine, event
from sqlmodel import Session, SQLModel, col, create_engine, select

from ragjury.store.models import Result, Run

DEFAULT_DB_PATH = Path("runs.db")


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

    def _session(self) -> Session:
        # Rows stay readable after their session closes: callers get plain values back.
        return Session(self.engine, expire_on_commit=False)

    def close(self) -> None:
        """Release the database connections."""
        self.engine.dispose()


def _enable_foreign_keys(connection: object, _record: object) -> None:
    cursor = connection.cursor()  # type: ignore[attr-defined]
    cursor.execute("PRAGMA foreign_keys = ON")
    cursor.close()
