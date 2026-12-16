"""SQLite cache of LLM completions, so a repeated temperature-0 prompt is never sent twice."""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path

from ragjury.providers.base import Completion


class LLMCache:
    """Completions stored in an ``llm_cache`` table, keyed by `CompletionRequest.cache_key`.

    Args:
        path: SQLite file; created with its folder if missing. ``:memory:`` for a
            throwaway cache.
    """

    def __init__(self, path: Path | str) -> None:
        if isinstance(path, Path):
            path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._connection = sqlite3.connect(str(path), check_same_thread=False)
        with self._connection:
            self._connection.execute(
                "CREATE TABLE IF NOT EXISTS llm_cache ("
                " key TEXT PRIMARY KEY,"
                " provider TEXT NOT NULL,"
                " model TEXT NOT NULL,"
                " completion TEXT NOT NULL,"
                " created_at REAL NOT NULL)"
            )

    def get(self, key: str) -> Completion | None:
        """Return the cached completion for ``key``, marked ``cached=True``, or ``None``."""
        with self._lock:
            row = self._connection.execute(
                "SELECT completion FROM llm_cache WHERE key = ?", (key,)
            ).fetchone()
        if row is None:
            return None
        completion = Completion.from_json(row[0])
        return Completion(
            text=completion.text,
            provider=completion.provider,
            model=completion.model,
            prompt_tokens=completion.prompt_tokens,
            completion_tokens=completion.completion_tokens,
            latency_ms=completion.latency_ms,
            cached=True,
        )

    def put(self, key: str, completion: Completion) -> None:
        """Store ``completion`` under ``key``, replacing any earlier entry."""
        with self._lock, self._connection:
            self._connection.execute(
                "INSERT OR REPLACE INTO llm_cache VALUES (?, ?, ?, ?, ?)",
                (key, completion.provider, completion.model, completion.to_json(), time.time()),
            )

    def __len__(self) -> int:
        with self._lock:
            row = self._connection.execute("SELECT COUNT(*) FROM llm_cache").fetchone()
        return int(row[0])

    def close(self) -> None:
        """Close the database connection."""
        self._connection.close()
