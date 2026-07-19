from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

SCHEMA_STATEMENTS = (
    """
    CREATE TABLE IF NOT EXISTS messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL,
        user_id TEXT NOT NULL,
        role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
        content TEXT NOT NULL,
        created_at TEXT NOT NULL
    );
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_messages_session_id_id
    ON messages(session_id, id);
    """,
    """
    CREATE TABLE IF NOT EXISTS session_summaries (
        user_id TEXT NOT NULL,
        session_id TEXT NOT NULL,
        summary TEXT NOT NULL,
        up_to_message_id INTEGER NOT NULL,
        updated_at TEXT NOT NULL,
        PRIMARY KEY (user_id, session_id)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS preferences (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id TEXT NOT NULL,
        kind TEXT NOT NULL,
        value TEXT NOT NULL,
        sentiment TEXT NOT NULL CHECK(sentiment IN ('like', 'dislike')),
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        UNIQUE(user_id, kind, value)
    );
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_preferences_user_id
    ON preferences(user_id);
    """,
    """
    CREATE TABLE IF NOT EXISTS playback_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id TEXT NOT NULL,
        session_id TEXT NOT NULL,
        track_id TEXT NOT NULL,
        track_name TEXT NOT NULL,
        artists_json TEXT NOT NULL,
        album TEXT,
        duration_ms INTEGER,
        source TEXT NOT NULL,
        played_at TEXT NOT NULL
    );
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_playback_history_user_played_at
    ON playback_history(user_id, played_at DESC, id DESC);
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_playback_history_session_played_at
    ON playback_history(session_id, played_at DESC, id DESC);
    """,
)


class Database:
    """Thin sqlite3 wrapper. Each call opens a fresh connection (sqlite3 connections
    are not safe to share across threads by default, and we keep things simple here)."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._init_lock = threading.Lock()
        self._initialized = False

    @property
    def path(self) -> Path:
        return self._path

    def initialize(self) -> None:
        with self._init_lock:
            if self._initialized:
                return
            with self.connect() as conn:
                for stmt in SCHEMA_STATEMENTS:
                    conn.execute(stmt)
                conn.commit()
            self._initialized = True

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self._path, timeout=10.0, isolation_level=None)
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.row_factory = sqlite3.Row
            yield conn
        finally:
            conn.close()

    def execute(self, sql: str, params: tuple = ()) -> None:
        with self.connect() as conn:
            conn.execute(sql, params)
            conn.commit()

    def executemany(self, sql: str, seq_of_params: list[tuple]) -> None:
        with self.connect() as conn:
            conn.executemany(sql, seq_of_params)
            conn.commit()

    def fetchall(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        with self.connect() as conn:
            cur = conn.execute(sql, params)
            return cur.fetchall()

    def fetchone(self, sql: str, params: tuple = ()) -> sqlite3.Row | None:
        with self.connect() as conn:
            cur = conn.execute(sql, params)
            return cur.fetchone()
