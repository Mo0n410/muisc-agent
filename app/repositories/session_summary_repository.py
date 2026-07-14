from __future__ import annotations

from datetime import UTC, datetime

from app.db import Database


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class SessionSummaryRepository:
    """Persistent, bounded local summaries for earlier turns in a session."""

    def __init__(self, db: Database) -> None:
        self._db = db

    def get(self, user_id: str, session_id: str) -> dict[str, object] | None:
        row = self._db.fetchone(
            "SELECT summary, up_to_message_id FROM session_summaries "
            "WHERE user_id = ? AND session_id = ?",
            (user_id, session_id),
        )
        if row is None:
            return None
        return {"summary": row["summary"], "up_to_message_id": row["up_to_message_id"]}

    def upsert(
        self, user_id: str, session_id: str, summary: str, up_to_message_id: int
    ) -> None:
        self._db.execute(
            "INSERT INTO session_summaries "
            "(user_id, session_id, summary, up_to_message_id, updated_at) "
            "VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(user_id, session_id) DO UPDATE SET "
            "summary = excluded.summary, up_to_message_id = excluded.up_to_message_id, "
            "updated_at = excluded.updated_at",
            (user_id, session_id, summary, up_to_message_id, _utc_now_iso()),
        )
