from __future__ import annotations

from datetime import UTC, datetime

from app.db import Database


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class ConversationRepository:
    def __init__(self, db: Database) -> None:
        self._db = db

    def add_message(self, session_id: str, user_id: str, role: str, content: str) -> None:
        if role not in ("user", "assistant"):
            raise ValueError(f"invalid role: {role}")
        self._db.execute(
            "INSERT INTO messages (session_id, user_id, role, content, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (session_id, user_id, role, content, _utc_now_iso()),
        )

    def recent_messages(self, session_id: str, limit: int) -> list[dict[str, str]]:
        rows = self._db.fetchall(
            "SELECT role, content FROM messages WHERE session_id = ? "
            "ORDER BY id DESC LIMIT ?",
            (session_id, limit),
        )
        ordered = list(reversed(rows))
        return [{"role": row["role"], "content": row["content"]} for row in ordered]
