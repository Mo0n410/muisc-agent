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

    def summary_boundary_id(
        self, user_id: str, session_id: str, keep_recent: int
    ) -> int | None:
        """Return the newest message id eligible for local summarisation.

        The newest ``keep_recent`` messages remain verbatim context. Older
        turns are eligible to be folded into the persistent session summary.
        """
        if keep_recent < 1:
            raise ValueError("keep_recent must be positive")
        row = self._db.fetchone(
            "SELECT id FROM messages WHERE user_id = ? AND session_id = ? "
            "ORDER BY id DESC LIMIT 1 OFFSET ?",
            (user_id, session_id, keep_recent),
        )
        return int(row["id"]) if row is not None else None

    def messages_between(
        self, user_id: str, session_id: str, *, after_id: int, through_id: int
    ) -> list[dict[str, object]]:
        """Read a contiguous, ordered slice used by the deterministic summary."""
        rows = self._db.fetchall(
            "SELECT id, role, content FROM messages "
            "WHERE user_id = ? AND session_id = ? AND id > ? AND id <= ? ORDER BY id ASC",
            (user_id, session_id, after_id, through_id),
        )
        return [
            {"id": int(row["id"]), "role": row["role"], "content": row["content"]}
            for row in rows
        ]

    def recent_messages(
        self, session_id: str, limit: int, *, user_id: str | None = None
    ) -> list[dict[str, str]]:
        where = "session_id = ?"
        params: tuple[object, ...] = (session_id,)
        if user_id is not None:
            where = "user_id = ? AND session_id = ?"
            params = (user_id, session_id)
        rows = self._db.fetchall(
            f"SELECT role, content FROM messages WHERE {where} "
            "ORDER BY id DESC LIMIT ?",
            (*params, limit),
        )
        ordered = list(reversed(rows))
        return [{"role": row["role"], "content": row["content"]} for row in ordered]
