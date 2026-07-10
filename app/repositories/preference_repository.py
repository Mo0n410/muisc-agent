from __future__ import annotations

from datetime import UTC, datetime

from app.db import Database


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class PreferenceRepository:
    ALLOWED_KINDS = {"artist", "genre", "general"}
    ALLOWED_SENTIMENTS = {"like", "dislike"}

    def __init__(self, db: Database) -> None:
        self._db = db

    def upsert(
        self,
        user_id: str,
        kind: str,
        value: str,
        sentiment: str,
    ) -> None:
        if kind not in self.ALLOWED_KINDS:
            raise ValueError(f"invalid kind: {kind}")
        if sentiment not in self.ALLOWED_SENTIMENTS:
            raise ValueError(f"invalid sentiment: {sentiment}")
        now = _utc_now_iso()
        existing = self._db.fetchone(
            "SELECT id, sentiment FROM preferences "
            "WHERE user_id = ? AND kind = ? AND value = ?",
            (user_id, kind, value),
        )
        if existing is None:
            self._db.execute(
                "INSERT INTO preferences (user_id, kind, value, sentiment, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (user_id, kind, value, sentiment, now, now),
            )
        else:
            self._db.execute(
                "UPDATE preferences SET sentiment = ?, updated_at = ? "
                "WHERE user_id = ? AND kind = ? AND value = ?",
                (sentiment, now, user_id, kind, value),
            )

    def list_for_user(self, user_id: str, limit: int = 20) -> list[dict[str, str]]:
        rows = self._db.fetchall(
            "SELECT kind, value, sentiment FROM preferences "
            "WHERE user_id = ? ORDER BY updated_at DESC LIMIT ?",
            (user_id, limit),
        )
        return [
            {"kind": row["kind"], "value": row["value"], "sentiment": row["sentiment"]}
            for row in rows
        ]
