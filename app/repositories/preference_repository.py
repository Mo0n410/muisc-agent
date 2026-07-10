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

    def delete_by_value(self, user_id: str, value: str) -> int:
        """Delete every stored preference with an exact ``value`` for this user.

        Returns the number of rows actually removed. Refuses to run when
        ``value`` is empty (after stripping surrounding whitespace): an
        empty value has no business meaning and would be dangerous to
        feed into the WHERE clause.

        The SQL uses parameter binding (``?``) — no string interpolation —
        and matches the column with ``=``, never ``LIKE``, so:
          * "周杰伦" does NOT delete "周杰伦现场版"
          * "周杰伦" does NOT delete "最喜欢周杰伦"
          * other users with the same value are untouched.

        We delete across all ``kind`` rows for the same ``(user_id, value)``
        pair so that the "delete" semantics match the "upsert" semantics:
        the unique key is really (user_id, kind, value) and a user can have
        several kinds of the same value (e.g. once stored as "artist" and
        later re-stored as "general"); both should be gone after "忘记 X".
        """
        cleaned = (value or "").strip()
        if not cleaned:
            raise ValueError("preference value must not be empty")
        with self._db.connect() as conn:
            cur = conn.execute(
                "DELETE FROM preferences WHERE user_id = ? AND value = ?",
                (user_id, cleaned),
            )
            conn.commit()
            return int(cur.rowcount or 0)
