from __future__ import annotations

from datetime import UTC, datetime

from app.db import Database
from app.preference_normalization import normalize_preference_value


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class PreferenceRepository:
    ALLOWED_KINDS = {"artist", "genre", "general"}
    ALLOWED_SENTIMENTS = {"like", "dislike"}
    _LEGACY_COMPOUND_REQUEST_PREFIXES = (
        "给我",
        "帮我",
        "请",
        "麻烦",
        "推荐",
        "安利",
        "来首",
        "来一首",
        "来点",
        "有什么",
        "有啥",
    )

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
        if kind == "genre":
            value = normalize_preference_value(value)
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
        self._repair_legacy_spoken_genres(user_id)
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
        self._repair_legacy_spoken_genres(user_id)
        with self._db.connect() as conn:
            cur = conn.execute(
                "DELETE FROM preferences WHERE user_id = ? AND value = ?",
                (user_id, cleaned),
            )
            conn.commit()
            return int(cur.rowcount or 0)

    def delete_exact_or_legacy_compound_value(self, user_id: str, value: str) -> int:
        """Delete one preference plus known malformed recommendation tails.

        Earlier compound parsing could store values such as ``民谣，给我``
        or ``民谣，推荐一首歌``. This narrowly repairs those rows when the
        user explicitly forgets ``民谣``. It intentionally does not use a
        broad prefix match, so a real value such as ``周杰伦现场版`` remains
        untouched when forgetting ``周杰伦``.
        """
        cleaned = (value or "").strip()
        if not cleaned:
            raise ValueError("preference value must not be empty")
        self._repair_legacy_spoken_genres(user_id)

        rows = self._db.fetchall(
            "SELECT id, value FROM preferences WHERE user_id = ?", (user_id,)
        )
        ids = [
            int(row["id"])
            for row in rows
            if self._matches_exact_or_legacy_compound_value(str(row["value"]), cleaned)
        ]
        if not ids:
            return 0

        placeholders = ", ".join("?" for _ in ids)
        with self._db.connect() as conn:
            cur = conn.execute(
                f"DELETE FROM preferences WHERE user_id = ? AND id IN ({placeholders})",
                (user_id, *ids),
            )
            conn.commit()
            return int(cur.rowcount or 0)

    @classmethod
    def _matches_exact_or_legacy_compound_value(cls, stored: str, value: str) -> bool:
        if stored == value:
            return True
        if not stored.startswith(value):
            return False

        suffix = stored[len(value) :]
        if not suffix or suffix[0] not in "，,。；;：:":
            return False
        request_tail = suffix.lstrip("，,。；;：: \t\u3000")
        return request_tail.startswith(cls._LEGACY_COMPOUND_REQUEST_PREFIXES)

    def _repair_legacy_spoken_genres(self, user_id: str) -> None:
        """Canonicalize old genre rows written with spoken quantity fillers."""
        with self._db.connect() as conn:
            rows = conn.execute(
                "SELECT id, value, sentiment, updated_at FROM preferences "
                "WHERE user_id = ? AND kind = 'genre'",
                (user_id,),
            ).fetchall()
            for row in rows:
                stored = str(row["value"])
                normalized = normalize_preference_value(stored)
                if normalized == stored:
                    continue
                existing = conn.execute(
                    "SELECT id, updated_at FROM preferences "
                    "WHERE user_id = ? AND kind = 'genre' AND value = ?",
                    (user_id, normalized),
                ).fetchone()
                if existing is None:
                    conn.execute(
                        "UPDATE preferences SET value = ? WHERE id = ?",
                        (normalized, row["id"]),
                    )
                    continue
                if str(row["updated_at"]) >= str(existing["updated_at"]):
                    conn.execute(
                        "UPDATE preferences SET sentiment = ?, updated_at = ? WHERE id = ?",
                        (row["sentiment"], row["updated_at"], existing["id"]),
                    )
                conn.execute("DELETE FROM preferences WHERE id = ?", (row["id"],))
