from __future__ import annotations

import json
from datetime import UTC, datetime

from app.db import Database
from app.schemas import TrackDTO


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class PlaybackHistoryRepository:
    """Persistent record of tracks that were actually handed to the player."""

    def __init__(self, db: Database) -> None:
        self._db = db

    def add(self, user_id: str, session_id: str, track: TrackDTO) -> None:
        self._db.execute(
            "INSERT INTO playback_history "
            "(user_id, session_id, track_id, track_name, artists_json, album, "
            "duration_ms, source, played_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                user_id,
                session_id,
                track.id,
                track.name,
                json.dumps(track.artists, ensure_ascii=False),
                track.album,
                track.duration_ms,
                track.source,
                _utc_now_iso(),
            ),
        )

    def recent_for_user(
        self, user_id: str, *, session_id: str | None = None, limit: int = 20
    ) -> list[dict[str, object]]:
        if limit < 1:
            return []
        where = "user_id = ?"
        params: tuple[object, ...] = (user_id,)
        if session_id is not None:
            where += " AND session_id = ?"
            params += (session_id,)
        params += (limit,)
        rows = self._db.fetchall(
            "SELECT session_id, track_id, track_name, artists_json, album, "
            "duration_ms, source, played_at FROM playback_history "
            f"WHERE {where} ORDER BY played_at DESC, id DESC LIMIT ?",
            params,
        )
        return [
            {
                "session_id": row["session_id"],
                "track_id": row["track_id"],
                "track_name": row["track_name"],
                "artists": json.loads(row["artists_json"]),
                "album": row["album"],
                "duration_ms": row["duration_ms"],
                "source": row["source"],
                "played_at": row["played_at"],
            }
            for row in rows
        ]
