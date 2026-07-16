from __future__ import annotations

import json
from collections import Counter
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

    def recent_tracks_for_user(
        self, user_id: str, *, session_id: str | None = None, limit: int = 20
    ) -> list[TrackDTO]:
        """Return persisted playback rows as track objects for local exclusion."""
        return [
            TrackDTO(
                id=str(row["track_id"]),
                name=str(row["track_name"]),
                artists=list(row["artists"]),
                album=str(row["album"]) if row["album"] is not None else None,
                duration_ms=(
                    int(row["duration_ms"])
                    if row["duration_ms"] is not None
                    else None
                ),
                source=str(row["source"]),
            )
            for row in self.recent_for_user(
                user_id,
                session_id=session_id,
                limit=limit,
            )
        ]

    def listening_stats_for_user(
        self, user_id: str, *, limit: int = 3
    ) -> dict[str, object]:
        """Aggregate actual playback events for one user.

        Artists on a collaboration each receive one count for that playback.
        The result intentionally describes listening behaviour only; it never
        creates or modifies explicit long-term preferences.
        """
        if limit < 1:
            return {"total_plays": 0, "artists": [], "tracks": []}
        rows = self._db.fetchall(
            "SELECT track_id, track_name, artists_json FROM playback_history "
            "WHERE user_id = ? ORDER BY id ASC",
            (user_id,),
        )
        artist_counts: Counter[str] = Counter()
        track_counts: Counter[tuple[str, str, tuple[str, ...]]] = Counter()
        for row in rows:
            artists = json.loads(row["artists_json"])
            normalized_artists = tuple(
                artist.strip() for artist in artists if isinstance(artist, str) and artist.strip()
            )
            for artist in normalized_artists:
                artist_counts[artist] += 1
            track_counts[(row["track_id"], row["track_name"], normalized_artists)] += 1

        artists = [
            {"name": name, "play_count": count}
            for name, count in artist_counts.most_common(limit)
        ]
        tracks = [
            {
                "track_id": track_id,
                "name": name,
                "artists": list(track_artists),
                "play_count": count,
            }
            for (track_id, name, track_artists), count in track_counts.most_common(limit)
        ]
        return {"total_plays": len(rows), "artists": artists, "tracks": tracks}
