from __future__ import annotations

from app.music.provider import MusicProvider
from app.schemas import TrackDTO


class MockMusicProvider(MusicProvider):
    """Deterministic in-memory provider used for development and tests."""

    name = "mock"

    def __init__(self, playable_url: str | None = None) -> None:
        # Default to a working URL; if the caller explicitly passes an empty
        # string we keep it as-is so tests can simulate "no playable URL".
        if playable_url is None:
            self._playable_url = "http://example.com/audio/mock.mp3"
        else:
            self._playable_url = playable_url
        self._catalog: list[TrackDTO] = [
            TrackDTO(
                id="mock-1",
                name="晴天",
                artists=["周杰伦"],
                album="叶惠美",
                duration_ms=269000,
                source="mock",
            ),
            TrackDTO(
                id="mock-2",
                name="稻香",
                artists=["周杰伦"],
                album="魔杰座",
                duration_ms=223000,
                source="mock",
            ),
            TrackDTO(
                id="mock-3",
                name="十年",
                artists=["陈奕迅"],
                album="黑白灰",
                duration_ms=205000,
                source="mock",
            ),
            TrackDTO(
                id="mock-4",
                name="江南",
                artists=["林俊杰"],
                album="第二天堂",
                duration_ms=240000,
                source="mock",
            ),
        ]

    def _attach_url(self, track: TrackDTO) -> TrackDTO:
        return track.model_copy(update={"playable_url": self._playable_url})

    async def search(self, query: str, limit: int = 10) -> list[TrackDTO]:
        q = query.strip().lower()
        if not q:
            return []
        matches: list[TrackDTO] = []
        for track in self._catalog:
            haystacks = [track.name.lower()] + [a.lower() for a in track.artists]
            if any(q in h for h in haystacks):
                matches.append(self._attach_url(track))
                if len(matches) >= limit:
                    break
        return matches

    async def get_playable_url(self, track_id: str) -> str | None:
        for track in self._catalog:
            if track.id == track_id:
                return self._playable_url
        return None
