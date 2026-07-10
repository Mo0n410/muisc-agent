from __future__ import annotations

from abc import ABC, abstractmethod

from app.schemas import TrackDTO


class MusicProvider(ABC):
    """Abstract interface for a music metadata + URL provider."""

    name: str = "unknown"

    @abstractmethod
    async def search(self, query: str, limit: int = 10) -> list[TrackDTO]:
        raise NotImplementedError

    @abstractmethod
    async def get_playable_url(self, track_id: str) -> str | None:
        raise NotImplementedError

    async def aclose(self) -> None:
        """Cleanup hook. Default is a no-op."""
        return None
