from __future__ import annotations

from app.config import Settings
from app.music.api_enhanced_provider import ApiEnhancedMusicProvider
from app.music.mock_provider import MockMusicProvider
from app.music.provider import MusicProvider


def build_music_provider(settings: Settings) -> MusicProvider:
    name = (settings.music_provider or "mock").lower()
    if name == "mock":
        return MockMusicProvider()
    if name == "api_enhanced":
        return ApiEnhancedMusicProvider(
            base_url=settings.music_api_base_url,
            timeout=settings.music_api_timeout_seconds,
        )
    raise RuntimeError(f"unsupported music provider: {settings.music_provider}")
