from __future__ import annotations

from app.config import Settings
from app.config_errors import ConfigurationError
from app.music.api_enhanced_provider import ApiEnhancedMusicProvider
from app.music.mock_provider import MockMusicProvider
from app.music.provider import MusicProvider

SUPPORTED_MUSIC_PROVIDERS = ("mock", "api_enhanced")


def build_music_provider(settings: Settings) -> MusicProvider:
    name = (settings.music_provider or "").strip().lower()
    if name == "mock":
        return MockMusicProvider()
    if name == "api_enhanced":
        return ApiEnhancedMusicProvider(
            base_url=settings.music_api_base_url,
            timeout=settings.music_api_timeout_seconds,
        )
    raise ConfigurationError(
        f"不支持的 MUSIC_PROVIDER: {settings.music_provider!r}; "
        f"仅支持 {SUPPORTED_MUSIC_PROVIDERS}"
    )


__all__ = [
    "SUPPORTED_MUSIC_PROVIDERS",
    "build_music_provider",
    "MusicProvider",
    "ConfigurationError",
]
