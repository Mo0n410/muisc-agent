from __future__ import annotations

from pathlib import Path

from app.config import Settings
from app.config_errors import ConfigurationError
from app.llm.base import ChatLLM
from app.llm.fake import FakeChatLLM
from app.llm.gemini import GeminiChatLLM
from app.music.music_provider_factory import build_music_provider
from app.music.player import AudioPlayer, MpvPlayer, PlayerError
from app.music.provider import MusicProvider

SUPPORTED_LLM_PROVIDERS = ("gemini", "fake")
SUPPORTED_PLAYER_BACKENDS = ("mpv",)


def build_llm(settings: Settings) -> ChatLLM:
    provider = (settings.llm_provider or "").strip().lower()
    if provider == "gemini":
        return GeminiChatLLM(api_key=settings.gemini_api_key, model=settings.gemini_model)
    if provider == "fake":
        return FakeChatLLM()
    raise ConfigurationError(
        f"不支持的 LLM_PROVIDER: {settings.llm_provider!r}; "
        f"仅支持 {SUPPORTED_LLM_PROVIDERS}"
    )


def build_player(settings: Settings) -> AudioPlayer:
    backend = (settings.player_backend or "").strip().lower()
    if backend != "mpv":
        raise ConfigurationError(
            f"不支持的 PLAYER_BACKEND: {settings.player_backend!r}; "
            f"仅支持 {SUPPORTED_PLAYER_BACKENDS}"
        )
    socket_dir = Path(settings.mpv_socket_dir or "/tmp")
    try:
        return MpvPlayer(mpv_binary=settings.mpv_binary, socket_dir=socket_dir)
    except PlayerError as exc:
        raise ConfigurationError(str(exc)) from exc


__all__ = [
    "ConfigurationError",
    "SUPPORTED_LLM_PROVIDERS",
    "SUPPORTED_PLAYER_BACKENDS",
    "build_llm",
    "build_music_provider",
    "build_player",
    "ChatLLM",
    "MusicProvider",
    "AudioPlayer",
]
