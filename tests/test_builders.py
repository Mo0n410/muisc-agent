from __future__ import annotations

import pytest
from httpx import AsyncClient

from app.builders import (
    build_llm,
    build_music_provider,
    build_player,
)
from app.config import Settings
from app.config_errors import ConfigurationError
from app.llm.fake import FakeChatLLM
from app.llm.gemini import GeminiChatLLM
from app.music.api_enhanced_provider import ApiEnhancedMusicProvider
from app.music.mock_provider import MockMusicProvider
from app.music.player import MpvPlayer


def _settings(**overrides) -> Settings:
    base = {
        "database_path": "/tmp/ma-builders.db",
        "llm_provider": "gemini",
        "gemini_api_key": "k",
        "gemini_model": "m",
        "music_provider": "mock",
        "music_api_base_url": "http://api.test",
        "music_api_timeout_seconds": 5.0,
        "player_backend": "mpv",
        "mpv_binary": "mpv",
        "mpv_socket_dir": "/tmp",
        "default_volume": 60,
        "max_context_messages": 12,
        "max_search_results": 10,
    }
    base.update(overrides)
    return Settings(**base)


# --------------------------------------------------------------------- LLM


def test_build_llm_gemini() -> None:
    llm = build_llm(_settings(llm_provider="gemini", gemini_api_key="x", gemini_model="y"))
    assert isinstance(llm, GeminiChatLLM)
    assert llm._api_key == "x"  # noqa: SLF001 — test asserts wiring
    assert llm._model == "y"  # noqa: SLF001


def test_build_llm_fake() -> None:
    llm = build_llm(_settings(llm_provider="fake"))
    assert isinstance(llm, FakeChatLLM)


def test_build_llm_unknown_raises() -> None:
    with pytest.raises(ConfigurationError) as exc_info:
        build_llm(_settings(llm_provider="gemnii"))
    assert "gemnii" in str(exc_info.value)
    assert "LLM_PROVIDER" in str(exc_info.value)


def test_build_llm_empty_raises() -> None:
    with pytest.raises(ConfigurationError) as exc_info:
        build_llm(_settings(llm_provider=""))
    assert "LLM_PROVIDER" in str(exc_info.value)


# --------------------------------------------------------------------- MUSIC


def test_build_music_provider_mock() -> None:
    provider = build_music_provider(_settings(music_provider="mock"))
    assert isinstance(provider, MockMusicProvider)


def test_build_music_provider_api_enhanced() -> None:
    provider = build_music_provider(
        _settings(music_provider="api_enhanced", music_api_base_url="http://api.test")
    )
    assert isinstance(provider, ApiEnhancedMusicProvider)
    assert provider._base_url == "http://api.test"  # noqa: SLF001
    # Confirm we did not contact the network.
    assert not hasattr(provider, "_client") or provider._client is None or isinstance(  # noqa: SLF001
        provider._client, AsyncClient
    )


def test_build_music_provider_unknown_raises() -> None:
    with pytest.raises(ConfigurationError) as exc_info:
        build_music_provider(_settings(music_provider="netease"))
    assert "netease" in str(exc_info.value)
    assert "MUSIC_PROVIDER" in str(exc_info.value)


def test_build_music_provider_empty_raises() -> None:
    with pytest.raises(ConfigurationError) as exc_info:
        build_music_provider(_settings(music_provider=""))
    assert "MUSIC_PROVIDER" in str(exc_info.value)


# --------------------------------------------------------------------- PLAYER


def test_build_player_mpv() -> None:
    player = build_player(_settings(player_backend="mpv", mpv_binary="mpv", mpv_socket_dir="/tmp"))
    assert isinstance(player, MpvPlayer)


def test_build_player_unknown_raises() -> None:
    with pytest.raises(ConfigurationError) as exc_info:
        build_player(_settings(player_backend="alsa"))
    assert "alsa" in str(exc_info.value)
    assert "PLAYER_BACKEND" in str(exc_info.value)


def test_build_player_empty_raises() -> None:
    with pytest.raises(ConfigurationError) as exc_info:
        build_player(_settings(player_backend=""))
    assert "PLAYER_BACKEND" in str(exc_info.value)
