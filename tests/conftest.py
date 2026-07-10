from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from app import config as app_config


@pytest.fixture
def temp_db_path(tmp_path: Path) -> Iterator[Path]:
    db_file = tmp_path / "test.db"
    yield db_file
    if db_file.exists():
        db_file.unlink()


@pytest.fixture(autouse=True)
def _reset_settings_cache() -> Iterator[None]:
    app_config.reset_settings_cache()
    yield
    app_config.reset_settings_cache()


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    db_path = tmp_path / "music_assistant.db"
    monkeypatch.setenv("DATABASE_PATH", str(db_path))
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-test-model")
    monkeypatch.setenv("MUSIC_PROVIDER", "mock")
    monkeypatch.setenv("MUSIC_API_BASE_URL", "http://127.0.0.1:3000")
    monkeypatch.setenv("MPV_BINARY", "mpv")
    monkeypatch.setenv("DEFAULT_VOLUME", "60")
    monkeypatch.setenv("MAX_CONTEXT_MESSAGES", "12")
    monkeypatch.setenv("MAX_SEARCH_RESULTS", "10")
    app_config.reset_settings_cache()
    return app_config.get_settings()


@pytest.fixture
def fake_song_url() -> str:
    return "http://example.com/audio/sample.mp3"
