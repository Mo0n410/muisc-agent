from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = Field(default="development")
    app_host: str = Field(default="127.0.0.1")
    app_port: int = Field(default=8000)

    database_path: str = Field(default="./data/music_assistant.db")

    llm_provider: str = Field(default="gemini")
    gemini_api_key: str = Field(default="")
    gemini_model: str = Field(default="")

    music_provider: str = Field(default="mock")
    music_api_base_url: str = Field(default="http://127.0.0.1:3000")
    music_api_timeout_seconds: float = Field(default=10.0)

    player_backend: str = Field(default="mpv")
    mpv_binary: str = Field(default="mpv")
    mpv_socket_dir: str = Field(default="/tmp")
    default_volume: int = Field(default=60, ge=0, le=100)

    max_context_messages: int = Field(default=12, ge=1)
    max_search_results: int = Field(default=10, ge=1)

    def database_absolute_path(self) -> Path:
        path = Path(self.database_path)
        if not path.is_absolute():
            path = path.resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        return path


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def reset_settings_cache() -> None:
    global _settings
    _settings = None
