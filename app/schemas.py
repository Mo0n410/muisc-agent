from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class IntentType(StrEnum):
    CHAT = "chat"
    SEARCH_MUSIC = "search_music"
    PLAY = "play"
    PAUSE = "pause"
    RESUME = "resume"
    NEXT = "next"
    PREVIOUS = "previous"
    SET_VOLUME = "set_volume"
    NOW_PLAYING = "now_playing"
    SHOW_QUEUE = "show_queue"
    REMEMBER_PREFERENCE = "remember_preference"
    FORGET_PREFERENCE = "forget_preference"
    UNKNOWN = "unknown"


class Intent(BaseModel):
    type: IntentType
    query: str | None = None
    index: int | None = None
    volume: int | None = Field(default=None, ge=0, le=100)
    preference_kind: str | None = None
    preference_value: str | None = None
    preference_sentiment: str | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    raw_text: str = ""


class ChatRequest(BaseModel):
    user_id: str = "default-user"
    session_id: str
    text: str = Field(min_length=1, max_length=2000)


class TrackDTO(BaseModel):
    id: str
    name: str
    artists: list[str] = Field(default_factory=list)
    album: str | None = None
    duration_ms: int | None = None
    playable_url: str | None = None
    source: str = "unknown"
    extra: dict[str, Any] = Field(default_factory=dict)


class PlaybackStateDTO(BaseModel):
    status: str
    current_track: TrackDTO | None = None
    queue: list[TrackDTO] = Field(default_factory=list)
    queue_index: int | None = None
    volume: int = 60


class ChatResponse(BaseModel):
    session_id: str
    intent: Intent
    reply: str
    tracks: list[TrackDTO] = Field(default_factory=list)
    playback: PlaybackStateDTO | None = None


class HealthResponse(BaseModel):
    status: str
    music_provider: str
    llm_provider: str
