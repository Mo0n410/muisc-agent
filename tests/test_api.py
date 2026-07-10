from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.db import Database
from app.intent_router import IntentRouter
from app.llm.fake import FakeChatLLM
from app.main import create_app
from app.music.mock_provider import MockMusicProvider
from app.music.player import FakePlayer
from app.music.service import MusicService
from app.orchestrator import Orchestrator
from app.repositories.conversation_repository import ConversationRepository
from app.repositories.preference_repository import PreferenceRepository


@pytest.fixture
def client(settings: Settings, temp_db_path) -> TestClient:
    db = Database(temp_db_path)
    db.initialize()
    fake_player = FakePlayer()
    fake_llm = FakeChatLLM()
    provider = MockMusicProvider(playable_url="http://example/audio.mp3")
    service = MusicService(provider=provider, player=fake_player, default_volume=settings.default_volume)
    orchestrator = Orchestrator(
        router=IntentRouter(),
        music_service=service,
        conversation_repo=ConversationRepository(db),
        preference_repo=PreferenceRepository(db),
        llm=fake_llm,
        max_context_messages=settings.max_context_messages,
    )
    app = create_app(settings=settings, orchestrator=orchestrator)
    return TestClient(app)


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["music_provider"] == "mock"


def test_chat_search(client: TestClient) -> None:
    response = client.post(
        "/v1/chat",
        json={"user_id": "u1", "session_id": "s1", "text": "搜索周杰伦"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["intent"]["type"] == "search_music"
    assert len(body["tracks"]) >= 2


def test_chat_invalid_empty_text_returns_422(client: TestClient) -> None:
    response = client.post(
        "/v1/chat",
        json={"user_id": "u1", "session_id": "s1", "text": ""},
    )
    assert response.status_code == 422


def test_unexpected_exception_does_not_leak_stack(temp_db_path) -> None:
    # Build a separate orchestrator whose provider raises an internal error
    # to confirm the API returns a friendly message instead of a 500 stack trace.
    db = Database(temp_db_path)
    db.initialize()
    fake_player = FakePlayer()

    class BoomProvider(MockMusicProvider):
        async def search(self, query, limit=10):
            raise RuntimeError("boom")

    fake_llm = FakeChatLLM()
    service = MusicService(provider=BoomProvider(), player=fake_player)
    orchestrator = Orchestrator(
        router=IntentRouter(),
        music_service=service,
        conversation_repo=ConversationRepository(db),
        preference_repo=PreferenceRepository(db),
        llm=fake_llm,
        max_context_messages=12,
    )
    app = create_app(orchestrator=orchestrator)
    with TestClient(app) as c:
        response = c.post(
            "/v1/chat",
            json={"user_id": "u1", "session_id": "s1", "text": "搜索周杰伦"},
        )
    assert response.status_code == 200
    body = response.json()
    assert "音乐服务暂时不可用" in body["reply"]
    assert "Traceback" not in body["reply"]


def test_playback_endpoint(client: TestClient) -> None:
    client.post("/v1/chat", json={"user_id": "u1", "session_id": "s1", "text": "搜索周杰伦"})
    response = client.get("/v1/sessions/s1/playback")
    assert response.status_code == 200
    body = response.json()
    assert "status" in body
    assert body["volume"] >= 0


def test_volume_control(client: TestClient) -> None:
    response = client.post(
        "/v1/chat",
        json={"user_id": "u1", "session_id": "s1", "text": "音量50"},
    )
    assert response.status_code == 200
    assert "50" in response.json()["reply"]


def test_forget_preference_via_api(client: TestClient) -> None:
    """End-to-end: POST /v1/chat with '忘记我喜欢周杰伦' should classify
    as forget_preference and remove the previously stored preference.
    """
    remember = client.post(
        "/v1/chat",
        json={"user_id": "u1", "session_id": "s1", "text": "我喜欢周杰伦"},
    )
    assert remember.status_code == 200
    assert remember.json()["intent"]["type"] == "remember_preference"

    response = client.post(
        "/v1/chat",
        json={"user_id": "u1", "session_id": "s1", "text": "忘记我喜欢周杰伦"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["intent"]["type"] == "forget_preference"
    assert body["intent"]["preference_value"] == "周杰伦"
    assert "已经忘记" in body["reply"]

    # Second forget: nothing was stored, so the reply should say so.
    again = client.post(
        "/v1/chat",
        json={"user_id": "u1", "session_id": "s1", "text": "忘记周杰伦"},
    )
    assert again.status_code == 200
    assert "没有记住" in again.json()["reply"]
