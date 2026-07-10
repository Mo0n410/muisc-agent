"""Phase 1 smoke test. Runs against the orchestrator in mock mode.

Usage:
    python scripts/smoke_test.py

Only prints PHASE 1 TEXT BUSINESS LOOP: PASS when every assertion succeeds.
"""

from __future__ import annotations

import asyncio
import os
import sys
import uuid
from pathlib import Path

# Ensure the project root is on sys.path when run as a plain script.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Force mock mode for this smoke test.
os.environ.setdefault("MUSIC_PROVIDER", "mock")
os.environ.setdefault("LLM_PROVIDER", "gemini")
os.environ.setdefault("GEMINI_API_KEY", "")
os.environ.setdefault("GEMINI_MODEL", "gemini-smoke-model")
os.environ.setdefault("MPV_BINARY", "mpv")
os.environ.setdefault("DATABASE_PATH", str(ROOT / "data" / "smoke.db"))

from app.config import get_settings, reset_settings_cache  # noqa: E402
from app.db import Database  # noqa: E402
from app.intent_router import IntentRouter  # noqa: E402
from app.llm.fake import FakeChatLLM  # noqa: E402
from app.music.mock_provider import MockMusicProvider  # noqa: E402
from app.music.player import FakePlayer  # noqa: E402
from app.music.service import MusicService  # noqa: E402
from app.orchestrator import Orchestrator  # noqa: E402
from app.repositories.conversation_repository import ConversationRepository  # noqa: E402
from app.repositories.preference_repository import PreferenceRepository  # noqa: E402


def _build() -> Orchestrator:
    reset_settings_cache()
    settings = get_settings()
    db = Database(settings.database_absolute_path())
    db.initialize()
    player = FakePlayer()
    provider = MockMusicProvider(playable_url="http://example/audio.mp3")
    service = MusicService(provider=provider, player=player, default_volume=settings.default_volume)
    return Orchestrator(
        router=IntentRouter(),
        music_service=service,
        conversation_repo=ConversationRepository(db),
        preference_repo=PreferenceRepository(db),
        llm=FakeChatLLM(),
        max_context_messages=settings.max_context_messages,
    )


async def _main() -> int:
    orchestrator = _build()
    user_id = "smoke-user"
    session_a = f"smoke-{uuid.uuid4().hex[:6]}"
    session_b = f"smoke-{uuid.uuid4().hex[:6]}"

    print("[1/8] 搜索周杰伦")
    r = await orchestrator.handle(user_id, session_a, "搜索周杰伦")
    assert r.intent.type == "search_music", r.intent
    assert len(r.tracks) >= 2
    print("    OK ->", r.reply.splitlines()[0])

    print("[2/8] 播放第二首")
    r = await orchestrator.handle(user_id, session_a, "播放第二首")
    assert r.intent.type == "play"
    assert "稻香" in r.reply
    print("    OK ->", r.reply)

    print("[3/8] 暂停")
    r = await orchestrator.handle(user_id, session_a, "暂停")
    assert "已暂停" in r.reply
    print("    OK ->", r.reply)

    print("[4/8] 继续")
    r = await orchestrator.handle(user_id, session_a, "继续播放")
    assert "已继续播放" in r.reply
    print("    OK ->", r.reply)

    print("[5/8] 设置音量")
    r = await orchestrator.handle(user_id, session_a, "音量30")
    assert r.intent.type == "set_volume"
    assert r.playback is not None and r.playback.volume == 30
    print("    OK ->", r.reply)

    print("[6/8] 记录偏好: 我喜欢周杰伦")
    r = await orchestrator.handle(user_id, session_a, "我喜欢周杰伦")
    assert r.intent.type == "remember_preference"
    assert "记住了" in r.reply
    print("    OK ->", r.reply)

    print("[7/8] 创建新 session")
    r = await orchestrator.handle(user_id, session_b, "现在播放什么")
    assert r.intent.type == "now_playing"
    print("    OK ->", r.reply)

    print("[8/8] 新 session 仍能读取长期偏好")
    r = await orchestrator.handle(user_id, session_b, "今天心情不太好")
    assert r.intent.type == "chat"
    assert "周杰伦" in r.reply  # FakeChatLLM echoes saved likes
    print("    OK ->", r.reply)

    print()
    print("PHASE 1 TEXT BUSINESS LOOP: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(_main()))
