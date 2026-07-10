"""Phase 1 smoke test.

This script must never modify or delete the project .env file.

It runs entirely against in-memory fakes (MockMusicProvider, FakePlayer,
FakeChatLLM) and a temporary SQLite file. It does not read .env, does not call
any real network, does not start mpv.

Only prints ``PHASE 1 TEXT BUSINESS LOOP: PASS`` when every assertion passes.
"""

from __future__ import annotations

import asyncio
import shutil
import sys
import tempfile
import uuid
from pathlib import Path

# Make project root importable when invoked as a plain script.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# This script must never modify or delete the project .env file.
# It builds all dependencies directly with explicit constants, so we do NOT
# touch pydantic-settings, the project .env, or any user config file.
#
# Only state owned by this script may be created or removed:
#   _TMP_HOME  - a fresh mkdtemp prefix; the cleanup step is allowed to delete
#                this and only this directory.

_TMP_HOME = Path(tempfile.mkdtemp(prefix="ma-smoke-"))
_TMP_DB = _TMP_HOME / "smoke.db"
_TMP_MPV_SOCKETS = _TMP_HOME / "mpv"

DEFAULT_VOLUME = 60
MAX_CONTEXT_MESSAGES = 12
PLAYABLE_URL = "http://example/audio.mp3"

from app.db import Database  # noqa: E402
from app.intent_router import IntentRouter  # noqa: E402
from app.llm.fake import FakeChatLLM  # noqa: E402
from app.music.mock_provider import MockMusicProvider  # noqa: E402
from app.music.player import FakePlayer  # noqa: E402
from app.music.service import STATUS_PAUSED, STATUS_PLAYING, MusicService  # noqa: E402
from app.orchestrator import Orchestrator  # noqa: E402
from app.repositories.conversation_repository import ConversationRepository  # noqa: E402
from app.repositories.preference_repository import PreferenceRepository  # noqa: E402


def _build() -> tuple[Orchestrator, FakePlayer, Database]:
    # Direct construction with explicit constants — no pydantic-settings, no .env.
    _TMP_MPV_SOCKETS.mkdir(parents=True, exist_ok=True)
    db = Database(_TMP_DB)
    db.initialize()
    player = FakePlayer()
    provider = MockMusicProvider(playable_url=PLAYABLE_URL)
    service = MusicService(
        provider=provider, player=player, default_volume=DEFAULT_VOLUME
    )
    orch = Orchestrator(
        router=IntentRouter(),
        music_service=service,
        conversation_repo=ConversationRepository(db),
        preference_repo=PreferenceRepository(db),
        llm=FakeChatLLM(),
        max_context_messages=MAX_CONTEXT_MESSAGES,
    )
    return orch, player, db


async def _main() -> int:
    orch, player, db = _build()
    user_id = "smoke-user"
    other_user = "other-user"
    session_a = f"smoke-{uuid.uuid4().hex[:6]}"
    session_b = f"smoke-{uuid.uuid4().hex[:6]}"
    session_c = f"smoke-{uuid.uuid4().hex[:6]}"

    # ------------------------------------------------------------------ [1/9]
    print("[1/9] 搜索周杰伦")
    r = await orch.handle(user_id, session_a, "搜索周杰伦")
    assert r.intent.type == "search_music", r.intent
    assert len(r.tracks) >= 2, r.tracks
    assert r.tracks[0].name == "晴天"
    assert r.tracks[1].name == "稻香"
    print("    OK ->", r.reply.splitlines()[0])

    # ------------------------------------------------------------------ [2/9]
    print("[2/9] 播放第二首")
    r = await orch.handle(user_id, session_a, "播放第二首")
    assert r.intent.type == "play", r.intent
    assert "稻香" in r.reply
    assert r.playback is not None
    assert r.playback.status == STATUS_PLAYING
    assert r.playback.current_track is not None
    assert r.playback.current_track.name == "稻香"
    assert player.actions[-1][0] == "play"
    assert player.actions[-1][1]["volume"] == DEFAULT_VOLUME
    print("    OK ->", r.reply)

    # ------------------------------------------------------------------ [3/9]
    print("[3/9] 暂停")
    r = await orch.handle(user_id, session_a, "暂停")
    assert "已暂停" in r.reply
    assert r.playback is not None
    assert r.playback.status == STATUS_PAUSED
    assert r.playback.current_track is not None
    assert r.playback.current_track.name == "稻香"
    assert player.actions[-1][0] == "pause"
    print("    OK ->", r.reply)

    # ------------------------------------------------------------------ [4/9]
    print("[4/9] 继续播放")
    r = await orch.handle(user_id, session_a, "继续播放")
    assert "已继续播放" in r.reply
    assert r.playback is not None
    assert r.playback.status == STATUS_PLAYING
    assert r.playback.current_track is not None
    assert r.playback.current_track.name == "稻香"
    assert player.actions[-1][0] == "resume"
    print("    OK ->", r.reply)

    # ------------------------------------------------------------------ [5/9]
    print("[5/9] 设置音量")
    r = await orch.handle(user_id, session_a, "音量30")
    assert r.intent.type == "set_volume"
    assert r.playback is not None
    assert r.playback.volume == 30
    assert player.actions[-1][0] == "set_volume"
    assert player.actions[-1][1]["volume"] == 30
    print("    OK ->", r.reply)

    # ------------------------------------------------------------------ [6/9]
    print("[6/9] 记录偏好: 我喜欢周杰伦")
    r = await orch.handle(user_id, session_a, "我喜欢周杰伦")
    assert r.intent.type == "remember_preference", r.intent
    assert r.playback is not None
    assert r.playback.volume == 30
    row = db.fetchone(
        "SELECT sentiment, value FROM preferences WHERE user_id = ?",
        (user_id,),
    )
    assert row is not None
    assert row["sentiment"] == "like"
    assert row["value"] == "周杰伦"
    print("    OK ->", r.reply)

    # ------------------------------------------------------------------ [7/9]
    print("[7/9] 另一 user 不能读取该偏好")
    r = await orch.handle(other_user, session_c, "今天心情不太好")
    assert r.intent.type == "chat", r.intent
    assert "周杰伦" not in r.reply
    print("    OK ->", r.reply)

    # ------------------------------------------------------------------ [8/9]
    print("[8/9] 新 session 能读取同 user 的长期偏好")
    r = await orch.handle(user_id, session_b, "今天心情不太好")
    assert r.intent.type == "chat", r.intent
    assert "周杰伦" in r.reply, r.reply
    print("    OK ->", r.reply)

    # ------------------------------------------------------------------ [9/9]
    print("[9/9] dislike 可覆盖 like")
    r = await orch.handle(user_id, session_a, "我不喜欢周杰伦")
    assert r.intent.type == "remember_preference"
    row = db.fetchone(
        "SELECT sentiment FROM preferences WHERE user_id = ? AND value = ?",
        (user_id, "周杰伦"),
    )
    assert row is not None and row["sentiment"] == "dislike"
    print("    OK ->", r.reply)

    print()
    print("PHASE 1 TEXT BUSINESS LOOP: PASS")
    return 0


def _cleanup() -> None:
    # Strictly limited: only the directory this script created is removed.
    shutil.rmtree(_TMP_HOME, ignore_errors=True)


if __name__ == "__main__":
    rc = 1
    try:
        rc = asyncio.run(_main())
    finally:
        _cleanup()
    raise SystemExit(rc)
