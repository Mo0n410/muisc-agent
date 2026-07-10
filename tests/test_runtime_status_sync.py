"""Tests for the runtime status synchronisation between AudioPlayer
implementations and MusicService.

The contract:
  * AudioPlayer.get_status() reports "playing" / "paused" / "idle".
  * MusicService queries the player on snapshot_dto / now_playing / pause /
    resume / show_queue and overwrites state.status with whatever the
    player says — *unless* the player raises PlayerError, in which case
    the previous status is kept.
  * A track that finishes naturally must show up as "idle" on the next
    snapshot, while leaving queue / queue_index / current_track in place.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from app.db import Database
from app.intent_router import IntentRouter
from app.llm.fake import FakeChatLLM
from app.music.mock_provider import MockMusicProvider
from app.music.player import (
    STATUS_IDLE,
    STATUS_PAUSED,
    STATUS_PLAYING,
    AudioPlayer,
    FakePlayer,
    MpvPlayer,
    PlayerError,
)
from app.music.service import MusicService
from app.orchestrator import Orchestrator
from app.repositories.conversation_repository import ConversationRepository
from app.repositories.preference_repository import PreferenceRepository


@pytest.fixture
def short_tmp_dir() -> Path:
    """Use a directory under /tmp so AF_UNIX paths stay short enough."""
    base = Path("/tmp/music-assistant-test")
    base.mkdir(parents=True, exist_ok=True)
    return base


# ============================================================ FakePlayer


@pytest.mark.asyncio
async def test_fake_player_status_transitions() -> None:
    player = FakePlayer()
    assert await player.get_status() == STATUS_IDLE
    await player.play("http://x/audio.mp3", volume=40)
    assert await player.get_status() == STATUS_PLAYING
    await player.pause()
    assert await player.get_status() == STATUS_PAUSED
    await player.resume()
    assert await player.get_status() == STATUS_PLAYING
    await player.stop()
    assert await player.get_status() == STATUS_IDLE


@pytest.mark.asyncio
async def test_fake_player_close_returns_idle() -> None:
    player = FakePlayer()
    await player.play("http://x/audio.mp3", volume=40)
    await player.close()
    assert await player.get_status() == STATUS_IDLE


@pytest.mark.asyncio
async def test_fake_player_simulated_natural_end_returns_idle() -> None:
    """Simulate the underlying player finishing a track on its own."""
    player = FakePlayer()
    await player.play("http://x/audio.mp3", volume=40)
    assert await player.get_status() == STATUS_PLAYING
    player.simulate_track_finished = True
    assert await player.get_status() == STATUS_IDLE


# ============================================================ MpvPlayer (no real mpv)


def _stub_proc(*, returncode: int | None = 0) -> Any:
    proc = MagicMock()
    proc.returncode = returncode
    proc.process = proc
    return proc


def _wire_mpv(player: MpvPlayer, *, idle_active: bool, pause: bool) -> AsyncMock:
    """Install a fake _send_command that returns canned properties."""
    responses = [
        {"data": idle_active, "error": "success"},
        {"data": pause, "error": "success"},
    ]
    generate = AsyncMock(side_effect=responses)
    player._send_command = generate  # type: ignore[assignment]
    return generate


@pytest.mark.asyncio
async def test_mpv_player_no_process_returns_idle() -> None:
    player = MpvPlayer(mpv_binary="mpv", socket_dir=Path("/tmp"))
    assert player._proc is None
    assert await player.get_status() == STATUS_IDLE


@pytest.mark.asyncio
async def test_mpv_player_process_exited_returns_idle() -> None:
    player = MpvPlayer(mpv_binary="mpv", socket_dir=Path("/tmp"))
    proc = _stub_proc(returncode=0)  # already exited
    player._proc = proc  # type: ignore[assignment]
    assert await player.get_status() == STATUS_IDLE
    # Cleanup should have been triggered; _proc reset to None.
    assert player._proc is None


@pytest.mark.asyncio
async def test_mpv_player_idle_active_true_returns_idle() -> None:
    player = MpvPlayer(mpv_binary="mpv", socket_dir=Path("/tmp"))
    player._proc = _stub_proc(returncode=None)  # type: ignore[assignment]
    _wire_mpv(player, idle_active=True, pause=False)
    assert await player.get_status() == STATUS_IDLE


@pytest.mark.asyncio
async def test_mpv_player_paused_returns_paused() -> None:
    player = MpvPlayer(mpv_binary="mpv", socket_dir=Path("/tmp"))
    player._proc = _stub_proc(returncode=None)  # type: ignore[assignment]
    _wire_mpv(player, idle_active=False, pause=True)
    assert await player.get_status() == STATUS_PAUSED


@pytest.mark.asyncio
async def test_mpv_player_playing_returns_playing() -> None:
    player = MpvPlayer(mpv_binary="mpv", socket_dir=Path("/tmp"))
    player._proc = _stub_proc(returncode=None)  # type: ignore[assignment]
    _wire_mpv(player, idle_active=False, pause=False)
    assert await player.get_status() == STATUS_PLAYING


@pytest.mark.asyncio
@pytest.mark.asyncio
async def test_mpv_player_transient_ipc_error_raises_without_cleanup(
    short_tmp_dir: Path,
) -> None:
    """When the process is still alive AND the socket file still exists,
    a failing IPC call is treated as a transient protocol error: we raise
    PlayerError, do NOT clean up, and do NOT report idle. MusicService
    then keeps the previous status instead of mis-reporting a finished
    track.
    """
    player = MpvPlayer(mpv_binary="mpv", socket_dir=short_tmp_dir)
    proc = _stub_proc(returncode=None)
    proc.process.terminate = MagicMock()
    proc.process.wait = AsyncMock(return_value=0)
    proc.process.kill = MagicMock()
    # Pretend the socket file is still on disk.
    proc.socket_path.exists.return_value = True
    player._proc = proc  # type: ignore[assignment]

    async def boom(*_args: Any, **_kw: Any) -> Any:
        raise PlayerError("protocol glitch")

    player._send_command = boom  # type: ignore[assignment]

    cleaned: list[bool] = []

    async def tracking_cleanup() -> None:
        cleaned.append(True)

    player._cleanup_proc = tracking_cleanup  # type: ignore[assignment]

    with pytest.raises(PlayerError) as exc_info:
        await player.get_status()
    assert "无法查询 mpv 播放状态" in str(exc_info.value)
    # We must NOT have torn down the still-living mpv.
    assert cleaned == []
    assert player._proc is not None
    # terminate must not have been called either.
    proc.process.terminate.assert_not_called()


@pytest.mark.asyncio
async def test_mpv_player_ipc_failure_with_missing_socket_cleans_up(
    short_tmp_dir: Path,
) -> None:
    """If the socket file is gone but the recorded process is still
    alive, the player is genuinely unreachable: clean up and report idle.
    """
    player = MpvPlayer(mpv_binary="mpv", socket_dir=short_tmp_dir)
    proc = _stub_proc(returncode=None)
    proc.process.terminate = MagicMock()
    proc.process.wait = AsyncMock(return_value=0)
    proc.process.kill = MagicMock()
    # The socket file has been removed under us.
    proc.socket_path.exists.return_value = False
    player._proc = proc  # type: ignore[assignment]

    async def boom(*_args: Any, **_kw: Any) -> Any:
        raise PlayerError("socket gone")

    player._send_command = boom  # type: ignore[assignment]
    cleaned: list[bool] = []
    original_cleanup = player._cleanup_proc

    async def tracking_cleanup() -> None:
        cleaned.append(True)
        await original_cleanup()

    player._cleanup_proc = tracking_cleanup  # type: ignore[assignment]
    assert await player.get_status() == STATUS_IDLE
    assert cleaned


# ============================================================ MusicService


def _build_service(player: AudioPlayer) -> MusicService:
    provider = MockMusicProvider(playable_url="http://example/audio.mp3")
    return MusicService(provider=provider, player=player, default_volume=60)


@pytest.mark.asyncio
async def test_service_snapshot_reflects_idle_after_natural_end() -> None:
    player = FakePlayer()
    service = _build_service(player)
    await service.search("s1", "周杰伦", limit=10)
    await service.play("s1", index=0)
    # Player is now playing; snapshot must agree.
    snap_playing = await service.snapshot_dto("s1")
    assert snap_playing.status == STATUS_PLAYING

    # The underlying track finished on its own.
    player.simulate_track_finished = True
    snap_idle = await service.snapshot_dto("s1")
    assert snap_idle.status == STATUS_IDLE
    # Queue + queue_index + current_track are preserved (no auto-advance).
    assert snap_idle.queue_index == 0
    assert snap_idle.current_track is not None
    assert snap_idle.current_track.name == "晴天"
    assert len(snap_idle.queue) >= 1


@pytest.mark.asyncio
async def test_service_now_playing_after_natural_end() -> None:
    player = FakePlayer()
    service = _build_service(player)
    await service.search("s1", "周杰伦", limit=10)
    await service.play("s1", index=0)
    player.simulate_track_finished = True

    result = await service.now_playing("s1")
    assert "当前没有正在播放的歌曲" in result.reply
    # playback DTO should now read idle.
    assert result.playback.status == STATUS_IDLE


@pytest.mark.asyncio
async def test_service_pause_after_natural_end_reports_no_song() -> None:
    player = FakePlayer()
    service = _build_service(player)
    await service.search("s1", "周杰伦", limit=10)
    await service.play("s1", index=0)
    player.simulate_track_finished = True

    result = await service.pause("s1")
    assert "当前没有正在播放的歌曲" in result.reply
    assert result.playback.status == STATUS_IDLE


@pytest.mark.asyncio
async def test_service_resume_after_natural_end_reports_no_song() -> None:
    player = FakePlayer()
    service = _build_service(player)
    await service.search("s1", "周杰伦", limit=10)
    await service.play("s1", index=0)
    player.simulate_track_finished = True

    result = await service.resume("s1")
    assert "当前没有可继续的歌曲" in result.reply
    assert result.playback.status == STATUS_IDLE


@pytest.mark.asyncio
async def test_service_show_queue_preserves_index_but_updates_status() -> None:
    player = FakePlayer()
    service = _build_service(player)
    await service.search("s1", "周杰伦", limit=10)
    await service.play("s1", index=0)
    player.simulate_track_finished = True

    result = await service.show_queue("s1")
    assert "当前播放队列" in result.reply
    assert "晴天" in result.reply
    # The "▶" marker is placed at the previous index; status is idle.
    assert "▶" in result.reply
    assert result.playback.status == STATUS_IDLE


@pytest.mark.asyncio
async def test_service_paused_status_is_synced() -> None:
    player = FakePlayer()
    service = _build_service(player)
    await service.search("s1", "周杰伦", limit=10)
    await service.play("s1", index=0)
    await service.pause("s1")
    snap = await service.snapshot_dto("s1")
    assert snap.status == STATUS_PAUSED


@pytest.mark.asyncio
async def test_service_player_status_error_does_not_500_or_change_status(
    temp_db_path: Path,
) -> None:
    """When the player raises PlayerError, the previous status is kept
    and no 500-style crash escapes the service.
    """
    player = FakePlayer()
    service = _build_service(player)
    await service.search("s1", "周杰伦", limit=10)
    await service.play("s1", index=0)
    # Sanity: playing.
    assert (await service.snapshot_dto("s1")).status == STATUS_PLAYING

    # Swap in a player whose get_status always raises.
    class _BrokenPlayer(FakePlayer):
        async def get_status(self) -> str:  # type: ignore[override]
            raise PlayerError("ipc down")

    broken = _BrokenPlayer()
    # Preserve the action log so the underlying player still reports the
    # same play() call happened, but the status query is now broken.
    broken.actions = player.actions
    broken._current_url = player._current_url
    broken._is_paused = False
    broken.simulate_track_finished = False
    service._player = broken  # type: ignore[attr-defined]

    snap = await service.snapshot_dto("s1")
    # Status was previously "playing" and the player error must NOT turn it
    # into "idle".
    assert snap.status == STATUS_PLAYING

    # now_playing should still report a song, not "no song".
    np = await service.now_playing("s1")
    assert "正在播放" in np.reply


# ============================================================ API regression


def _build_orchestrator(player: FakePlayer):
    db = Database(temp_db_path=__import__("pathlib").Path("/tmp/ma-status-test.db"))
    return _make_orchestrator(db, player)


from pathlib import Path  # noqa: E402


def _make_orchestrator(db: Database, player: FakePlayer) -> Orchestrator:
    db.initialize()
    provider = MockMusicProvider(playable_url="http://example/audio.mp3")
    service = MusicService(provider=provider, player=player, default_volume=60)
    return Orchestrator(
        router=IntentRouter(),
        music_service=service,
        conversation_repo=ConversationRepository(db),
        preference_repo=PreferenceRepository(db),
        llm=FakeChatLLM(),
        max_context_messages=12,
    )


def test_api_playback_returns_idle_after_natural_end(
    temp_db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end check: orchestrator reports playing; FakePlayer finishes
    the track; GET /v1/sessions/{session_id}/playback reports idle.
    """
    from app.config import Settings, reset_settings_cache
    from app.main import create_app

    db = Database(temp_db_path)
    db.initialize()
    player = FakePlayer()
    orch = _make_orchestrator(db, player)

    settings = Settings(
        database_path=str(temp_db_path),
        llm_provider="fake",
        gemini_api_key="",
        gemini_model="m",
        music_provider="mock",
        music_api_base_url="http://x",
        music_api_timeout_seconds=1.0,
        player_backend="mpv",
        mpv_binary="mpv",
        mpv_socket_dir="/tmp",
        default_volume=60,
        max_context_messages=12,
        max_search_results=10,
    )
    reset_settings_cache()
    app = create_app(settings=settings, orchestrator=orch)
    with TestClient(app) as c:
        # Drive the player into the playing state.
        c.post(
            "/v1/chat",
            json={"user_id": "u1", "session_id": "s1", "text": "搜索周杰伦"},
        )
        c.post(
            "/v1/chat",
            json={"user_id": "u1", "session_id": "s1", "text": "播放第一首"},
        )
        mid = c.get("/v1/sessions/s1/playback").json()
        assert mid["status"] == "playing"

        # Simulate the underlying player finishing the current track.
        player.simulate_track_finished = True

        after = c.get("/v1/sessions/s1/playback").json()
        assert after["status"] == "idle", after
        # Queue and current_track are preserved.
        assert after["queue_index"] == 0
        assert after["current_track"] is not None
