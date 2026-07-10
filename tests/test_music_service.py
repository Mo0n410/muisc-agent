from __future__ import annotations

import pytest

from app.music.mock_provider import MockMusicProvider
from app.music.player import FakePlayer
from app.music.service import STATUS_IDLE, STATUS_PAUSED, STATUS_PLAYING, MusicService


@pytest.fixture
def service() -> MusicService:
    provider = MockMusicProvider(playable_url="http://example/audio.mp3")
    player = FakePlayer()
    return MusicService(provider=provider, player=player, default_volume=60)


@pytest.mark.asyncio
async def test_search_saves_results_to_session(service: MusicService) -> None:
    result = await service.search("s1", "周杰伦", limit=10)
    assert any("周杰伦" in t.artists[0] for t in result.tracks)
    snap = await service.snapshot_dto("s1")
    assert len(snap.queue) == 0  # search does not auto-enqueue
    assert result.reply.startswith("找到以下歌曲")


@pytest.mark.asyncio
async def test_play_index_from_results(service: MusicService) -> None:
    await service.search("s1", "周杰伦", limit=10)
    result = await service.play("s1", index=1)  # second track
    assert result.reply.startswith("正在播放")
    assert "稻香" in result.reply
    snap = await service.snapshot_dto("s1")
    assert snap.queue_index == 1
    assert snap.status == STATUS_PLAYING


@pytest.mark.asyncio
async def test_play_index_out_of_range(service: MusicService) -> None:
    await service.search("s1", "周杰伦", limit=10)
    result = await service.play("s1", index=99)
    assert "当前搜索结果只有" in result.reply
    snap = await service.snapshot_dto("s1")
    assert snap.status != STATUS_PLAYING


@pytest.mark.asyncio
async def test_play_without_search_asks_for_input(service: MusicService) -> None:
    result = await service.play("s2")
    assert "请先告诉我" in result.reply


@pytest.mark.asyncio
async def test_play_by_name_uses_recent_results(service: MusicService) -> None:
    await service.search("s1", "周杰伦", limit=10)
    result = await service.play("s1", query="稻香")
    assert "稻香" in result.reply
    snap = await service.snapshot_dto("s1")
    assert snap.current_track is not None
    assert snap.current_track.name == "稻香"


@pytest.mark.asyncio
async def test_play_by_name_triggers_new_search_when_not_in_results(
    service: MusicService,
) -> None:
    # Search something unrelated first.
    await service.search("s1", "陈奕迅", limit=10)
    result = await service.play("s1", query="江南")
    assert "江南" in result.reply
    snap = await service.snapshot_dto("s1")
    assert snap.current_track is not None
    assert snap.current_track.name == "江南"


@pytest.mark.asyncio
async def test_next_and_previous(service: MusicService) -> None:
    await service.search("s1", "周杰伦", limit=10)
    await service.play("s1", index=0)
    nxt = await service.next("s1")
    assert nxt.reply.startswith("正在播放")
    snap = await service.snapshot_dto("s1")
    assert snap.queue_index == 1
    prev = await service.previous("s1")
    assert prev.reply.startswith("正在播放")
    snap = await service.snapshot_dto("s1")
    assert snap.queue_index == 0


@pytest.mark.asyncio
async def test_next_at_last_track_reports_boundary(service: MusicService) -> None:
    await service.search("s1", "周杰伦", limit=10)
    await service.play("s1", index=1)  # second of two
    result = await service.next("s1")
    assert "已经是最后一首" in result.reply


@pytest.mark.asyncio
async def test_pause_and_resume(service: MusicService) -> None:
    await service.search("s1", "周杰伦", limit=10)
    await service.play("s1", index=0)
    paused = await service.pause("s1")
    assert "已暂停" in paused.reply
    snap = await service.snapshot_dto("s1")
    assert snap.status == STATUS_PAUSED
    resumed = await service.resume("s1")
    assert "已继续播放" in resumed.reply
    snap = await service.snapshot_dto("s1")
    assert snap.status == STATUS_PLAYING


@pytest.mark.asyncio
async def test_set_volume(service: MusicService) -> None:
    await service.search("s1", "周杰伦", limit=10)
    await service.play("s1", index=0)
    result = await service.set_volume("s1", 25)
    assert "音量已设置为 25" in result.reply
    snap = await service.snapshot_dto("s1")
    assert snap.volume == 25


@pytest.mark.asyncio
async def test_sessions_are_isolated(service: MusicService) -> None:
    await service.search("s1", "周杰伦", limit=10)
    await service.play("s1", index=0)
    snap1 = await service.snapshot_dto("s1")
    snap2 = await service.snapshot_dto("s2")
    assert snap1.current_track is not None
    assert snap2.current_track is None


@pytest.mark.asyncio
async def test_now_playing_reports_current_track(service: MusicService) -> None:
    await service.search("s1", "周杰伦", limit=10)
    await service.play("s1", index=0)
    result = await service.now_playing("s1")
    assert "正在播放" in result.reply


@pytest.mark.asyncio
async def test_show_queue_lists_tracks(service: MusicService) -> None:
    await service.search("s1", "周杰伦", limit=10)
    await service.play("s1", index=0)
    result = await service.show_queue("s1")
    assert "当前播放队列" in result.reply
    assert "晴天" in result.reply


@pytest.mark.asyncio
async def test_playable_url_missing_returns_friendly_message() -> None:
    provider = MockMusicProvider(playable_url="")
    player = FakePlayer()
    svc = MusicService(provider=provider, player=player)
    await svc.search("s1", "周杰伦", limit=10)
    result = await svc.play("s1", index=0)
    assert "不可播放" in result.reply
    snap = await svc.snapshot_dto("s1")
    assert snap.status != STATUS_PLAYING


# ----------------------------------------------------- now_playing paused vs idle


@pytest.mark.asyncio
async def test_now_playing_when_paused_reports_current_track() -> None:
    """When the runtime status is paused we must still tell the user which
    track is currently selected; we do NOT say "no song playing".
    """
    provider = MockMusicProvider(playable_url="http://example/audio.mp3")
    player = FakePlayer()
    service = MusicService(provider=provider, player=player, default_volume=60)
    await service.search("s1", "周杰伦", limit=10)
    await service.play("s1", index=0)
    await service.pause("s1")

    snap = await service.snapshot_dto("s1")
    assert snap.status == STATUS_PAUSED

    result = await service.now_playing("s1")
    assert "晴天" in result.reply
    assert "已暂停" in result.reply
    # queue / queue_index are preserved.
    assert result.playback.current_track is not None
    assert result.playback.current_track.name == "晴天"
    assert result.playback.queue_index == 0


@pytest.mark.asyncio
async def test_now_playing_when_idle_says_no_song() -> None:
    provider = MockMusicProvider(playable_url="http://example/audio.mp3")
    player = FakePlayer()
    service = MusicService(provider=provider, player=player, default_volume=60)
    await service.search("s1", "周杰伦", limit=10)
    await service.play("s1", index=0)
    # Simulate the underlying player finishing the track on its own.
    player.simulate_track_finished = True

    result = await service.now_playing("s1")
    assert "当前没有正在播放的歌曲" in result.reply
    assert result.playback.status == STATUS_IDLE
    # queue / current_track are still preserved.
    assert result.playback.current_track is not None
    assert result.playback.queue_index == 0
