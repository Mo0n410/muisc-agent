from __future__ import annotations

import asyncio
import logging
from unittest.mock import AsyncMock

import pytest

from app.music.mock_provider import MockMusicProvider
from app.music.player import FakePlayer
from app.music.service import STATUS_IDLE, STATUS_PAUSED, STATUS_PLAYING, MusicService
from app.schemas import MusicRequestKind, TrackDTO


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
    assert snap.queue_index == 0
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
    await service.play("s1", index=1)
    prev = await service.previous("s1")
    assert prev.reply.startswith("正在播放")
    snap = await service.snapshot_dto("s1")
    assert snap.queue_index == 0
    nxt = await service.next("s1")
    assert nxt.reply.startswith("正在播放")
    snap = await service.snapshot_dto("s1")
    assert snap.queue_index == 1


@pytest.mark.asyncio
async def test_playback_queue_tracks_successful_starts_and_truncates_future(
    service: MusicService,
) -> None:
    await service.search("s1", "周杰伦", limit=10)
    await service.play("s1", index=0)  # 晴天
    await service.play("s1", index=1)  # 稻香
    await service.search("s1", "陈奕迅", limit=10)
    await service.play("s1", index=0)  # 十年

    timeline = await service.snapshot_dto("s1")
    assert [track.name for track in timeline.queue] == ["晴天", "稻香", "十年"]
    assert timeline.queue_index == 2

    await service.previous("s1")
    await service.search("s1", "林俊杰", limit=10)
    await service.play("s1", index=0)  # 江南, replaces future 十年

    timeline = await service.snapshot_dto("s1")
    assert [track.name for track in timeline.queue] == ["晴天", "稻香", "江南"]
    assert timeline.queue_index == 2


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
async def test_player_state_is_global_across_sessions(service: MusicService) -> None:
    await service.search("s1", "周杰伦", limit=10)
    await service.play("s1", index=0)
    snap1 = await service.snapshot_dto("s1")
    snap2 = await service.snapshot_dto("s2")
    assert snap1.current_track is not None
    assert snap2.current_track is not None
    assert snap2.current_track.id == snap1.current_track.id

    await service.set_volume("s2", 25)
    assert (await service.snapshot_dto("s1")).volume == 25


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


@pytest.mark.asyncio
async def test_curated_recommendation_tracks_verify_urls_and_skip_session_referents() -> None:
    provider = MockMusicProvider(playable_url="http://example/audio.mp3")
    provider.recommendation_candidates = AsyncMock(  # type: ignore[method-assign]
        return_value=[
            TrackDTO(id="1", name="已经听过", artists=["甲"]),
            TrackDTO(id="2", name="新歌", artists=["乙"]),
            TrackDTO(id="3", name="另一首", artists=["丙"]),
        ]
    )
    provider.get_playable_url = AsyncMock(  # type: ignore[method-assign]
        return_value="http://example/audio.mp3"
    )
    service = MusicService(provider=provider, player=FakePlayer())

    tracks = await service.curated_recommendation_tracks(
        "华语",
        limit=2,
        exclude_tracks=[TrackDTO(id="old", name="已经听过", artists=["甲"])],
    )

    assert [track.name for track in tracks] == ["新歌", "另一首"]
    provider.recommendation_candidates.assert_awaited_once_with("华语", limit=12)
    assert all(track.playable_url for track in tracks)


@pytest.mark.asyncio
async def test_single_curated_recommendation_cancels_slower_url_checks() -> None:
    provider = MockMusicProvider(playable_url="")
    slow_started = asyncio.Event()
    slow_cancelled = asyncio.Event()

    async def get_playable_url(track_id: str) -> str | None:
        if track_id == "slow":
            slow_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                slow_cancelled.set()
                raise
        await slow_started.wait()
        return "http://example/audio.mp3"

    provider.recommendation_candidates = AsyncMock(  # type: ignore[method-assign]
        return_value=[
            TrackDTO(id="fast", name="优先候选", artists=["甲"]),
            TrackDTO(id="slow", name="慢候选", artists=["乙"]),
        ]
    )
    provider.get_playable_url = AsyncMock(side_effect=get_playable_url)  # type: ignore[method-assign]
    service = MusicService(provider=provider, player=FakePlayer())

    tracks = await service.curated_recommendation_tracks(None, limit=1)

    assert [track.name for track in tracks] == ["优先候选"]
    assert slow_cancelled.is_set()


@pytest.mark.asyncio
async def test_browse_catalog_returns_only_verified_tracks_without_changing_player_state(
    caplog: pytest.LogCaptureFixture,
) -> None:
    provider = MockMusicProvider(playable_url="")
    provider.recommendation_candidates = AsyncMock(  # type: ignore[method-assign]
        return_value=[
            TrackDTO(id="1", name="可播放", artists=["甲"], playable_url="http://audio/1"),
            TrackDTO(id="2", name="不可播放", artists=["乙"]),
        ]
    )
    service = MusicService(provider=provider, player=FakePlayer())

    with caplog.at_level(logging.INFO, logger="app.music.service"):
        tracks = await service.browse_catalog_playable("轻音乐", limit=10)

    assert [track.name for track in tracks] == ["可播放"]
    assert (await service.snapshot_dto("s1")).status == STATUS_IDLE
    provider.recommendation_candidates.assert_awaited_once_with("轻音乐", limit=40)
    assert "Music provider browse completed: elapsed=" in caplog.text
    assert "Music URL verification completed: operation=catalog_browse elapsed=" in caplog.text
    assert "source=browse metadata_matches=2 playable_candidates=1" in caplog.text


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


# ============================================
# Phase 2 batch 3: strict artist / track matching
# ============================================


def _track(name: str, artists: list[str], url: str = "http://example/audio.mp3", track_id: str | None = None) -> TrackDTO:
    # ``id`` is the unique key used by the queue / dedup logic. The
    # spec exercises catalogues with two distinct tracks that share a
    # title (e.g. two versions of "晴天") — they must have distinct
    # ``id``s so we can disambiguate them in the queue.
    return TrackDTO(
        id=track_id or name,
        name=name,
        artists=artists,
        source="mock",
        playable_url=url,
    )


def _tracks_v1() -> list[TrackDTO]:
    """The catalog used in spec section B (1): three candidates for
    ``"晴天"`` with different artists / metadata.
    """
    return [
        _track("晴天", ["Lucky小爱"], track_id="cover-lucky"),
        _track("晴天（钢琴版）", ["纪钧瀚"], url="", track_id="piano"),
        _track("晴天", ["周杰伦"], track_id="real"),
    ]


class _ScriptedProvider(MockMusicProvider):
    """A ``MockMusicProvider`` subclass whose ``search`` always returns
    a fixed catalog. Used by the strict-match tests so we can assert
    exact ordering / selection without depending on the mock's own
    catalog-filtering logic.
    """

    def __init__(self, catalog: list[TrackDTO], *, playable_url: str) -> None:
        super().__init__(playable_url=playable_url)
        # Hold a reference, not a copy, so tests can append "extra"
        # entries that the artist-validation path will see.
        self._fixed_catalog = catalog
        # ``MockMusicProvider.search`` reads ``self._catalog`` (the
        # parent class's attribute, set in ``MockMusicProvider.__init__``).
        # Mirror the reference so test-side mutations via
        # ``provider._catalog.append`` are visible to both code paths.
        self._catalog = catalog

    async def search(self, query: str, limit: int = 10) -> list[TrackDTO]:
        return [self._attach_url(t) for t in self._fixed_catalog[:limit]]


@pytest.mark.asyncio
async def test_strict_match_picks_only_exact_artist_and_title() -> None:
    provider = _ScriptedProvider(_tracks_v1(), playable_url="http://example/audio.mp3")
    player = FakePlayer()
    service = MusicService(provider=provider, player=player, default_volume=60)

    result = await service.play(
        "s1", query="周杰伦的晴天", artist="周杰伦", track_name="晴天"
    )

    assert "正在播放" in result.reply, result.reply
    assert "晴天" in result.reply
    assert result.playback.current_track is not None
    assert result.playback.current_track.name == "晴天"
    assert "周杰伦" in result.playback.current_track.artists
    # Only the third track was played; the Lucky小爱 and the 纪钧瀚
    # cover were rejected.
    assert len(player.actions) == 1
    played_call = player.actions[0]
    assert played_call[0] == "play"
    assert played_call[1]["url"] == "http://example/audio.mp3"


@pytest.mark.asyncio
async def test_strict_miss_refuses_to_play_when_only_other_artists_match() -> None:
    provider = _ScriptedProvider([
        _track("晴天", ["Lucky小爱"], track_id="cover-lucky"),
        _track("晴天（钢琴版）", ["纪钧瀚"], url="", track_id="piano"),
    ], playable_url="http://example/audio.mp3")
    # The upstream catalogue confirms that "周杰伦" is a real artist
    # (via a different song) — strict mode must therefore fire and
    # refuse the cover.
    provider._catalog.append(
        _track("稻香", ["周杰伦"], track_id="daoxiang")
    )
    player = FakePlayer()
    service = MusicService(provider=provider, player=player, default_volume=60)

    result = await service.play(
        "s1", query="周杰伦的晴天", artist="周杰伦", track_name="晴天"
    )

    assert "没有找到周杰伦演唱的《晴天》" in result.reply
    assert "版权" in result.reply or "暂未收录" in result.reply
    # FakePlayer must not have received a play call.
    assert all(action[0] != "play" for action in player.actions)
    # playback state is unchanged: the session did not flip to playing.
    assert result.playback.status != "playing"
    assert result.playback.current_track is None


@pytest.mark.asyncio
async def test_strict_miss_with_unplayable_but_exact_match_says_unplayable() -> None:
    """``晴天`` by 周杰伦 exists but ``playable_url`` is ``None`` even
    after a fresh ``get_playable_url`` call — the user gets the
    'found but unplayable' message instead of a refusal.
    """
    provider = _ScriptedProvider([_track("晴天", ["周杰伦"], url="", track_id="real")], playable_url="")
    player = FakePlayer()
    service = MusicService(provider=provider, player=player, default_volume=60)

    result = await service.play(
        "s1", query="周杰伦的晴天", artist="周杰伦", track_name="晴天"
    )

    assert "找到了周杰伦演唱的《晴天》" in result.reply
    assert "不可播放" in result.reply
    assert all(action[0] != "play" for action in player.actions)


@pytest.mark.asyncio
async def test_strict_match_rejects_substring_in_track_name_only() -> None:
    """``周杰伦翻唱`` or ``致敬周杰伦`` are NOT a strict title match
    against ``晴天``.
    """
    provider = _ScriptedProvider([
        _track("晴天翻唱", ["周杰伦"]),
        _track("致敬周杰伦", ["群星"]),
    ], playable_url="http://example/audio.mp3")
    player = FakePlayer()
    service = MusicService(provider=provider, player=player, default_volume=60)

    result = await service.play(
        "s1", query="周杰伦的晴天", artist="周杰伦", track_name="晴天"
    )
    assert "没有找到周杰伦演唱的《晴天》" in result.reply
    assert all(action[0] != "play" for action in player.actions)


@pytest.mark.asyncio
async def test_strict_match_rejects_substring_in_artists_field() -> None:
    """The ``artists`` field must be a structured list — only an exact
    match (case-folded, no substring) on the candidate artist
    counts as a real-artist confirmation. Substring / metadata-only
    matches (e.g. ``"原唱: 周杰伦"``) must not enable strict mode.
    """
    provider = _ScriptedProvider([
        # The "artists" list is a group; not the real "周杰伦".
        _track("晴天", ["群星"], track_id="group-cover"),
    ], playable_url="http://example/audio.mp3")
    # The artist-verification search returns the same catalogue, so
    # the only artist entries available are "群星" — not "周杰伦".
    player = FakePlayer()
    service = MusicService(provider=provider, player=player, default_volume=60)

    result = await service.play(
        "s1", query="周杰伦的晴天", artist="周杰伦", track_name="晴天"
    )
    # The artist candidate "周杰伦" is not a real artist in the upstream
    # catalogue. With no exact title or artist match, the service must not
    # turn the unrelated first hit into an automatic playback.
    assert "没有找到周杰伦演唱的《晴天》" not in result.reply
    assert result.playback.status == "idle"
    assert all(action[0] != "play" for action in player.actions)

    # Now add a real "周杰伦" track under a different song so the
    # artist-verification search *does* return a "周杰伦" hit. Strict
    # mode fires and the missing 晴天 cover is correctly refused.
    provider._catalog.append(
        _track("稻香", ["周杰伦"], track_id="real")
    )
    result = await service.play(
        "s1", query="周杰伦的晴天", artist="周杰伦", track_name="晴天"
    )
    print(f"DEBUG 2nd call reply: {result.reply!r}")
    assert "没有找到周杰伦演唱的《晴天》" in result.reply
    assert all(action[0] != "play" for action in player.actions)


@pytest.mark.asyncio
async def test_non_strict_play_uses_an_exact_title_match() -> None:
    """Title-only playback may choose an exact title without artist context."""
    provider = _ScriptedProvider([
        _track("晴天", ["Lucky小爱"]),
        _track("晴天", ["周杰伦"]),
    ], playable_url="http://example/audio.mp3")
    player = FakePlayer()
    service = MusicService(provider=provider, player=player, default_volume=60)

    result = await service.play("s1", query="晴天")
    # Both entries are exact title matches, so the provider ordering remains
    # a valid version-selection tie-breaker without accepting an unrelated
    # search result.
    assert result.playback.current_track is not None
    assert "Lucky小爱" in result.playback.current_track.artists


@pytest.mark.asyncio
async def test_artist_only_play_skips_unrelated_first_result() -> None:
    provider = _ScriptedProvider(
        [
            _track("奢侈品", ["BOBBYNOPEACE"], track_id="unrelated"),
            _track("晴天", ["周杰伦"], track_id="jay"),
        ],
        playable_url="http://example/audio.mp3",
    )
    player = FakePlayer()
    service = MusicService(provider=provider, player=player, default_volume=60)

    result = await service.play("s1", query="周杰伦")

    assert result.playback.current_track is not None
    assert result.playback.current_track.id == "jay"
    assert [action[0] for action in player.actions] == ["play"]


@pytest.mark.asyncio
async def test_generic_artist_play_uses_exact_artist_after_no_title_match() -> None:
    provider = _ScriptedProvider(
        [
            _track("奢侈品", ["BOBBYNOPEACE"], track_id="unrelated"),
            _track("晴天", ["周杰伦"], track_id="jay"),
        ],
        playable_url="http://example/audio.mp3",
    )
    player = FakePlayer()
    service = MusicService(provider=provider, player=player, default_volume=60)

    result = await service.play(
        "s1", query="周杰伦", request_kind=MusicRequestKind.ARTIST_PLAY
    )

    assert result.playback.current_track is not None
    assert result.playback.current_track.id == "jay"
    assert [action[0] for action in player.actions] == ["play"]


@pytest.mark.asyncio
async def test_generic_artist_play_refuses_unrelated_results() -> None:
    provider = _ScriptedProvider(
        [_track("奢侈品", ["BOBBYNOPEACE"], track_id="unrelated")],
        playable_url="http://example/audio.mp3",
    )
    service = MusicService(provider=provider, player=FakePlayer(), default_volume=60)

    result = await service.play(
        "s1", query="周杰伦", request_kind=MusicRequestKind.ARTIST_PLAY
    )

    assert result.reply == "没有找到周杰伦的可播放歌曲。"
    assert result.playback.status == STATUS_IDLE


@pytest.mark.asyncio
async def test_artist_play_excluding_current_uses_a_different_exact_artist_track() -> None:
    provider = _ScriptedProvider(
        [
            _track("晴天", ["周杰伦"], track_id="jay-1"),
            _track("稻香", ["周杰伦"], track_id="jay-2"),
        ],
        playable_url="http://example/audio.mp3",
    )
    player = FakePlayer()
    service = MusicService(provider=provider, player=player, default_volume=60)

    first = await service.play(
        "s1", query="周杰伦", request_kind=MusicRequestKind.ARTIST_PLAY
    )
    changed = await service.play(
        "s1",
        query="周杰伦",
        request_kind=MusicRequestKind.ARTIST_PLAY,
        exclude_current=True,
    )

    assert first.playback.current_track is not None
    assert changed.playback.current_track is not None
    assert changed.playback.current_track.id == "jay-2"
    assert [action[0] for action in player.actions] == ["play", "play"]


@pytest.mark.asyncio
async def test_artist_play_excluding_only_current_track_keeps_player_unchanged() -> None:
    provider = _ScriptedProvider(
        [_track("晴天", ["周杰伦"], track_id="jay-1")],
        playable_url="http://example/audio.mp3",
    )
    player = FakePlayer()
    service = MusicService(provider=provider, player=player, default_volume=60)
    await service.play("s1", query="周杰伦", request_kind=MusicRequestKind.ARTIST_PLAY)

    result = await service.play(
        "s1",
        query="周杰伦",
        request_kind=MusicRequestKind.ARTIST_PLAY,
        exclude_current=True,
    )

    assert result.reply == "没有找到周杰伦的其他可播放歌曲。"
    assert result.playback.current_track is not None
    assert result.playback.current_track.id == "jay-1"
    assert [action[0] for action in player.actions] == ["play"]


@pytest.mark.asyncio
async def test_unmatched_query_never_plays_the_raw_first_search_result() -> None:
    provider = _ScriptedProvider(
        [_track("奢侈品", ["BOBBYNOPEACE"], track_id="unrelated")],
        playable_url="http://example/audio.mp3",
    )
    player = FakePlayer()
    service = MusicService(provider=provider, player=player, default_volume=60)

    result = await service.play("s1", query="他的我想念")

    assert "没有找到可播放" in result.reply
    assert result.playback.status == "idle"
    assert player.actions == []


@pytest.mark.asyncio
async def test_strict_match_with_only_strict_candidates_updates_search_results() -> None:
    """When a strict match exists, ``state.search_results`` is set to
    the upstream list so subsequent ``播放第二首`` references work.
    """
    provider = _ScriptedProvider(_tracks_v1(), playable_url="http://example/audio.mp3")
    player = FakePlayer()
    service = MusicService(provider=provider, player=player, default_volume=60)

    await service.play(
        "s1", query="周杰伦的晴天", artist="周杰伦", track_name="晴天"
    )

    # Inspect the single global player's persisted search results. Strict mode
    # rebuilds the queue with the strict match first, so the catalog
    # is preserved but the matched track now leads.
    stored = service._state  # type: ignore[attr-defined]
    assert len(stored.search_results) == 3
    assert [t.artists[0] for t in stored.search_results] == [
        "周杰伦", "Lucky小爱", "纪钧瀚",
    ]


# ============================================================
# Phase 2 batch 4: result-driven disambiguation (no scene blacklist)
# ============================================================


@pytest.mark.asyncio
async def test_full_query_name_match_wins_over_artist_split() -> None:
    """Spec C: ``夏天的风`` is shaped like ``<artist> 的 <track>``
    but is actually a real track name. The service must play it as a
    full song title and not enter strict mode.
    """
    for text, expected_name in [
        ("夏天的风", "夏天的风"),
        ("爱的代价", "爱的代价"),
        ("秋天的童话", "秋天的童话"),
        ("风中的承诺", "风中的承诺"),
    ]:
        provider = _ScriptedProvider([
            _track(text, ["温岚"], track_id=f"t-{text}"),
        ], playable_url="http://example/audio.mp3")
        player = FakePlayer()
        service = MusicService(provider=provider, player=player, default_volume=60)

        result = await service.play(
            "s1", query=text, artist="夏天", track_name="风"
        )
        # The service played the matched track, NOT a cover.
        assert result.playback.status == "playing", result.reply
        assert result.playback.current_track is not None
        assert result.playback.current_track.name == expected_name, (
            result.playback.current_track.name
        )
        # No strict-miss refusal — the full query was treated as a
        # song title.
        assert "没有找到" not in result.reply


@pytest.mark.asyncio
async def test_scene_descriptions_fall_back_to_first_hit() -> None:
    """Spec D: when the candidate artist is not a real artist in the
    upstream catalogue, the service falls back to the non-strict
    "first hit" path and does NOT refuse to play anything.
    """
    for text, expected_artist, expected_track in [
        ("适合睡觉的白噪音", "适合睡觉", "白噪音"),
        ("适合学习的钢琴曲", "适合学习", "钢琴曲"),
        ("工作时听的轻音乐", "工作时听", "轻音乐"),
    ]:
        provider = _ScriptedProvider([
            _track(text, ["环境音乐合集"], track_id=f"t-{text}"),
        ], playable_url="http://example/audio.mp3")
        player = FakePlayer()
        service = MusicService(provider=provider, player=player, default_volume=60)

        result = await service.play(
            "s1", query=text, artist=expected_artist, track_name=expected_track
        )
        # Non-strict fallback plays the first hit.
        assert result.playback.status == "playing", result.reply
        # No strict-miss refusal — the user gets something to listen to.
        assert "没有找到" not in result.reply


@pytest.mark.asyncio
async def test_real_artist_surfaces_via_extra_search() -> None:
    """Spec A continued: when the original full-query search did not
    return a "周杰伦" track, a single extra search for just the
    artist confirms whether the candidate is real, and strict mode
    is enabled only on confirmation.
    """
    provider = _ScriptedProvider([
        _track("晴天", ["Lucky小爱"], track_id="cover-lucky"),
        _track("晴天（钢琴版）", ["纪钧瀚"], track_id="piano-cover", url=""),
    ], playable_url="http://example/audio.mp3")
    # The artist-verification search returns a real "周杰伦" track
    # in a different song, enabling strict mode.
    provider._catalog.append(
        _track("稻香", ["周杰伦"], track_id="daoxiang")
    )
    player = FakePlayer()
    service = MusicService(provider=provider, player=player, default_volume=60)

    result = await service.play(
        "s1", query="周杰伦的晴天", artist="周杰伦", track_name="晴天"
    )
    assert "没有找到周杰伦演唱的《晴天》" in result.reply
    assert "版权" in result.reply or "暂未收录" in result.reply
    assert all(action[0] != "play" for action in player.actions)
    assert result.playback.status != "playing"


@pytest.mark.asyncio
async def test_strict_match_finds_real_artist_in_query_results() -> None:
    """Spec B: when the candidate artist IS in the upstream query
    results and the matching track is present, strict mode picks
    exactly that track and plays it.
    """
    provider = _ScriptedProvider([
        _track("晴天", ["Lucky小爱"], track_id="cover-lucky"),
        _track("晴天", ["周杰伦"], track_id="real"),
    ], playable_url="http://example/audio.mp3")
    player = FakePlayer()
    service = MusicService(provider=provider, player=player, default_volume=60)

    result = await service.play(
        "s1", query="周杰伦的晴天", artist="周杰伦", track_name="晴天"
    )
    assert result.playback.status == "playing"
    assert result.playback.current_track is not None
    # Only the 周杰伦 version is played; the Lucky小爱 cover is
    # never touched.
    assert result.playback.current_track.artists == ["周杰伦"]
    # The Lucky小爱 cover must not be in the played list — the
    # first (and only) play action is for the real one.
    play_actions = [a for a in player.actions if a[0] == "play"]
    assert len(play_actions) == 1


# ============================================================
# Phase 2 batch 5: artist validation is three-valued
# ============================================================


@pytest.mark.asyncio
async def test_artist_validation_unavailable_does_not_play() -> None:
    """If the provider raises during the artist-verification search,
    the service MUST refuse to play (even a *first hit*) — we cannot
    confirm whether the first hit is a real version of the requested
    song, and a transient hiccup must not silently surface a cover.
    """

    class _ExplodingProvider(_ScriptedProvider):
        async def search(self, query, limit=10):  # noqa: ANN001
            if query == "周杰伦":
                raise RuntimeError("music service down")
            return await super().search(query, limit=limit)

    provider = _ExplodingProvider([
        _track("晴天", ["Lucky小爱"], track_id="cover-lucky"),
    ], playable_url="http://example/audio.mp3")
    player = FakePlayer()
    service = MusicService(provider=provider, player=player, default_volume=60)

    result = await service.play(
        "s1", query="周杰伦的晴天", artist="周杰伦", track_name="晴天"
    )
    assert "音乐服务暂时不可用" in result.reply
    assert "无法确认指定歌手版本" in result.reply
    # No playback was issued. The Lucky小爱 cover is never played.
    assert all(action[0] != "play" for action in player.actions)
    assert result.playback.status != "playing"
    assert result.playback.current_track is None


@pytest.mark.asyncio
async def test_artist_validation_unavailable_preserves_running_track() -> None:
    """When the provider times out while the user is already
    listening to a song, the failure must not flip to a different
    singer's cover. The currently-playing track stays.
    """
    class _ExplodingOnArtistProvider(_ScriptedProvider):
        async def search(self, query, limit=10):  # noqa: ANN001
            if query == "适合睡觉":
                raise RuntimeError("music service down")
            return await super().search(query, limit=limit)

    provider = _ExplodingOnArtistProvider([
        _track("白噪音", ["环境音乐合集"], track_id="noise"),
    ], playable_url="http://example/audio.mp3")
    player = FakePlayer()
    service = MusicService(provider=provider, player=player, default_volume=60)

    # Start by playing the first hit (non-strict path, no artist
    # candidate yet).
    first = await service.play("s1", query="白噪音")
    assert first.playback.status == "playing"
    assert first.playback.current_track is not None
    initial_track_id = first.playback.current_track.id
    initial_actions = len(player.actions)

    # Now the user asks for ``适合睡觉的白噪音``. The candidate
    # ``适合睡觉`` is invalid (no upstream entry), so the service
    # would normally fall back to the first hit — but the artist-
    # verification search must throw first, so the fallback must be
    # SUPPRESSED. The currently playing track stays.
    result = await service.play(
        "s1", query="适合睡觉的白噪音", artist="适合睡觉",
        track_name="白噪音",
    )
    assert "音乐服务暂时不可用" in result.reply
    # No NEW play action was issued.
    assert len(player.actions) == initial_actions
    # The currently playing track is unchanged.
    assert result.playback.current_track is not None
    assert result.playback.current_track.id == initial_track_id
    assert result.playback.status == "playing"


@pytest.mark.asyncio
async def test_exact_match_skips_extra_artist_search() -> None:
    """When the full-query results already contain a track whose
    ``artists`` field exactly matches the candidate, we MUST NOT
    issue the extra artist-verification round-trip.
    """

    class _CountingProvider(_ScriptedProvider):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.search_calls: list[str] = []

        async def search(self, query, limit=10):  # noqa: ANN001
            self.search_calls.append(query)
            return await super().search(query, limit=limit)

    provider = _CountingProvider([
        _track("晴天", ["周杰伦"], track_id="real"),
    ], playable_url="http://example/audio.mp3")
    player = FakePlayer()
    service = MusicService(provider=provider, player=player, default_volume=60)

    result = await service.play(
        "s1", query="周杰伦的晴天", artist="周杰伦", track_name="晴天"
    )
    assert result.playback.status == "playing"
    # Only the full-query search ran; the extra artist round-trip
    # was skipped because the artist was already confirmed in the
    # query results.
    assert provider.search_calls == ["周杰伦的晴天"]


@pytest.mark.asyncio
async def test_group_artist_uses_exact_match_rules() -> None:
    """Per the current exact-match rules, ``artists=["群星"]`` IS a
    valid match for ``artist="群星"`` (exact case-folded equality).
    We do not pretend otherwise in tests or comments.
    """
    provider = _ScriptedProvider([
        _track("秋天的童话", ["群星"], track_id="t1"),
    ], playable_url="http://example/audio.mp3")
    player = FakePlayer()
    service = MusicService(provider=provider, player=player, default_volume=60)

    # The Router never splits ``秋天的童话`` into artist+track — the
    # generic track-name stop-word list doesn't include it and the
    # artist candidate "秋天" is shorter than the 2-character minimum.
    # The service thus falls back to the non-strict "first hit" path.
    result = await service.play("s1", query="秋天的童话")
    assert result.playback.status == "playing"
    assert result.playback.current_track is not None
    # The single hit in the catalogue is played.
    assert result.playback.current_track.name == "秋天的童话"
    assert result.playback.current_track.artists == ["群星"]


# ============================================================
# Phase 2 batch 6: full-query title can no longer bypass a
# validated artist constraint.
# ============================================================


@pytest.mark.asyncio
async def test_full_query_title_cannot_bypass_valid_artist_constraint() -> None:
    """Spec probe 1: ``播放周杰伦的晴天`` where the upstream catalogue
    contains a Lucky小爱 cover under the *exact same title* must NOT
    play that cover. The strict artist is VALID, so the full-query
    title match is bypassed and the strict match fails.
    """

    class _CountingProvider(_ScriptedProvider):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.search_calls: list[str] = []

        async def search(self, query, limit=10):  # noqa: ANN001
            self.search_calls.append(query)
            return await super().search(query, limit=limit)

    provider = _CountingProvider([
        _track("周杰伦的晴天", ["Lucky小爱"], track_id="cover-lucky"),
        _track("稻香", ["周杰伦"], track_id="daoxiang"),
    ], playable_url="http://example/audio.mp3")
    player = FakePlayer()
    service = MusicService(provider=provider, player=player, default_volume=60)

    result = await service.play(
        "s1", query="周杰伦的晴天", artist="周杰伦", track_name="晴天"
    )
    assert "没有找到周杰伦演唱的《晴天》" in result.reply
    assert "版权" in result.reply or "暂未收录" in result.reply
    # No playback was issued.
    assert all(action[0] != "play" for action in player.actions)
    # current_track is not set; status is not "playing".
    assert result.playback.current_track is None
    assert result.playback.status != "playing"
    # The artist candidate "周杰伦" was already confirmed by the
    # full-query result (it appears in the "稻香" track's ``artists``),
    # so the service did NOT need to issue a second round-trip.
    assert provider.search_calls == ["周杰伦的晴天"]


@pytest.mark.asyncio
async def test_invalid_artist_candidate_allows_full_title_fallback() -> None:
    """Spec probe 2: when the router's artist candidate is rejected
    by the catalogue (INVALID), the full query may still be played
    as a song title. "秋天的童话" / "夏天的风" / "风中的承诺" /
    "夜空的寂静" / "爱的代价" all rely on this path.
    """
    for full_title in [
        "秋天的童话",
        "夏天的风",
        "风中的承诺",
        "夜空的寂静",
        "爱的代价",
    ]:
        provider = _ScriptedProvider([
            _track(full_title, ["张杰"], track_id=f"t-{full_title}"),
        ], playable_url="http://example/audio.mp3")
        player = FakePlayer()
        service = MusicService(provider=provider, player=player, default_volume=60)

        # The Router's artist candidate is short / generic; here we
        # pass a candidate that the catalogue will INVALID. The
        # service should treat the full query as the song title.
        result = await service.play(
            "s1", query=full_title, artist="秋天",
            track_name="童话" if full_title == "秋天的童话"
            else full_title.split("的")[-1] if "的" in full_title
            else "风",
        )
        assert result.playback.status == "playing", (
            f"FAILED for {full_title}: {result.reply}"
        )
        assert result.playback.current_track is not None
        assert result.playback.current_track.name == full_title


@pytest.mark.asyncio
async def test_valid_artist_selects_strict_track_over_full_query_title() -> None:
    """Spec probe 4: when the upstream query results already include a
    track whose ``artists`` exactly matches the candidate, the full-
    query title match (``周杰伦的晴天`` → Lucky小爱 cover) must NOT
    be selected. The strict path picks the real ``晴天 - 周杰伦``
    track only.
    """
    provider = _ScriptedProvider([
        _track("周杰伦的晴天", ["Lucky小爱"], track_id="cover-lucky"),
        _track("晴天", ["周杰伦"], track_id="real"),
    ], playable_url="http://example/audio.mp3")
    player = FakePlayer()
    service = MusicService(provider=provider, player=player, default_volume=60)

    result = await service.play(
        "s1", query="周杰伦的晴天", artist="周杰伦", track_name="晴天"
    )
    # Only the real one plays; the Lucky小爱 cover must be rejected.
    assert result.playback.status == "playing"
    assert result.playback.current_track is not None
    assert result.playback.current_track.artists == ["周杰伦"]
    play_actions = [a for a in player.actions if a[0] == "play"]
    assert len(play_actions) == 1


@pytest.mark.asyncio
async def test_artist_unavailable_does_not_use_full_title_fallback() -> None:
    """Spec probe 3: when the artist-verification search throws, the
    full-query title match must NOT be used as a fallback. We
    surface the unavailability to the user instead.
    """

    class _ExplodingProvider(_ScriptedProvider):
        async def search(self, query, limit=10):  # noqa: ANN001
            if query == "周杰伦":
                raise RuntimeError("music service down")
            return await super().search(query, limit=limit)

    provider = _ExplodingProvider([
        # Full-query result that has a Lucky小爱 cover under the
        # exact title; a non-strict fallback would happily play it.
        _track("周杰伦的晴天", ["Lucky小爱"], track_id="cover-lucky"),
    ], playable_url="http://example/audio.mp3")
    player = FakePlayer()
    service = MusicService(provider=provider, player=player, default_volume=60)

    result = await service.play(
        "s1", query="周杰伦的晴天", artist="周杰伦", track_name="晴天"
    )
    # The unavailability reply is used; the cover is NOT played.
    assert "音乐服务暂时不可用" in result.reply
    assert all(action[0] != "play" for action in player.actions)
    assert result.playback.status != "playing"
    assert result.playback.current_track is None


@pytest.mark.asyncio
async def test_query_results_with_exact_artist_skip_catalogue_validation() -> None:
    """Spec probe 5: when the full-query results already contain a
    track whose ``artists`` exactly matches the candidate artist, the
    service does NOT issue a second ``provider.search`` for just the
    artist. We verify this with a counting provider.
    """

    class _CountingProvider(_ScriptedProvider):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.search_calls: list[str] = []

        async def search(self, query, limit=10):  # noqa: ANN001
            self.search_calls.append(query)
            return await super().search(query, limit=limit)

    provider = _CountingProvider([
        _track("晴天", ["周杰伦"], track_id="real"),
    ], playable_url="http://example/audio.mp3")
    player = FakePlayer()
    service = MusicService(provider=provider, player=player, default_volume=60)

    result = await service.play(
        "s1", query="周杰伦的晴天", artist="周杰伦", track_name="晴天"
    )
    assert result.playback.status == "playing"
    # Only the full-query round-trip happened.
    assert provider.search_calls == ["周杰伦的晴天"]


@pytest.mark.asyncio
async def test_search_index_play_passes_the_selected_track_url_to_player() -> None:
    """Different numbered search results must reach the player as different URLs."""

    class DistinctUrlProvider(MockMusicProvider):
        def _attach_url(self, track: TrackDTO) -> TrackDTO:
            return track.model_copy(
                update={"playable_url": f"http://example/audio/{track.id}.mp3"}
            )

        async def get_playable_url(self, track_id: str) -> str | None:
            if any(track.id == track_id for track in self._catalog):
                return f"http://example/audio/{track_id}.mp3"
            return None

    provider = DistinctUrlProvider()
    provider._catalog.append(
        TrackDTO(
            id="mock-5",
            name="夜曲",
            artists=["周杰伦"],
            album="十一月的萧邦",
            source="mock",
        )
    )
    player = FakePlayer()
    service = MusicService(provider=provider, player=player, default_volume=60)

    await service.search("s1", "周杰伦", limit=10)
    await service.play("s1", index=0)
    await service.play("s1", index=1)
    await service.play("s1", index=2)

    play_urls = [payload["url"] for action, payload in player.actions if action == "play"]
    assert play_urls == [
        "http://example/audio/mock-1.mp3",
        "http://example/audio/mock-2.mp3",
        "http://example/audio/mock-5.mp3",
    ]

@pytest.mark.asyncio
async def test_voice_reply_temporarily_pauses_then_resumes_started_track(
    service: MusicService,
) -> None:
    """Voice acknowledgement coordination is internal: it pauses/resumes the
    player without returning a user-visible pause response or losing state.
    """
    await service.search("s1", "周杰伦", limit=10)
    await service.play("s1", index=0)

    assert await service.pause_for_voice_reply("s1") is True
    paused = await service.snapshot_dto("s1")
    assert paused.status == STATUS_PAUSED

    assert await service.resume_after_voice_reply("s1") is True
    resumed = await service.snapshot_dto("s1")
    assert resumed.status == STATUS_PLAYING

    player = service._player  # noqa: SLF001 - assert low-level sequence
    assert [name for name, _payload in player.actions[-2:]] == ["pause", "resume"]


@pytest.mark.asyncio
async def test_voice_reply_resume_does_not_restart_a_superseded_track(
    service: MusicService,
) -> None:
    """A later user action must win over a stale voice-owned resume."""
    await service.search("s1", "周杰伦", limit=10)
    await service.play("s1", index=0)
    assert await service.pause_for_voice_reply("s1") is True

    # Simulate a new track being started before the old reply finishes.
    await service.play("s1", index=1)
    assert await service.resume_after_voice_reply("s1") is False

    player = service._player  # noqa: SLF001
    assert [name for name, _payload in player.actions][-1] == "play"
