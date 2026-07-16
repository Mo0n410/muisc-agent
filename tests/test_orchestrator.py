from __future__ import annotations

import logging
from unittest.mock import AsyncMock

import pytest

from app.db import Database
from app.intent_router import IntentRouter
from app.llm.base import LLMError, MusicToolCall, MusicToolResponse
from app.llm.fake import FakeChatLLM
from app.music.mock_provider import MockMusicProvider
from app.music.player import FakePlayer
from app.music.service import MusicService
from app.orchestrator import Orchestrator
from app.repositories.conversation_repository import ConversationRepository
from app.repositories.playback_history_repository import PlaybackHistoryRepository
from app.repositories.preference_repository import PreferenceRepository
from app.repositories.session_summary_repository import SessionSummaryRepository
from app.schemas import IntentType, TrackDTO


def _build_orchestrator(
    db: Database,
    *,
    llm: FakeChatLLM | None = None,
    player: FakePlayer | None = None,
) -> tuple[Orchestrator, FakePlayer, FakeChatLLM]:
    fake_llm = llm or FakeChatLLM()
    fake_player = player or FakePlayer()
    provider = MockMusicProvider(playable_url="http://example/audio.mp3")
    service = MusicService(provider=provider, player=fake_player, default_volume=60)
    orch = Orchestrator(
        router=IntentRouter(),
        music_service=service,
        conversation_repo=ConversationRepository(db),
        preference_repo=PreferenceRepository(db),
        playback_history_repo=PlaybackHistoryRepository(db),
        session_summary_repo=SessionSummaryRepository(db),
        llm=fake_llm,
        max_context_messages=12,
    )
    return orch, fake_player, fake_llm


@pytest.fixture
def orch_pair(temp_db_path: Path):
    db = Database(temp_db_path)
    db.initialize()
    return _build_orchestrator(db)


# Local import to avoid collection-time confusion with Path type aliasing.
from pathlib import Path  # noqa: E402


class ToolCallingLLM(FakeChatLLM):
    """Test double that returns a finite sequence of model tool requests."""

    def __init__(self, calls: list[MusicToolCall]) -> None:
        super().__init__()
        self.tool_calls = list(calls)
        self.tool_requests: list[dict[str, object]] = []

    async def music_tool_call(self, user_text, history, preferences, playback):
        self.tool_requests.append(
            {
                "user_text": user_text,
                "history": list(history),
                "preferences": list(preferences),
                "playback": dict(playback),
            }
        )
        return MusicToolResponse(tool_call=self.tool_calls.pop(0))


@pytest.mark.asyncio
async def test_complex_volume_phrase_uses_a_validated_tool_call(temp_db_path: Path) -> None:
    db = Database(temp_db_path)
    db.initialize()
    llm = ToolCallingLLM(
        [MusicToolCall(name="adjust_volume", arguments={"direction": "down"})]
    )
    orch, player, _ = _build_orchestrator(db, llm=llm)

    response = await orch.handle("u1", "s1", "把声音调到刚好能听见")

    assert response.intent.type == IntentType.SET_VOLUME
    assert response.playback.volume == 45
    assert response.reply == "音量已设置为 45。"
    assert player.actions == [("set_volume", {"volume": 45})]
    assert llm.tool_requests[0]["playback"] == {
        "status": "idle",
        "volume": 60,
        "current_track": None,
        "active_request_scope": None,
    }


@pytest.mark.asyncio
async def test_complex_recommendation_searches_catalog_then_plays_selected_track(
    temp_db_path: Path,
) -> None:
    db = Database(temp_db_path)
    db.initialize()
    llm = ToolCallingLLM(
        [
            MusicToolCall(
                name="browse_catalog", arguments={"category": "轻音乐"}
            ),
            MusicToolCall(
                name="select_catalog_tracks",
                arguments={"refs": ["catalog-1", "catalog-2", "catalog-3"]},
            ),
        ]
    )
    orch, player, _ = _build_orchestrator(db, llm=llm)
    provider = orch._music._provider  # type: ignore[attr-defined]
    provider.recommendation_candidates = AsyncMock(  # type: ignore[method-assign]
        return_value=list(provider._catalog)
    )

    response = await orch.handle("u1", "s1", "给我推荐一首慢节奏，安静点的歌")

    assert response.intent.type == IntentType.PLAY
    assert response.playback.current_track is not None
    assert response.playback.current_track.name == "晴天"
    assert response.reply.startswith("正在播放：晴天")
    assert [action[0] for action in player.actions] == ["play"]
    assert len(llm.tool_requests) == 2
    assert "catalog-1" in str(llm.tool_requests[-1]["user_text"])
    assert "http://" not in str(llm.tool_requests[-1]["user_text"])


@pytest.mark.asyncio
async def test_catalog_selection_rejects_fabricated_or_duplicate_refs(
    temp_db_path: Path,
) -> None:
    db = Database(temp_db_path)
    db.initialize()
    llm = ToolCallingLLM(
        [
            MusicToolCall(name="browse_catalog", arguments={"category": "轻音乐"}),
            MusicToolCall(name="browse_catalog", arguments={"category": "轻音乐"}),
            MusicToolCall(
                name="select_catalog_tracks",
                arguments={"refs": ["catalog-1", "catalog-1", "invented"]},
            ),
        ]
    )
    orch, player, _ = _build_orchestrator(db, llm=llm)
    provider = orch._music._provider  # type: ignore[attr-defined]
    provider.recommendation_candidates = AsyncMock(  # type: ignore[method-assign]
        return_value=list(provider._catalog)
    )

    response = await orch.handle("u1", "s1", "来点和刚才类似但更轻快的歌")

    assert "没有理解" in response.reply
    assert player.actions == []
    assert len(llm.tool_requests) == 3


@pytest.mark.asyncio
async def test_bare_change_uses_local_catalog_fallback_after_second_retrieval(
    temp_db_path: Path,
) -> None:
    """A bare change must not wait for a third model call after two lookups."""
    db = Database(temp_db_path)
    db.initialize()
    llm = ToolCallingLLM(
        [
            MusicToolCall(
                name="play_song",
                arguments={"query": "晴天", "track_name": "晴天"},
            ),
            MusicToolCall(name="browse_catalog", arguments={"category": "流行"}),
            MusicToolCall(name="browse_catalog", arguments={"category": "流行"}),
        ]
    )
    orch, player, _ = _build_orchestrator(db, llm=llm)
    provider = orch._music._provider  # type: ignore[attr-defined]
    provider.recommendation_candidates = AsyncMock(  # type: ignore[method-assign]
        return_value=list(provider._catalog)
    )

    await orch.handle("u1", "s1", "播放晴天")
    changed = await orch.handle("u1", "s1", "换一首")

    assert changed.intent.type == IntentType.PLAY
    assert changed.playback.current_track is not None
    assert changed.playback.current_track.name == "稻香"
    assert changed.reply == "正在播放：稻香"
    assert len(llm.tool_requests) == 3
    assert [action[0] for action in player.actions] == ["play", "play"]


@pytest.mark.asyncio
async def test_pronoun_play_requires_a_strict_catalog_reference(temp_db_path: Path) -> None:
    db = Database(temp_db_path)
    db.initialize()
    llm = ToolCallingLLM(
        [
            MusicToolCall(name="search_catalog", arguments={"query": "周杰伦"}),
            MusicToolCall(
                name="play_catalog_track",
                arguments={
                    "ref": "catalog-1",
                    "artist": "周杰伦",
                    "track_name": "晴天",
                },
            ),
        ]
    )
    orch, player, _ = _build_orchestrator(db, llm=llm)
    response = await orch.handle("u1", "s1", "放一首他的晴天")

    assert response.intent.type == IntentType.PLAY
    assert response.playback.current_track is not None
    assert response.playback.current_track.name == "晴天"
    assert response.playback.current_track.artists == ["周杰伦"]
    assert [action[0] for action in player.actions] == ["play"]


@pytest.mark.asyncio
async def test_pronoun_play_rejects_a_multi_track_catalog_selection(temp_db_path: Path) -> None:
    db = Database(temp_db_path)
    db.initialize()
    llm = ToolCallingLLM(
        [
            MusicToolCall(name="search_catalog", arguments={"query": "周杰伦"}),
            MusicToolCall(name="search_catalog", arguments={"query": "陈奕迅"}),
            MusicToolCall(
                name="select_catalog_tracks",
                arguments={"refs": ["catalog-1", "catalog-2", "catalog-3"]},
            ),
        ]
    )
    orch, player, _ = _build_orchestrator(db, llm=llm)

    response = await orch.handle("u1", "s1", "播放他的晴天")

    assert "没能确认" in response.reply
    assert player.actions == []


@pytest.mark.asyncio
async def test_semantic_catalog_request_rejects_a_single_track_selection(
    temp_db_path: Path,
) -> None:
    db = Database(temp_db_path)
    db.initialize()
    llm = ToolCallingLLM(
        [
            MusicToolCall(name="browse_catalog", arguments={"category": "轻音乐"}),
            MusicToolCall(
                name="play_catalog_track",
                arguments={
                    "ref": "catalog-1",
                    "artist": "周杰伦",
                    "track_name": "晴天",
                },
            ),
        ]
    )
    orch, player, _ = _build_orchestrator(db, llm=llm)
    provider = orch._music._provider  # type: ignore[attr-defined]
    provider.recommendation_candidates = AsyncMock(  # type: ignore[method-assign]
        return_value=list(provider._catalog)
    )

    response = await orch.handle("u1", "s1", "播放适合睡觉的音乐")

    assert "没有理解" in response.reply
    assert player.actions == []


@pytest.mark.asyncio
async def test_second_empty_catalog_browse_stops_without_a_third_llm_call(
    temp_db_path: Path,
) -> None:
    db = Database(temp_db_path)
    db.initialize()
    llm = ToolCallingLLM(
        [
            MusicToolCall(name="browse_catalog", arguments={"category": "轻音乐"}),
            MusicToolCall(name="browse_catalog", arguments={"category": "轻音乐"}),
        ]
    )
    orch, player, _ = _build_orchestrator(db, llm=llm)

    response = await orch.handle("u1", "s1", "播放适合睡觉的音乐")

    assert response.reply == "暂时没有找到可播放的安静慢节奏歌曲。"
    assert player.actions == []
    assert len(llm.tool_requests) == 2


@pytest.mark.asyncio
async def test_unknown_model_tool_never_reaches_the_player(temp_db_path: Path) -> None:
    db = Database(temp_db_path)
    db.initialize()
    llm = ToolCallingLLM(
        [MusicToolCall(name="mpv_command", arguments={"command": "quit"})]
    )
    orch, player, _ = _build_orchestrator(db, llm=llm)

    response = await orch.handle("u1", "s1", "来点类似刚才的歌")

    assert response.intent.type == IntentType.PLAY
    assert "没有理解" in response.reply
    assert player.actions == []


@pytest.mark.asyncio
async def test_turn_log_reports_whether_llm_was_invoked(
    temp_db_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    db = Database(temp_db_path)
    db.initialize()
    orch, _, _ = _build_orchestrator(db)

    with caplog.at_level(logging.INFO, logger="app.orchestrator"):
        await orch.handle("u1", "s1", "暂停")
    assert any(
        "Turn completed: intent=pause llm_invoked=False llm_calls=0" in record.message
        for record in caplog.records
    )

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="app.orchestrator"):
        await orch.handle("u1", "s1", "你好")
    assert any("LLM invoked: mode=chat call=1" in record.message for record in caplog.records)
    assert any(
        "Turn completed: intent=chat llm_invoked=True llm_calls=1" in record.message
        for record in caplog.records
    )

# ============================================================
# Phase 2 batch 3: artist + track_name strict mode
# ============================================================


def _replace_晴天_catalog(
    orch, *, only_cover: bool, add_real_artist: bool = False
) -> None:
    """Replace the runtime's music service catalog with a 晴天
    catalogue that has no real 周杰伦 version. Tests use this to
    verify strict-mode refusal.

    ``add_real_artist`` adds a "稻香 - 周杰伦" track to the
    catalogue so that the artist-verification search can confirm
    "周杰伦" is a real artist. Use it in tests that expect strict
    mode to fire.
    """
    from app.schemas import TrackDTO

    if only_cover:
        tracks = [
            TrackDTO(
                id="cover-lucky",
                name="晴天",
                artists=["Lucky小爱"],
                source="mock",
                playable_url="http://example/audio.mp3",
            ),
        ]
    else:
        tracks = [
            TrackDTO(
                id="real",
                name="晴天",
                artists=["周杰伦"],
                source="mock",
                playable_url="http://example/audio.mp3",
            ),
        ]
    provider = orch._music._provider  # type: ignore[attr-defined]
    provider._catalog = tracks
    if add_real_artist:
        # Inject a separate track under a different name so the
        # upstream catalogue confirms "周杰伦" is a real artist
        # without offering a real "晴天" cover.
        provider._catalog.append(
            TrackDTO(
                id="daoxiang",
                name="稻香",
                artists=["周杰伦"],
                source="mock",
                playable_url="http://example/audio.mp3",
            )
        )
    # The default ``MockMusicProvider.search`` only does a substring
    # match on the full query; the strict-mode tests use
    # ``"周杰伦的晴天"`` as the query string, which the mock's name
    # field (``"晴天"``) does not contain. We replace the search
    # method with a token-based matcher so the catalogue is reachable
    # in the first place. We use ``any`` (rather than ``all``) so a
    # cover track whose title happens to share a token still appears
    # in the candidate list — strict mode then performs the real
    # artist + title comparison.
    async def _search(self, query, limit=10):  # noqa: ANN001
        tokens = [
            t for t in query.replace("的", " ").split() if t
        ]
        results = []
        for track in provider._catalog:
            haystacks = [track.name] + list(track.artists)
            if any(t in h for t in tokens for h in haystacks):
                results.append(self._attach_url(track))
                if len(results) >= limit:
                    break
        return results

    provider.search = _search.__get__(provider, type(provider))  # type: ignore[assignment]


@pytest.mark.asyncio
async def test_play_with_artist_and_track_refuses_cover(
    temp_db_path: Path,
) -> None:
    """End-to-end: ``播放周杰伦的晴天`` when the only catalog matches
    are a cover and a piano version must NOT play. The orchestrator
    must surface the strict-miss message and the player must stay
    silent.
    """
    db = Database(temp_db_path)
    db.initialize()
    llm = ToolCallingLLM(
        [
            MusicToolCall(
                name="play_song",
                arguments={
                    "query": "周杰伦的晴天",
                    "artist": "周杰伦",
                    "track_name": "晴天",
                },
            )
        ]
    )
    orch, player, _ = _build_orchestrator(db, llm=llm)
    _replace_晴天_catalog(orch, only_cover=True, add_real_artist=True)
    response = await orch.handle("u1", "s1", "播放周杰伦的晴天")
    assert response.intent.type.value == "play"
    # The reply rejects the play.
    assert "没有找到周杰伦演唱的《晴天》" in response.reply
    # No playback was started.
    assert all(action[0] != "play" for action in player.actions)
    assert response.playback.status != "playing"
    assert response.playback.current_track is None
    # The user / assistant messages were both persisted.
    contents = [
        r["content"] for r in orch._conversations.recent_messages("s1", limit=10)
    ]
    assert "播放周杰伦的晴天" in contents
    assert any("没有找到周杰伦演唱的《晴天》" in m for m in contents)


@pytest.mark.asyncio
async def test_generic_artist_play_with_asr_emoji_uses_local_exact_artist_match(
    temp_db_path: Path,
) -> None:
    db = Database(temp_db_path)
    db.initialize()
    llm = ToolCallingLLM(
        [MusicToolCall(name="play_artist", arguments={"artist": "周杰伦"})]
    )
    orch, player, _ = _build_orchestrator(db, llm=llm)
    provider = orch._music._provider  # type: ignore[attr-defined]
    provider._catalog.append(
        TrackDTO(
            id="title-collision",
            name="周杰伦的歌",
            artists=["绿叶花开"],
            playable_url="http://example/audio.mp3",
            source="mock",
        )
    )

    response = await orch.handle("u1", "s1", "放一首周杰伦的歌。😔")

    assert response.intent.type == IntentType.PLAY
    assert response.playback.current_track is not None
    assert response.playback.current_track.artists == ["周杰伦"]
    assert response.playback.current_track.name != "周杰伦的歌"
    assert response.reply.startswith("正在播放：晴天")
    assert len(llm.tool_requests) == 1
    assert [action[0] for action in player.actions] == ["play"]


@pytest.mark.asyncio
async def test_bare_change_inherits_successful_artist_scope_and_skips_current_track(
    temp_db_path: Path,
) -> None:
    db = Database(temp_db_path)
    db.initialize()
    llm = ToolCallingLLM(
        [
            MusicToolCall(name="play_artist", arguments={"artist": "周杰伦"}),
            MusicToolCall(
                name="play_artist",
                arguments={"artist": "周杰伦", "exclude_current": True},
            ),
        ]
    )
    orch, player, _ = _build_orchestrator(db, llm=llm)

    first = await orch.handle("u1", "s1", "放首周杰伦的歌")
    changed = await orch.handle("u1", "s1", "换首别的")

    assert first.playback.current_track is not None
    assert first.playback.current_track.name == "晴天"
    assert changed.playback.current_track is not None
    assert changed.playback.current_track.name == "稻香"
    assert llm.tool_requests[1]["playback"]["active_request_scope"] == {
        "kind": "artist",
        "artist": "周杰伦",
    }
    assert [action[0] for action in player.actions] == ["play", "play"]


@pytest.mark.asyncio
async def test_bare_change_rejects_browse_outside_active_artist_scope(
    temp_db_path: Path,
) -> None:
    db = Database(temp_db_path)
    db.initialize()
    llm = ToolCallingLLM(
        [
            MusicToolCall(name="play_artist", arguments={"artist": "周杰伦"}),
            MusicToolCall(name="browse_catalog", arguments={"category": "流行"}),
        ]
    )
    orch, player, _ = _build_orchestrator(db, llm=llm)

    await orch.handle("u1", "s1", "放首周杰伦的歌")
    changed = await orch.handle("u1", "s1", "换首别的")

    assert "没有理解" in changed.reply
    assert changed.playback.current_track is not None
    assert changed.playback.current_track.name == "晴天"
    assert [action[0] for action in player.actions] == ["play"]


@pytest.mark.asyncio
async def test_repeated_artist_changes_accept_asr_variants_and_skip_session_history(
    temp_db_path: Path,
) -> None:
    db = Database(temp_db_path)
    db.initialize()
    llm = ToolCallingLLM(
        [
            MusicToolCall(name="play_artist", arguments={"artist": "周杰伦"}),
            MusicToolCall(
                name="play_artist",
                arguments={"artist": "周杰伦", "exclude_current": True},
            ),
            MusicToolCall(
                name="play_artist",
                arguments={"artist": "周杰伦", "exclude_current": True},
            ),
        ]
    )
    orch, player, _ = _build_orchestrator(db, llm=llm)
    provider = orch._music._provider  # type: ignore[attr-defined]
    provider._catalog.append(
        TrackDTO(
            id="mock-5",
            name="七里香",
            artists=["周杰伦"],
            playable_url="http://example/audio.mp3",
            source="mock",
        )
    )

    first = await orch.handle("u1", "s1", "放首周杰伦")
    second = await orch.handle("u1", "s1", "换一首。😔")
    third = await orch.handle("u1", "s1", "再换一首")

    assert [
        response.playback.current_track.name
        for response in (first, second, third)
        if response.playback.current_track is not None
    ] == ["晴天", "稻香", "七里香"]
    assert [action[0] for action in player.actions] == ["play", "play", "play"]


@pytest.mark.asyncio
async def test_no_space_title_play_is_resolved_by_music_tool(
    temp_db_path: Path,
) -> None:
    db = Database(temp_db_path)
    db.initialize()
    llm = ToolCallingLLM(
        [
            MusicToolCall(
                name="play_song", arguments={"query": "屋顶", "track_name": "屋顶"}
            )
        ]
    )
    orch, player, _ = _build_orchestrator(db, llm=llm)
    provider = orch._music._provider  # type: ignore[attr-defined]
    provider._catalog.append(
        TrackDTO(
            id="roof",
            name="屋顶",
            artists=["周杰伦", "温岚"],
            playable_url="http://example/audio.mp3",
            source="mock",
        )
    )

    response = await orch.handle("u1", "s1", "放屋顶")

    assert response.intent.type == IntentType.PLAY
    assert response.playback.current_track is not None
    assert response.playback.current_track.name == "屋顶"
    assert response.reply.startswith("正在播放：屋顶")
    assert len(llm.tool_requests) == 1
    assert [action[0] for action in player.actions] == ["play"]


@pytest.mark.asyncio
async def test_named_change_track_uses_tool_and_appends_playback_timeline(
    temp_db_path: Path,
) -> None:
    db = Database(temp_db_path)
    db.initialize()
    llm = ToolCallingLLM(
        [
            MusicToolCall(
                name="play_song", arguments={"query": "晴天", "track_name": "晴天"}
            ),
            MusicToolCall(
                name="play_song", arguments={"query": "十年", "track_name": "十年"}
            ),
        ]
    )
    orch, player, _ = _build_orchestrator(db, llm=llm)

    await orch.handle("u1", "s1", "播放晴天")
    changed = await orch.handle("u1", "s1", "换一首十年")
    previous = await orch.handle("u1", "s1", "上一首")

    assert changed.playback.current_track is not None
    assert changed.playback.current_track.name == "十年"
    assert previous.playback.current_track is not None
    assert previous.playback.current_track.name == "晴天"
    assert [track.name for track in previous.playback.queue] == ["晴天", "十年"]
    assert len(llm.tool_requests) == 2
    assert [action[0] for action in player.actions] == ["play", "play", "play"]


@pytest.mark.asyncio
async def test_search_does_not_apply_strict_filter(orch_pair) -> None:
    """``搜索周杰伦的晴天`` must keep showing all upstream results;
    strict mode is PLAY-only.
    """
    orch, _, _ = orch_pair
    response = await orch.handle("u1", "s1", "搜索周杰伦的晴天")
    assert response.intent.type.value == "search_music"
    # No PLAY happened.
    assert response.playback.current_track is None


@pytest.mark.asyncio
async def test_search_to_play_loop(orch_pair) -> None:
    orch, player, _ = orch_pair
    r1 = await orch.handle("u1", "s1", "搜索周杰伦")
    assert r1.intent.type == IntentType.SEARCH_MUSIC
    assert len(r1.tracks) >= 2

    r2 = await orch.handle("u1", "s1", "播放第二首")
    assert r2.intent.type == IntentType.PLAY
    assert "稻香" in r2.reply
    assert any(action[0] == "play" for action in player.actions)

    r3 = await orch.handle("u1", "s1", "暂停")
    assert "已暂停" in r3.reply
    r4 = await orch.handle("u1", "s1", "继续播放")
    assert "已继续播放" in r4.reply


@pytest.mark.asyncio
async def test_short_history_passed_to_llm(temp_db_path: Path) -> None:
    db = Database(temp_db_path)
    db.initialize()
    _, _, llm = _build_orchestrator(db)
    orch, _, _ = _build_orchestrator(db, llm=llm)
    await orch.handle("u1", "s1", "你好")
    await orch.handle("u1", "s1", "今天心情不太好")
    # The second call should have one history item from the previous user msg
    # plus the previous assistant reply.
    assert len(llm.calls) == 2
    second_history = llm.calls[1]["history"]
    assert any(m["role"] == "user" and m["content"] == "你好" for m in second_history)
    assert any(m["role"] == "assistant" for m in second_history)
    # The current input should NOT appear inside history.
    assert all(m["content"] != "今天心情不太好" for m in second_history)


@pytest.mark.asyncio
async def test_remember_preference_persists(temp_db_path: Path) -> None:
    db = Database(temp_db_path)
    db.initialize()
    orch, _, _ = _build_orchestrator(db)
    response = await orch.handle("u1", "s1", "我喜欢周杰伦")
    assert response.intent.type == IntentType.REMEMBER_PREFERENCE
    assert "记住了" in response.reply
    rows = db.fetchall(
        "SELECT sentiment, value, kind FROM preferences WHERE user_id = ?",
        ("u1",),
    )
    assert len(rows) == 1
    assert rows[0]["value"] == "周杰伦"
    assert rows[0]["sentiment"] == "like"


@pytest.mark.asyncio
async def test_durable_preference_is_saved_before_same_turn_recommendation(
    temp_db_path: Path,
) -> None:
    """A stable self-description must survive a following recommendation question."""
    db = Database(temp_db_path)
    db.initialize()

    class RecommendingLLM(FakeChatLLM):
        async def chat(self, user_text, history, preferences):
            self.calls.append(
                {
                    "user_text": user_text,
                    "history": list(history),
                    "preferences": list(preferences),
                }
            )
            return "我推荐《晴天》- 周杰伦，需要直接播放吗？"

    llm = RecommendingLLM()
    orch, _, _ = _build_orchestrator(db, llm=llm)
    response = await orch.handle(
        "u1", "s1", "我平时喜欢听华语流行音乐，有什么合适的推荐吗？"
    )

    assert response.intent.type == IntentType.PLAY
    assert response.playback.current_track is not None
    assert response.playback.current_track.name == "晴天"
    assert response.reply == "正在播放：晴天"
    assert any(
        item["value"] == "华语流行音乐" and item["sentiment"] == "like"
        for item in llm.calls[-1]["preferences"]
    )
    rows = db.fetchall(
        "SELECT value, sentiment, kind FROM preferences WHERE user_id = ?", ("u1",)
    )
    assert [tuple(row) for row in rows] == [("华语流行音乐", "like", "genre")]

    shown = await orch.handle("u1", "s1", "查询喜好")
    assert shown.intent.type == IntentType.SHOW_PREFERENCES
    assert "华语流行音乐" in shown.reply

    recalled = await orch.handle("u1", "s1", "你记得我喜欢什么吗")
    assert recalled.intent.type == IntentType.SHOW_PREFERENCES
    assert "华语流行音乐" in recalled.reply


@pytest.mark.asyncio
async def test_long_term_preferences_passed_to_llm(temp_db_path: Path) -> None:
    db = Database(temp_db_path)
    db.initialize()
    _, _, llm = _build_orchestrator(db)
    orch, _, _ = _build_orchestrator(db, llm=llm)
    await orch.handle("u1", "s1", "我喜欢周杰伦")
    await orch.handle("u1", "s1", "今天心情不太好")
    last_call = llm.calls[-1]
    assert any(
        p.get("value") == "周杰伦" and p.get("sentiment") == "like"
        for p in last_call["preferences"]
    )


@pytest.mark.asyncio
async def test_llm_failure_does_not_break_music(temp_db_path: Path) -> None:
    db = Database(temp_db_path)
    db.initialize()

    class BrokenLLM(FakeChatLLM):
        async def chat(self, user_text, history, preferences):
            raise LLMError("network down")

    orch, player, _ = _build_orchestrator(db, llm=BrokenLLM())
    # Chat intent must fall back to a friendly error message.
    response = await orch.handle("u1", "s1", "随便聊聊")
    assert "聊天服务暂时不可用" in response.reply

    # Music intents should still work.
    await orch.handle("u1", "s1", "搜索周杰伦")
    play = await orch.handle("u1", "s1", "播放第一首")
    assert play.intent.type == IntentType.PLAY
    assert any(action[0] == "play" for action in player.actions)


@pytest.mark.asyncio
async def test_provider_failure_returns_friendly_message(temp_db_path: Path) -> None:
    db = Database(temp_db_path)
    db.initialize()

    class BrokenProvider(MockMusicProvider):
        async def search(self, query, limit=10):
            raise RuntimeError("upstream down")

    fake_llm = FakeChatLLM()
    fake_player = FakePlayer()
    service = MusicService(provider=BrokenProvider(), player=fake_player)
    orch = Orchestrator(
        router=IntentRouter(),
        music_service=service,
        conversation_repo=ConversationRepository(db),
        preference_repo=PreferenceRepository(db),
        llm=fake_llm,
        max_context_messages=12,
    )
    response = await orch.handle("u1", "s1", "搜索周杰伦")
    assert "音乐服务暂时不可用" in response.reply


@pytest.mark.asyncio
async def test_user_and_assistant_messages_saved(temp_db_path: Path) -> None:
    db = Database(temp_db_path)
    db.initialize()
    orch, _, _ = _build_orchestrator(db)
    await orch.handle("u1", "s1", "搜索周杰伦")
    await orch.handle("u1", "s1", "随便聊聊")
    rows = db.fetchall(
        "SELECT role, content FROM messages WHERE session_id = ? ORDER BY id",
        ("s1",),
    )
    roles = [row["role"] for row in rows]
    contents = [row["content"] for row in rows]
    assert roles == ["user", "assistant", "user", "assistant"]
    assert "搜索周杰伦" in contents
    assert any("找到以下歌曲" in c for c in contents)
    assert "随便聊聊" in contents


@pytest.mark.asyncio
async def test_current_input_not_duplicated_in_history(temp_db_path: Path) -> None:
    db = Database(temp_db_path)
    db.initialize()
    _, _, llm = _build_orchestrator(db)
    orch, _, _ = _build_orchestrator(db, llm=llm)
    await orch.handle("u1", "s1", "今天心情不太好")
    last_call = llm.calls[-1]
    assert all(m["content"] != "今天心情不太好" for m in last_call["history"])
    assert last_call["user_text"] == "今天心情不太好"


@pytest.mark.asyncio
async def test_volume_out_of_range_friendly(orch_pair) -> None:
    orch, _, _ = orch_pair
    response = await orch.handle("u1", "s1", "音量101")
    assert "0～100" in response.reply


@pytest.mark.asyncio
async def test_relative_volume_changes_the_real_player_without_llm(orch_pair) -> None:
    orch, player, llm = orch_pair

    response = await orch.handle("u1", "s1", "声音小一点")

    assert response.intent.type == IntentType.SET_VOLUME
    assert response.playback is not None
    assert response.playback.volume == 45
    assert player.actions == [("set_volume", {"volume": 45})]
    assert llm.calls == []


@pytest.mark.asyncio
async def test_voice_worded_absolute_volume_changes_the_real_player(orch_pair) -> None:
    orch, player, llm = orch_pair

    response = await orch.handle("u1", "s1", "声音调整为10%")

    assert response.intent.type == IntentType.SET_VOLUME
    assert response.playback is not None
    assert response.playback.volume == 10
    assert player.actions == [("set_volume", {"volume": 10})]
    assert llm.calls == []


@pytest.mark.asyncio
async def test_preferences_isolated_per_user(temp_db_path: Path) -> None:
    db = Database(temp_db_path)
    db.initialize()
    _, _, llm = _build_orchestrator(db)
    orch, _, _ = _build_orchestrator(db, llm=llm)
    # save preferences for two different users, then trigger a chat for each
    await orch.handle("u1", "s1", "我喜欢周杰伦")
    await orch.handle("u2", "s2", "我喜欢陈奕迅")
    await orch.handle("u1", "s1", "随便聊聊")
    await orch.handle("u2", "s2", "随便聊聊")

    # Last two llm calls should be the two chat requests, in order
    u1_call = llm.calls[-2]
    u2_call = llm.calls[-1]
    assert u1_call["user_text"] == "随便聊聊"
    assert u2_call["user_text"] == "随便聊聊"
    u1_values = {p["value"] for p in u1_call["preferences"]}
    u2_values = {p["value"] for p in u2_call["preferences"]}
    assert "周杰伦" in u1_values
    assert "陈奕迅" not in u1_values
    assert "陈奕迅" in u2_values
    assert "周杰伦" not in u2_values


# ---------------------------------------------------------------- regression


@pytest.mark.asyncio
async def test_question_about_like_does_not_pollute_preferences(temp_db_path: Path) -> None:
    """Regression: a question about a stored preference must NOT write a new
    preference row whose value is a question fragment like "谁吗".
    """
    db = Database(temp_db_path)
    db.initialize()
    _, _, llm = _build_orchestrator(db)
    orch, _, _ = _build_orchestrator(db, llm=llm)

    # 1) explicit statement writes a real preference
    first = await orch.handle("u1", "s1", "我喜欢周杰伦")
    assert first.intent.type.value == "remember_preference"
    rows = db.fetchall(
        "SELECT value, sentiment FROM preferences WHERE user_id = ?",
        ("u1",),
    )
    assert [r["value"] for r in rows] == ["周杰伦"]
    assert rows[0]["sentiment"] == "like"

    # 2) a follow-up question about the same preference must route to CHAT
    second = await orch.handle("u1", "s1", "你还记得我喜欢谁吗")
    assert second.intent.type.value == "chat", second.intent
    assert second.intent.preference_value is None
    assert second.intent.preference_sentiment is None

    # 3) the preferences table must be untouched
    rows_after = db.fetchall(
        "SELECT value, sentiment FROM preferences WHERE user_id = ?",
        ("u1",),
    )
    assert [r["value"] for r in rows_after] == ["周杰伦"]
    assert rows_after[0]["sentiment"] == "like"

    # 4) the chat call still received the saved "周杰伦" preference
    assert llm.calls, "chat should have invoked the LLM"
    last_call = llm.calls[-1]
    assert last_call["user_text"] == "你还记得我喜欢谁吗"
    values_in_llm = {p["value"] for p in last_call["preferences"]}
    assert "周杰伦" in values_in_llm
    assert "谁吗" not in values_in_llm


@pytest.mark.asyncio
async def test_question_about_dislike_does_not_pollute_preferences(temp_db_path: Path) -> None:
    db = Database(temp_db_path)
    db.initialize()
    _, _, llm = _build_orchestrator(db)
    orch, _, _ = _build_orchestrator(db, llm=llm)

    await orch.handle("u1", "s1", "我不喜欢摇滚")
    rows = db.fetchall(
        "SELECT value FROM preferences WHERE user_id = ?",
        ("u1",),
    )
    assert [r["value"] for r in rows] == ["摇滚"]

    second = await orch.handle("u1", "s1", "还记得我不喜欢什么吗")
    assert second.intent.type.value == "chat"
    rows_after = db.fetchall(
        "SELECT value FROM preferences WHERE user_id = ?",
        ("u1",),
    )
    assert [r["value"] for r in rows_after] == ["摇滚"]


# ---------------------------------------------------------------- FORGET_PREFERENCE


@pytest.mark.asyncio
async def test_forget_preference_removes_value_and_saves_messages(temp_db_path: Path) -> None:
    db = Database(temp_db_path)
    db.initialize()
    orch, _, llm = _build_orchestrator(db)

    # 1) explicit statement writes a real preference
    first = await orch.handle("u1", "s1", "我喜欢周杰伦")
    assert first.intent.type.value == "remember_preference"
    rows = db.fetchall(
        "SELECT value FROM preferences WHERE user_id = ?",
        ("u1",),
    )
    assert [r["value"] for r in rows] == ["周杰伦"]

    # 2) forget deletes the row and confirms in the reply
    forget = await orch.handle("u1", "s1", "忘记我喜欢周杰伦")
    assert forget.intent.type.value == "forget_preference"
    assert forget.intent.preference_value == "周杰伦"
    assert "已经忘记" in forget.reply
    assert "周杰伦" in forget.reply
    # The user row is gone.
    rows_after = db.fetchall(
        "SELECT value FROM preferences WHERE user_id = ?",
        ("u1",),
    )
    assert rows_after == []

    # 3) forgetting again says it was not stored
    second = await orch.handle("u1", "s1", "忘记周杰伦")
    assert second.intent.type.value == "forget_preference"
    assert "没有记住" in second.reply

    # 4) the conversation messages are preserved (only preferences are
    # touched by FORGET_PREFERENCE).
    messages = db.fetchall(
        "SELECT role FROM messages WHERE session_id = ? ORDER BY id",
        ("s1",),
    )
    roles = [m["role"] for m in messages]
    assert roles.count("user") == 3
    assert roles.count("assistant") == 3

    # 5) the LLM was NOT consulted for any of the FORGET_PREFERENCE
    # calls — only the first turn (the "记住" chat) hits the LLM, and
    # even that path used a routing rule, not the LLM.
    assert llm.calls == []


@pytest.mark.asyncio
async def test_forget_preference_does_not_touch_other_users(temp_db_path: Path) -> None:
    db = Database(temp_db_path)
    db.initialize()
    orch, _, _ = _build_orchestrator(db)

    await orch.handle("u1", "s1", "我喜欢周杰伦")
    await orch.handle("u2", "s2", "我喜欢周杰伦")
    forget = await orch.handle("u1", "s1", "忘记我喜欢周杰伦")
    assert forget.intent.type.value == "forget_preference"

    rows = db.fetchall(
        "SELECT user_id, value FROM preferences ORDER BY user_id"
    )
    by_user = {r["user_id"]: r["value"] for r in rows}
    assert by_user == {"u2": "周杰伦"}


@pytest.mark.asyncio
async def test_forget_preference_repairs_legacy_compound_values_and_local_query(
    temp_db_path: Path,
) -> None:
    db = Database(temp_db_path)
    db.initialize()
    orch, player, llm = _build_orchestrator(db)
    repo = PreferenceRepository(db)
    repo.upsert("u1", "genre", "民谣，给我", "like")
    repo.upsert("u1", "genre", "民谣，推荐一首歌", "like")
    repo.upsert("u1", "artist", "周杰伦", "like")

    forgotten = await orch.handle("u1", "s1", "忘记我喜欢民谣")
    assert forgotten.intent.type == IntentType.FORGET_PREFERENCE
    assert forgotten.reply == "好的，已经忘记你关于民谣的偏好。"

    recalled = await orch.handle("u1", "s1", "我喜欢什么")
    assert recalled.intent.type == IntentType.SHOW_PREFERENCES
    assert recalled.reply == "我记住的音乐偏好：\n喜欢：周杰伦"
    assert llm.calls == []
    assert all(action[0] != "play" for action in player.actions)


@pytest.mark.asyncio
async def test_forget_preference_empty_value_asks_for_value(temp_db_path: Path) -> None:
    db = Database(temp_db_path)
    db.initialize()
    orch, _, _ = _build_orchestrator(db)
    await orch.handle("u1", "s1", "我喜欢周杰伦")
    # A future router bug could produce an empty value; the orchestrator
    # must not crash and must not delete unrelated rows.
    response = await orch.handle(
        "u1", "s1", "忘记",  # not a real router case, but defensive
    )
    # We accept either CHAT (router dropped it) or FORGET with an empty
    # value (orchestrator asks back). In both cases, the row stays.
    rows = db.fetchall(
        "SELECT value FROM preferences WHERE user_id = ?", ("u1",)
    )
    assert [r["value"] for r in rows] == ["周杰伦"]
    if response.intent.type.value == "forget_preference":
        assert response.intent.preference_value in (None, "")
        assert "请告诉我" in response.reply


@pytest.mark.asyncio
async def test_forget_preference_does_not_delete_similar_values(temp_db_path: Path) -> None:
    """Exact-match semantics: forgetting "周杰伦" must NOT touch
    "周杰伦现场版" or "最喜欢周杰伦".
    """
    db = Database(temp_db_path)
    db.initialize()
    orch, _, _ = _build_orchestrator(db)

    await orch.handle("u1", "s1", "我喜欢周杰伦")
    # Directly insert the similar rows so the test is independent of
    # the router's genre classification heuristics.
    repo = PreferenceRepository(db)
    repo.upsert("u1", "artist", "周杰伦现场版", "like")
    repo.upsert("u1", "artist", "最喜欢周杰伦", "like")

    await orch.handle("u1", "s1", "忘记周杰伦")

    remaining = sorted(
        r["value"] for r in db.fetchall(
            "SELECT value FROM preferences WHERE user_id = ?", ("u1",)
        )
    )
    assert remaining == ["周杰伦现场版", "最喜欢周杰伦"]


@pytest.mark.asyncio
async def test_forget_preference_keeps_conversation_history_intact(
    temp_db_path: Path,
) -> None:
    db = Database(temp_db_path)
    db.initialize()
    orch, _, _ = _build_orchestrator(db)

    # Use a few chat turns to make sure the messages table is non-trivial.
    await orch.handle("u1", "s1", "今天心情不太好")
    await orch.handle("u1", "s1", "我喜欢周杰伦")
    before = db.fetchall(
        "SELECT content FROM messages WHERE session_id = ? ORDER BY id", ("s1",)
    )
    before_contents = [m["content"] for m in before]
    assert "今天心情不太好" in before_contents
    assert "我喜欢周杰伦" in before_contents

    await orch.handle("u1", "s1", "忘记周杰伦")

    after = db.fetchall(
        "SELECT content FROM messages WHERE session_id = ? ORDER BY id", ("s1",)
    )
    after_contents = [m["content"] for m in after]
    # The user message AND the assistant reply for the FORGET turn are
    # both stored.
    assert "忘记周杰伦" in after_contents
    # All earlier messages remain.
    for content in before_contents:
        assert content in after_contents


# ------------------------------------- fuzzy-but-imperative play commands


@pytest.mark.asyncio
async def test_imperative_play_dispatches_to_music_service(
    temp_db_path: Path,
) -> None:
    """'放首摇滚乐' must enter PLAY, reach MusicService, hit FakePlayer,
    and report a real playing track. It must not return a chat-only reply.
    """
    db = Database(temp_db_path)
    db.initialize()
    orch, player, llm = _build_orchestrator(db)

    response = await orch.handle("u1", "s1", "放首摇滚乐")
    assert response.intent.type.value == "play"
    # query was forwarded into the music service (the provider's catalog
    # has no '摇滚乐' track, so the service returns the "not found"
    # message and does NOT call play()).
    assert response.playback is not None
    # LLM must not have been called for a pure play command.
    assert llm.calls == []


@pytest.mark.asyncio
async def test_imperative_play_calls_player_when_match_exists(
    temp_db_path: Path,
) -> None:
    """A play command whose query matches a mock track must reach the
    FakePlayer.play() method, transition to 'playing', and the reply
    must mention the actual selected track.
    """
    db = Database(temp_db_path)
    db.initialize()
    orch, player, llm = _build_orchestrator(db)

    # Use a query that exactly matches one of the mock tracks' artist.
    response = await orch.handle("u1", "s1", "来点周杰伦")

    assert response.intent.type.value == "play"
    assert "周杰伦" in response.reply
    assert response.playback is not None
    assert response.playback.status == "playing"
    # FakePlayer.play() was called at least once.
    assert any(action[0] == "play" for action in player.actions)
    # Still no LLM call for a pure play command.
    assert llm.calls == []


@pytest.mark.asyncio
async def test_recommendation_routes_to_chat_without_playing(
    temp_db_path: Path,
) -> None:
    """'推荐一首摇滚乐' must stay on the chat path. The LLM is consulted,
    and FakePlayer.play() must NOT be called.
    """
    db = Database(temp_db_path)
    db.initialize()
    orch, player, llm = _build_orchestrator(db)

    response = await orch.handle("u1", "s1", "推荐一首摇滚乐")
    assert response.intent.type.value == "chat"
    # FakePlayer was never asked to play anything.
    assert all(action[0] != "play" for action in player.actions)
    # The chat path consulted the FakeChatLLM.
    assert llm.calls != []


@pytest.mark.asyncio
async def test_non_recommendation_chat_does_not_capture_a_song_from_llm_reply(
    temp_db_path: Path,
) -> None:
    """A song mentioned in an answer must not arm the recommendation slot.

    This protects normal voice-assistant questions after a music turn.  In
    production the prompt asks Gemini to answer directly; the local guard is
    still necessary so an occasional model mistake cannot make a later
    “需要” play an unrelated song.
    """
    db = Database(temp_db_path)
    db.initialize()

    class ScriptedLLM(FakeChatLLM):
        async def chat(self, user_text, history, preferences):
            self.calls.append(
                {
                    "user_text": user_text,
                    "history": history,
                    "preferences": preferences,
                }
            )
            if user_text == "给我介绍下这位歌手":
                # Deliberately simulate a bad LLM reply containing a title.
                return "Ed Sheeran 是英国创作歌手，代表作有《Shape of You》。"
            return "当然可以，我在这里帮你。"

    orch, player, _ = _build_orchestrator(db, llm=ScriptedLLM())
    await orch.handle("u1", "s1", "播放晴天")

    introduction = await orch.handle("u1", "s1", "给我介绍下这位歌手")
    confirmation = await orch.handle("u1", "s1", "需要")

    assert introduction.intent.type == IntentType.CHAT
    assert introduction.reply == "Ed Sheeran 是英国创作歌手，代表作有《Shape of You》。"
    assert introduction.tracks == []
    assert confirmation.intent.type == IntentType.CHAT
    # The only play is the setup turn; neither the introduction nor “需要”
    # may trigger an accidental second play.
    assert [action[0] for action in player.actions].count("play") == 1


# ------------------------------------------------ CHAT guard against hallucinated actions


@pytest.mark.parametrize(
    "fabricated_reply",
    [
        "正在播放《海阔天空》",
        "好的，正在播放《海阔天空》",
        "已为你播放《海阔天空》",
        "好的，为您播放久石让的《Summer》",
        "给你播放一首摇滚乐",
        "马上播放《晴天》",
        "开始播放《晴天》",
        "现在播放《晴天》",
        "现在播放：晴天",
    ],
)
@pytest.mark.asyncio
async def test_chat_guard_replaces_fabricated_action_reply(
    temp_db_path: Path, fabricated_reply: str
) -> None:
    """If the LLM fabricates a playback claim on the CHAT path, the
    orchestrator replaces the reply with a fixed safety message and
    does NOT call the player.
    """
    from app.llm.fake import FakeChatLLM

    db = Database(temp_db_path)
    db.initialize()
    player = FakePlayer()

    class _ScriptedLLM(FakeChatLLM):
        def __init__(self) -> None:
            super().__init__(canned_reply=fabricated_reply)

    orch, _, _ = _build_orchestrator(db, llm=_ScriptedLLM(), player=player)

    response = await orch.handle("u1", "s1", "随便聊聊")
    assert response.intent.type.value == "chat"
    # The fixed safety message is used; the fabricated text is gone.
    assert "这次没有执行播放" in response.reply
    assert fabricated_reply != response.reply
    # No playback action was issued by the player.
    assert all(action[0] != "play" for action in player.actions)
    # Playback state was not flipped to playing by this request.
    if response.playback is not None:
        assert response.playback.status != "playing"
    # The user message AND the safety reply are both persisted; the
    # fabricated text itself is not stored verbatim.
    contents = [
        row["content"]
        for row in db.fetchall(
            "SELECT content FROM messages WHERE session_id = ? ORDER BY id",
            ("s1",),
        )
    ]
    assert contents[-1] == response.reply
    assert fabricated_reply not in contents


@pytest.mark.parametrize(
    "legitimate_reply",
    [
        "现在播放功能还不可用。",
        "现在播放列表为空。",
        "音乐播放器支持暂停和继续。",
        "我不能为你播放歌曲，但可以提供推荐。",
        "好的，我不能真的为你播放歌曲，但可以推荐。",
        "我无法为您播放音乐。",
        "我没有为你播放任何歌曲。",
        "我可以为你播放列表中的歌曲。",
        "好的，我可以为你播放列表中的歌曲。",
        '"正在播放"表示播放器当前有歌曲。',
        '好的，"正在播放"只是一个状态词。',
        "「为你播放」只是示例措辞。",
        '你可以说"播放海阔天空"。',
    ],
)
@pytest.mark.asyncio
async def test_chat_guard_keeps_legitimate_recommendations(
    temp_db_path: Path, legitimate_reply: str
) -> None:
    """A reply that RECOMMENDS a song or DESCRIBES the player without
    claiming an action was performed must be returned verbatim.
    """
    from app.llm.fake import FakeChatLLM

    db = Database(temp_db_path)
    db.initialize()
    player = FakePlayer()

    class _ScriptedLLM(FakeChatLLM):
        def __init__(self) -> None:
            super().__init__(canned_reply=legitimate_reply)

    orch, _, _ = _build_orchestrator(db, llm=_ScriptedLLM(), player=player)

    response = await orch.handle("u1", "s1", "随便聊聊")
    assert response.intent.type.value == "chat"
    assert response.reply == legitimate_reply


@pytest.mark.asyncio
async def test_play_path_is_not_guard_blocked(temp_db_path: Path) -> None:
    """A real PLAY intent that genuinely called MusicService may
    naturally surface "正在播放……" in the reply — the guard must
    NOT touch non-CHAT branches.
    """
    db = Database(temp_db_path)
    db.initialize()
    player = FakePlayer()
    orch, _, _ = _build_orchestrator(db, player=player)

    response = await orch.handle("u1", "s1", "来点周杰伦")
    assert response.intent.type.value == "play"
    assert "正在播放" in response.reply
    assert "这次没有执行播放" not in response.reply
    # The player DID receive a play() call.
    assert any(action[0] == "play" for action in player.actions)


@pytest.mark.asyncio
async def test_chat_guard_does_not_call_llm_a_second_time(
    temp_db_path: Path,
) -> None:
    """Replacing a hallucinated reply must NOT trigger another Gemini
    call. We count calls on the FakeChatLLM and assert it equals 1.
    """
    from app.llm.fake import FakeChatLLM

    db = Database(temp_db_path)
    db.initialize()
    player = FakePlayer()

    class _ScriptedLLM(FakeChatLLM):
        def __init__(self) -> None:
            super().__init__(canned_reply="正在播放《海阔天空》")

    llm = _ScriptedLLM()
    orch, _, _ = _build_orchestrator(db, llm=llm, player=player)

    await orch.handle("u1", "s1", "随便聊聊")
    # Only the single chat call; the guard does not retry.
    assert len(llm.calls) == 1


@pytest.mark.asyncio
async def test_chat_guard_does_not_apply_when_llm_error(temp_db_path: Path) -> None:
    """The fallback message on LLMError ('聊天服务暂时不可用……') must
    remain unchanged by the guard.
    """
    from app.llm.base import LLMError
    from app.llm.fake import FakeChatLLM

    db = Database(temp_db_path)
    db.initialize()

    class _BrokenLLM(FakeChatLLM):
        async def chat(self, user_text, history, preferences):
            raise LLMError("network down")

    orch, _, _ = _build_orchestrator(db, llm=_BrokenLLM())
    response = await orch.handle("u1", "s1", "随便聊聊")
    assert response.reply == "聊天服务暂时不可用，但你仍可以让我搜索或播放音乐。"

@pytest.mark.asyncio
async def test_single_recommendation_plays_immediately_and_records_history(
    temp_db_path: Path,
) -> None:
    db = Database(temp_db_path)
    db.initialize()

    class RecommendingLLM(FakeChatLLM):
        async def chat(self, user_text, history, preferences):
            self.calls.append({"user_text": user_text, "history": history, "preferences": preferences})
            return "我推荐《晴天》，需要播放吗？"

    llm = RecommendingLLM()
    orch, player, _ = _build_orchestrator(db, llm=llm)
    response = await orch.handle("u1", "s1", "给我推荐一首摇滚乐")
    assert response.intent.type == IntentType.PLAY
    assert response.playback.current_track is not None
    assert response.playback.current_track.name == "晴天"
    assert response.reply == "正在播放：晴天"
    assert any(action[0] == "play" for action in player.actions)
    rows = db.fetchall(
        "SELECT user_id, session_id, track_name FROM playback_history"
    )
    assert [tuple(row) for row in rows] == [("u1", "s1", "晴天")]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "phrase",
    [
        "随便放首歌",
        "随便来一首",
        "随机放首歌",
        "放首歌",
        "放一首歌",
        "给我放首歌",
    ],
)
async def test_random_play_request_starts_a_verified_curated_track_locally(
    temp_db_path: Path, phrase: str
) -> None:
    """Random-play wording must bypass Gemini and complete local playback."""
    from unittest.mock import AsyncMock

    from app.schemas import TrackDTO

    db = Database(temp_db_path)
    db.initialize()
    orch, player, llm = _build_orchestrator(db)
    provider = orch._music._provider  # type: ignore[attr-defined]
    provider.recommendation_candidates = AsyncMock(  # type: ignore[method-assign]
        return_value=[TrackDTO(id="random-1", name="随机候选", artists=["歌手甲"])]
    )
    provider.get_playable_url = AsyncMock(  # type: ignore[method-assign]
        return_value="http://example/audio.mp3"
    )

    response = await orch.handle("u1", "s1", phrase)

    assert response.intent.type == IntentType.PLAY
    assert response.playback.status == "playing"
    assert response.playback.current_track is not None
    assert response.playback.current_track.name == "随机候选"
    assert response.reply == "正在播放：随机候选"
    assert any(action[0] == "play" for action in player.actions)
    assert llm.calls == []


@pytest.mark.asyncio
async def test_random_play_excludes_persisted_session_history_after_restart(
    temp_db_path: Path,
) -> None:
    """A restarted runtime must not replay the chart's first track for a Session."""
    db = Database(temp_db_path)
    db.initialize()
    history = PlaybackHistoryRepository(db)
    repeated = TrackDTO(id="repeat-1", name="榜单第一首", artists=["歌手甲"])
    alternative = TrackDTO(id="new-2", name="榜单第二首", artists=["歌手乙"])
    history.add("u1", "s1", repeated)

    orch, player, llm = _build_orchestrator(db)
    provider = orch._music._provider  # type: ignore[attr-defined]
    provider.recommendation_candidates = AsyncMock(  # type: ignore[method-assign]
        return_value=[repeated, alternative]
    )
    provider.get_playable_url = AsyncMock(  # type: ignore[method-assign]
        return_value="http://example/audio.mp3"
    )

    response = await orch.handle("u1", "s1", "播放音乐")

    assert response.intent.type == IntentType.PLAY
    assert response.playback.current_track is not None
    assert response.playback.current_track.id == "new-2"
    assert response.reply == "正在播放：榜单第二首"
    assert any(action[0] == "play" for action in player.actions)
    assert llm.calls == []


@pytest.mark.asyncio
async def test_conditioned_generic_play_uses_verified_recommendation_flow(
    temp_db_path: Path,
) -> None:
    db = Database(temp_db_path)
    db.initialize()
    llm = ToolCallingLLM(
        [
            MusicToolCall(name="browse_catalog", arguments={"category": "轻音乐"}),
            MusicToolCall(
                name="select_catalog_tracks",
                arguments={"refs": ["catalog-2", "catalog-1", "catalog-3"]},
            ),
        ]
    )
    orch, player, _ = _build_orchestrator(db, llm=llm)
    provider = orch._music._provider  # type: ignore[attr-defined]
    provider.recommendation_candidates = AsyncMock(  # type: ignore[method-assign]
        return_value=list(provider._catalog)
    )

    response = await orch.handle("u1", "s1", "放首轻快点的歌")

    assert response.intent.type == IntentType.PLAY
    assert response.playback.current_track is not None
    assert response.playback.current_track.name == "稻香"
    assert response.reply.startswith("正在播放：稻香")
    assert [action[0] for action in player.actions] == ["play"]
    assert len(llm.tool_requests) == 2


@pytest.mark.asyncio
async def test_single_recommendation_does_not_leave_a_confirmation_slot(
    temp_db_path: Path,
) -> None:
    """A later bare “播放” must not replay a direct recommendation."""
    db = Database(temp_db_path)
    db.initialize()

    class RecommendingLLM(FakeChatLLM):
        async def chat(self, user_text, history, preferences):
            return "我推荐《晴天》。"

    orch, player, _ = _build_orchestrator(db, llm=RecommendingLLM())
    recommended = await orch.handle("u1", "s1", "给我推荐一首歌")

    response = await orch.handle("u1", "s1", "播放")

    assert recommended.reply == "正在播放：晴天"
    assert response.intent.type == IntentType.PLAY
    assert response.reply == "正在播放：晴天 - 周杰伦"
    assert [action[0] for action in player.actions].count("play") == 2


@pytest.mark.asyncio
async def test_bare_play_without_a_pending_recommendation_keeps_normal_behavior(
    temp_db_path: Path,
) -> None:
    """“播放” is not treated as a confirmation when there is no slot."""
    db = Database(temp_db_path)
    db.initialize()
    orch, player, _ = _build_orchestrator(db)

    response = await orch.handle("u1", "s1", "播放")

    assert response.intent.type == IntentType.PLAY
    assert "请先告诉我你想听什么" in response.reply
    assert all(action[0] != "play" for action in player.actions)


@pytest.mark.asyncio
async def test_playback_history_command_is_read_only(temp_db_path: Path) -> None:
    db = Database(temp_db_path)
    db.initialize()
    orch, player, _ = _build_orchestrator(db)
    await orch.handle("u1", "s1", "播放晴天")
    history = await orch.handle("u1", "s1", "最近播放")
    assert history.intent.type == IntentType.SHOW_HISTORY
    assert "晴天" in history.reply
    assert [action[0] for action in player.actions].count("play") == 1


@pytest.mark.asyncio
async def test_playback_record_query_is_read_only(temp_db_path: Path) -> None:
    db = Database(temp_db_path)
    db.initialize()
    orch, player, _ = _build_orchestrator(db)
    await orch.handle("u1", "s1", "播放晴天")

    response = await orch.handle("u1", "s1", "播放记录查询")

    assert response.intent.type == IntentType.SHOW_HISTORY
    assert "晴天" in response.reply
    assert [action[0] for action in player.actions].count("play") == 1

@pytest.mark.asyncio
async def test_recommendation_deduplicates_a_title_repeated_in_its_description(
    temp_db_path: Path,
) -> None:
    """A repeated title in the explanation must not become a second song."""
    db = Database(temp_db_path)
    db.initialize()

    class RecommendingLLM(FakeChatLLM):
        async def chat(self, user_text, history, preferences):
            return (
                "我推荐周杰伦的《晴天》，这首歌有着非常复古且细腻的风格；"
                "《晴天》的旋律也很抓耳。"
            )

    orch, player, _ = _build_orchestrator(db, llm=RecommendingLLM())
    response = await orch.handle("u1", "s1", "给我推荐一首歌")

    assert response.tracks == []
    assert response.playback.current_track is not None
    assert response.playback.current_track.name == "晴天"
    assert response.playback.current_track.artists == ["周杰伦"]
    assert response.reply == "正在播放：晴天"
    assert "播放第一首" not in response.reply
    assert [action[0] for action in player.actions].count("play") == 1


@pytest.mark.asyncio
async def test_single_song_recommendation_keeps_only_one_llm_candidate(
    temp_db_path: Path,
) -> None:
    """An explicit “一首” request must not turn into a selectable list."""
    db = Database(temp_db_path)
    db.initialize()

    class RecommendingLLM(FakeChatLLM):
        async def chat(self, user_text, history, preferences):
            return "我推荐周杰伦的《晴天》；或者《稻香》也很适合。"

    orch, player, _ = _build_orchestrator(db, llm=RecommendingLLM())
    response = await orch.handle("u1", "s1", "给我推荐一首歌")

    assert response.tracks == []
    assert response.playback.current_track is not None
    assert response.playback.current_track.name == "晴天"
    assert response.reply == "正在播放：晴天"
    assert "播放第一首" not in response.reply
    assert [action[0] for action in player.actions].count("play") == 1


@pytest.mark.asyncio
async def test_repeated_single_recommendation_uses_a_different_local_track(
    temp_db_path: Path,
) -> None:
    """A repeated model pick must not keep recommending the same session track."""
    db = Database(temp_db_path)
    db.initialize()

    class RepeatingLLM(FakeChatLLM):
        async def chat(self, user_text, history, preferences):
            assert user_text == "给我推荐首歌"
            return "我推荐周杰伦的《晴天》。"

    orch, player, _ = _build_orchestrator(db, llm=RepeatingLLM())

    first = await orch.handle("u1", "s1", "给我推荐首歌")
    second = await orch.handle("u1", "s1", "给我推荐首歌")

    assert first.reply == "正在播放：晴天"
    assert second.reply == "正在播放：稻香"
    assert second.playback.current_track is not None
    assert second.playback.current_track.name == "稻香"
    assert [action[0] for action in player.actions].count("play") == 2


@pytest.mark.asyncio
async def test_change_track_starts_a_different_recommendation_immediately(
    temp_db_path: Path,
) -> None:
    """“换一首” starts a different song and never asks for a choice."""
    db = Database(temp_db_path)
    db.initialize()

    class RecommendingLLM(FakeChatLLM):
        async def chat(self, user_text, history, preferences):
            assert user_text == "换一首"
            return "我推荐周杰伦的《晴天》；或者《稻香》也不错。"

    orch, player, _ = _build_orchestrator(db, llm=RecommendingLLM())
    await orch.handle("u1", "s1", "播放晴天")

    changed = await orch.handle("u1", "s1", "换一首")

    assert changed.intent.type == IntentType.PLAY
    assert changed.playback.current_track is not None
    assert changed.playback.current_track.name == "稻香"
    assert changed.reply.startswith("正在播放：稻香")
    assert "播放第一首" not in changed.reply
    assert [action[0] for action in player.actions].count("play") == 2
    rows = db.fetchall("SELECT track_name FROM playback_history ORDER BY id")
    assert [row["track_name"] for row in rows] == ["晴天", "稻香"]


@pytest.mark.asyncio
async def test_change_track_does_not_replace_an_unavailable_explicit_tool_song(
    temp_db_path: Path,
) -> None:
    """An explicit unavailable tool request cannot silently change song."""
    db = Database(temp_db_path)
    db.initialize()

    class RecommendingLLM(FakeChatLLM):
        async def chat(self, user_text, history, preferences):
            assert user_text == "换一首"
            return "我推荐陈奕迅的《不存在》。"

    orch, player, _ = _build_orchestrator(db, llm=RecommendingLLM())
    await orch.handle("u1", "s1", "播放晴天")

    changed = await orch.handle("u1", "s1", "换一首")

    assert changed.intent.type == IntentType.PLAY
    assert changed.playback.current_track is not None
    assert changed.playback.current_track.name == "晴天"
    assert "没有找到" in changed.reply
    assert [action[0] for action in player.actions].count("play") == 1


@pytest.mark.asyncio
async def test_multi_song_recommendation_returns_selectable_local_results(
    temp_db_path: Path,
) -> None:
    db = Database(temp_db_path)
    db.initialize()

    class RecommendingLLM(FakeChatLLM):
        async def chat(self, user_text, history, preferences):
            return "我推荐《晴天》或者《稻香》，都很适合现在听。"

    orch, player, _ = _build_orchestrator(db, llm=RecommendingLLM())
    response = await orch.handle("u1", "s1", "给我推荐几首歌")
    assert response.intent.type == IntentType.CHAT
    assert [track.name for track in response.tracks] == ["晴天", "稻香"]
    assert "1. 《晴天》" in response.reply
    assert "2. 《稻香》" in response.reply
    assert "播放第一首" in response.reply
    assert all(action[0] != "play" for action in player.actions)

    selected = await orch.handle("u1", "s1", "播放第二首")
    assert selected.intent.type == IntentType.PLAY
    assert "稻香" in selected.reply
    assert [action[0] for action in player.actions].count("play") == 1
    rows = db.fetchall("SELECT track_name FROM playback_history")
    assert [row["track_name"] for row in rows] == ["稻香"]


@pytest.mark.asyncio
async def test_multi_song_recommendation_asks_for_selection_on_generic_confirmation(
    temp_db_path: Path,
) -> None:
    db = Database(temp_db_path)
    db.initialize()

    class RecommendingLLM(FakeChatLLM):
        async def chat(self, user_text, history, preferences):
            return "我推荐《晴天》和《稻香》。"

    orch, player, _ = _build_orchestrator(db, llm=RecommendingLLM())
    await orch.handle("u1", "s1", "推荐几首歌")
    confirmation = await orch.handle("u1", "s1", "好")
    assert confirmation.intent.type == IntentType.CHAT
    assert "播放第一首" in confirmation.reply
    assert [track.name for track in confirmation.tracks] == ["晴天", "稻香"]
    assert all(action[0] != "play" for action in player.actions)


@pytest.mark.asyncio
async def test_direct_recommendation_is_not_replayed_after_an_unrelated_turn(
    temp_db_path: Path,
) -> None:
    db = Database(temp_db_path)
    db.initialize()

    class RecommendingLLM(FakeChatLLM):
        async def chat(self, user_text, history, preferences):
            if "推荐" in user_text:
                return "我推荐《晴天》。"
            return "我在这里。"

    orch, player, _ = _build_orchestrator(db, llm=RecommendingLLM())
    await orch.handle("u1", "s1", "推荐一首歌")
    await orch.handle("u1", "s1", "今天天气怎么样")
    after_change = await orch.handle("u1", "s1", "好")
    assert after_change.intent.type == IntentType.CHAT
    assert [action[0] for action in player.actions].count("play") == 1

@pytest.mark.asyncio
async def test_recommendation_skips_unresolved_candidates_instead_of_offering_them(
    temp_db_path: Path,
) -> None:
    """Generic recommendations only show songs already verified playable."""
    db = Database(temp_db_path)
    db.initialize()

    class RecommendingLLM(FakeChatLLM):
        async def chat(self, user_text, history, preferences):
            return (
                "我推荐你听听陈奕迅的《不存在》；"
                "或者周杰伦的《晴天》。"
            )

    orch, player, _ = _build_orchestrator(db, llm=RecommendingLLM())
    response = await orch.handle("u1", "s1", "给我推荐一首歌")

    assert response.tracks == []
    assert response.playback.current_track is not None
    assert response.playback.current_track.name == "晴天"
    assert response.reply == "正在播放：晴天"
    assert "不存在" not in response.reply
    assert "版权限制" not in response.reply
    assert [action[0] for action in player.actions].count("play") == 1


@pytest.mark.asyncio
async def test_recommendation_falls_back_to_a_playable_song_by_named_artist(
    temp_db_path: Path,
) -> None:
    """A generic recommendation should recover from an unavailable named song."""
    db = Database(temp_db_path)
    db.initialize()

    class RecommendingLLM(FakeChatLLM):
        async def chat(self, user_text, history, preferences):
            return "我推荐陈奕迅的《不存在》。"

    orch, player, _ = _build_orchestrator(db, llm=RecommendingLLM())
    response = await orch.handle("u1", "s1", "给我推荐一首歌")

    assert response.tracks == []
    assert response.playback.current_track is not None
    assert response.playback.current_track.name == "十年"
    assert response.reply == "正在播放：十年"
    assert "不存在" not in response.reply
    assert "版权限制" not in response.reply
    assert [action[0] for action in player.actions].count("play") == 1


@pytest.mark.asyncio
async def test_recent_recommendation_selection_survives_an_unrelated_turn(
    temp_db_path: Path,
) -> None:
    """“播放刚才第二首” resolves locally after the pending slot expires."""
    db = Database(temp_db_path)
    db.initialize()

    class RecommendingLLM(FakeChatLLM):
        async def chat(self, user_text, history, preferences):
            if "推荐" in user_text:
                return "我推荐《晴天》和《稻香》。"
            return "我在这里。"

    orch, player, _ = _build_orchestrator(db, llm=RecommendingLLM())
    await orch.handle("u1", "s1", "推荐几首歌")
    await orch.handle("u1", "s1", "今天天气怎么样")

    replay = await orch.handle("u1", "s1", "播放刚才第二首")

    assert replay.intent.type == IntentType.PLAY
    assert replay.playback.current_track is not None
    assert replay.playback.current_track.name == "稻香"
    assert replay.reply == "正在播放：稻香 - 周杰伦"
    assert [action[0] for action in player.actions].count("play") == 1


@pytest.mark.asyncio
async def test_recent_recommendation_selection_is_session_isolated(
    temp_db_path: Path,
) -> None:
    db = Database(temp_db_path)
    db.initialize()

    class RecommendingLLM(FakeChatLLM):
        async def chat(self, user_text, history, preferences):
            return "我推荐《晴天》和《稻香》。"

    orch, player, _ = _build_orchestrator(db, llm=RecommendingLLM())
    await orch.handle("u1", "s1", "推荐几首歌")

    missing = await orch.handle("u1", "s2", "播放刚才第二首")

    assert missing.intent.type == IntentType.CHAT
    assert "没有可供选择的刚才推荐" in missing.reply
    assert all(action[0] != "play" for action in player.actions)


@pytest.mark.asyncio
async def test_last_played_reference_uses_previous_different_track_and_is_session_scoped(
    temp_db_path: Path,
) -> None:
    db = Database(temp_db_path)
    db.initialize()
    orch, player, _ = _build_orchestrator(db)

    await orch.handle("u1", "s1", "播放晴天")
    await orch.handle("u1", "s1", "播放十年")
    previous = await orch.handle("u1", "s1", "播放刚才那首")
    missing = await orch.handle("u1", "s2", "播放刚才那首")

    assert previous.intent.type == IntentType.PLAY
    assert previous.playback.current_track is not None
    assert previous.playback.current_track.name == "晴天"
    assert missing.intent.type == IntentType.CHAT
    assert "还没有上一首不同的歌曲" in missing.reply
    assert [action[0] for action in player.actions].count("play") == 3
    rows = db.fetchall(
        "SELECT track_name, session_id FROM playback_history ORDER BY id"
    )
    assert [(row["track_name"], row["session_id"]) for row in rows] == [
        ("晴天", "s1"),
        ("十年", "s1"),
        ("晴天", "s1"),
    ]


@pytest.mark.asyncio
async def test_last_played_reference_does_not_repeat_the_only_current_track(
    temp_db_path: Path,
) -> None:
    db = Database(temp_db_path)
    db.initialize()
    orch, player, _ = _build_orchestrator(db)

    await orch.handle("u1", "s1", "播放晴天")
    response = await orch.handle("u1", "s1", "播放刚才那首")

    assert response.intent.type == IntentType.CHAT
    assert "还没有上一首不同的歌曲" in response.reply
    assert [action[0] for action in player.actions].count("play") == 1


@pytest.mark.asyncio
async def test_qualified_change_track_starts_a_new_recommendation_immediately(
    temp_db_path: Path,
) -> None:
    """A qualifier like “更轻快” retains local play semantics."""
    db = Database(temp_db_path)
    db.initialize()

    class RecommendingLLM(FakeChatLLM):
        async def chat(self, user_text, history, preferences):
            assert user_text == "换一首更轻快的"
            return "我推荐《稻香》。"

    orch, player, _ = _build_orchestrator(db, llm=RecommendingLLM())
    await orch.handle("u1", "s1", "播放晴天")

    changed = await orch.handle("u1", "s1", "换一首更轻快的")

    assert changed.intent.type == IntentType.PLAY
    assert changed.playback.current_track is not None
    assert changed.playback.current_track.name == "稻香"
    assert changed.reply.startswith("正在播放：稻香")
    assert [action[0] for action in player.actions].count("play") == 2


@pytest.mark.asyncio
async def test_similar_to_last_track_starts_a_local_change(
    temp_db_path: Path,
) -> None:
    """“来一首类似刚才那首的” is a local change, not a chat claim."""
    db = Database(temp_db_path)
    db.initialize()

    llm = ToolCallingLLM(
        [
            MusicToolCall(
                name="play_song", arguments={"query": "晴天", "track_name": "晴天"}
            ),
            MusicToolCall(name="browse_catalog", arguments={"category": "轻音乐"}),
            MusicToolCall(
                name="select_catalog_tracks",
                arguments={"refs": ["catalog-2", "catalog-1", "catalog-3"]},
            ),
        ]
    )
    orch, player, _ = _build_orchestrator(db, llm=llm)
    provider = orch._music._provider  # type: ignore[attr-defined]
    provider.recommendation_candidates = AsyncMock(  # type: ignore[method-assign]
        return_value=list(provider._catalog)
    )
    await orch.handle("u1", "s1", "播放晴天")

    changed = await orch.handle("u1", "s1", "来一首类似刚才那首的")

    assert changed.intent.type == IntentType.PLAY
    assert changed.playback.current_track is not None
    assert changed.playback.current_track.name == "稻香"
    assert changed.reply.startswith("正在播放：稻香")
    assert [action[0] for action in player.actions].count("play") == 2


@pytest.mark.asyncio
async def test_exclude_current_artist_recommends_a_verified_other_artist_before_playing(
    temp_db_path: Path,
) -> None:
    """“不要这个歌手” must not change playback until the user confirms."""
    db = Database(temp_db_path)
    db.initialize()

    class RecommendingLLM(FakeChatLLM):
        async def chat(self, user_text, history, preferences):
            assert user_text == "不要这个歌手"
            return "我推荐《稻香》或者《十年》。"

    orch, player, _ = _build_orchestrator(db, llm=RecommendingLLM())
    await orch.handle("u1", "s1", "播放晴天")

    recommended = await orch.handle("u1", "s1", "不要这个歌手")

    assert recommended.intent.type == IntentType.PLAY
    assert recommended.playback.current_track is not None
    assert recommended.playback.current_track.name == "晴天"
    assert [track.name for track in recommended.tracks] == ["十年"]
    assert recommended.reply == "我推荐《十年》- 陈奕迅，需要直接播放吗？"
    assert [action[0] for action in player.actions].count("play") == 1

    confirmed = await orch.handle("u1", "s1", "需要")

    assert confirmed.playback.current_track is not None
    assert confirmed.playback.current_track.name == "十年"
    assert confirmed.reply == "正在播放：十年 - 陈奕迅"
    assert [action[0] for action in player.actions].count("play") == 2


@pytest.mark.asyncio
async def test_exclude_current_author_recommends_before_playing(
    temp_db_path: Path,
) -> None:
    db = Database(temp_db_path)
    db.initialize()

    class RecommendingLLM(FakeChatLLM):
        async def chat(self, user_text, history, preferences):
            assert user_text == "不要这个作者的"
            return "我推荐《稻香》或者《十年》。"

    orch, player, _ = _build_orchestrator(db, llm=RecommendingLLM())
    await orch.handle("u1", "s1", "播放晴天")

    recommended = await orch.handle("u1", "s1", "不要这个作者的")

    assert recommended.intent.type == IntentType.PLAY
    assert recommended.playback.current_track is not None
    assert recommended.playback.current_track.name == "晴天"
    assert [track.name for track in recommended.tracks] == ["十年"]
    assert recommended.reply == "我推荐《十年》- 陈奕迅，需要直接播放吗？"
    assert [action[0] for action in player.actions].count("play") == 1


@pytest.mark.asyncio
async def test_exclude_current_artist_needs_a_current_track(
    temp_db_path: Path,
) -> None:
    db = Database(temp_db_path)
    db.initialize()
    orch, player, llm = _build_orchestrator(db)

    response = await orch.handle("u1", "s1", "不要这个歌手")

    assert response.intent.type == IntentType.PLAY
    assert "没有可供排除的歌手" in response.reply
    assert llm.calls == []
    assert all(action[0] != "play" for action in player.actions)


@pytest.mark.asyncio
async def test_exclude_current_artist_does_not_fall_back_to_same_artist(
    temp_db_path: Path,
) -> None:
    db = Database(temp_db_path)
    db.initialize()

    class RecommendingLLM(FakeChatLLM):
        async def chat(self, user_text, history, preferences):
            return "我推荐《稻香》。"

    orch, player, _ = _build_orchestrator(db, llm=RecommendingLLM())
    provider = orch._music._provider  # type: ignore[attr-defined]
    provider._catalog = provider._catalog[:2]
    await orch.handle("u1", "s1", "播放晴天")

    response = await orch.handle("u1", "s1", "不要这个歌手")

    assert response.intent.type == IntentType.PLAY
    assert "没找到其他歌手演唱的可播放歌曲" in response.reply
    assert response.playback.current_track is not None
    assert response.playback.current_track.name == "晴天"
    assert [action[0] for action in player.actions].count("play") == 1


@pytest.mark.asyncio
async def test_playback_statistics_are_based_on_successful_plays_and_user_scoped(
    temp_db_path: Path,
) -> None:
    db = Database(temp_db_path)
    db.initialize()
    orch, player, _ = _build_orchestrator(db)

    await orch.handle("u1", "s1", "播放晴天")
    await orch.handle("u1", "s2", "播放晴天")
    await orch.handle("u1", "s1", "播放十年")
    await orch.handle("u2", "s3", "播放十年")

    response = await orch.handle("u1", "s1", "最常听的歌手")

    assert response.intent.type == IntentType.SHOW_PLAYBACK_STATS
    assert response.reply == (
        "根据 3 次实际播放记录：\n"
        "最常听的歌手：周杰伦（2 次）；陈奕迅（1 次）\n"
        "最常播放的歌曲：《晴天》- 周杰伦（2 次）；《十年》- 陈奕迅（1 次）"
    )
    assert [action[0] for action in player.actions].count("play") == 4


@pytest.mark.asyncio
async def test_playback_statistics_do_not_create_preferences_or_play(temp_db_path: Path) -> None:
    db = Database(temp_db_path)
    db.initialize()
    orch, player, _ = _build_orchestrator(db)

    response = await orch.handle("u1", "s1", "播放统计")

    assert response.intent.type == IntentType.SHOW_PLAYBACK_STATS
    assert response.reply == "你还没有可统计的播放记录。"
    assert PreferenceRepository(db).list_for_user("u1") == []
    assert all(action[0] != "play" for action in player.actions)


@pytest.mark.asyncio
async def test_session_summary_preserves_old_context_and_keeps_recent_turns_raw(
    temp_db_path: Path,
) -> None:
    db = Database(temp_db_path)
    db.initialize()
    llm = FakeChatLLM()
    service = MusicService(
        provider=MockMusicProvider(playable_url="http://example/audio.mp3"),
        player=FakePlayer(),
        default_volume=60,
    )
    orch = Orchestrator(
        router=IntentRouter(),
        music_service=service,
        conversation_repo=ConversationRepository(db),
        preference_repo=PreferenceRepository(db),
        playback_history_repo=PlaybackHistoryRepository(db),
        session_summary_repo=SessionSummaryRepository(db),
        llm=llm,
        max_context_messages=2,
    )

    await orch.handle("u1", "s1", "我想听安静一点的歌")
    await orch.handle("u1", "s1", "最好是中文歌")
    await orch.handle("u1", "s1", "我还想聊这个")
    summary_before_fourth_turn = SessionSummaryRepository(db).get("u1", "s1")
    assert summary_before_fourth_turn is not None
    assert "我想听安静一点的歌" in summary_before_fourth_turn["summary"]

    # A local recap is produced after a turn completes, so it is first
    # available to the next LLM call rather than retroactively changing the
    # already-sent third call.
    await orch.handle("u1", "s1", "再说一点")

    fourth_call_history = llm.calls[-1]["history"]
    assert fourth_call_history[0] == {
        "role": "user",
        "content": f"[本地会话摘要]\n{summary_before_fourth_turn['summary']}",
    }
    assert {entry["content"] for entry in fourth_call_history[1:]} == {
        "我还想聊这个",
        "我在这里陪着你，想听点什么？",
    }


@pytest.mark.asyncio
async def test_session_summary_and_raw_history_are_user_and_session_scoped(
    temp_db_path: Path,
) -> None:
    db = Database(temp_db_path)
    db.initialize()
    llm = FakeChatLLM()
    service = MusicService(
        provider=MockMusicProvider(playable_url="http://example/audio.mp3"),
        player=FakePlayer(),
        default_volume=60,
    )
    orch = Orchestrator(
        router=IntentRouter(),
        music_service=service,
        conversation_repo=ConversationRepository(db),
        preference_repo=PreferenceRepository(db),
        playback_history_repo=PlaybackHistoryRepository(db),
        session_summary_repo=SessionSummaryRepository(db),
        llm=llm,
        max_context_messages=1,
    )

    await orch.handle("u1", "shared", "u1 的旧消息")
    await orch.handle("u1", "shared", "u1 的新消息")
    await orch.handle("u2", "shared", "u2 的消息")

    u2_history = llm.calls[-1]["history"]
    assert all("u1" not in entry["content"] for entry in u2_history)
    u2_summary = SessionSummaryRepository(db).get("u2", "shared")
    assert u2_summary is not None
    assert "u2 的消息" in u2_summary["summary"]
    assert "u1" not in u2_summary["summary"]
    u1_summary = SessionSummaryRepository(db).get("u1", "shared")
    assert u1_summary is not None
    assert "u1 的旧消息" in u1_summary["summary"]


@pytest.mark.asyncio
async def test_explicit_preference_query_returns_only_saved_user_preferences(
    temp_db_path: Path,
) -> None:
    db = Database(temp_db_path)
    db.initialize()
    orch, player, llm = _build_orchestrator(db)
    preferences = PreferenceRepository(db)
    preferences.upsert("u1", "artist", "周杰伦", "like")
    preferences.upsert("u1", "genre", "摇滚", "dislike")
    preferences.upsert("u2", "artist", "陈奕迅", "like")

    response = await orch.handle("u1", "s1", "你记得我喜欢什么吗")

    assert response.intent.type == IntentType.SHOW_PREFERENCES
    assert response.reply == "我记住的音乐偏好：\n喜欢：周杰伦\n不喜欢：摇滚"
    assert llm.calls == []
    assert all(action[0] != "play" for action in player.actions)


@pytest.mark.asyncio
async def test_explicit_preference_query_explains_when_no_memory_exists(
    temp_db_path: Path,
) -> None:
    db = Database(temp_db_path)
    db.initialize()
    orch, player, llm = _build_orchestrator(db)

    response = await orch.handle("u1", "s1", "我的偏好是什么")

    assert response.intent.type == IntentType.SHOW_PREFERENCES
    assert "还没有记住你的音乐偏好" in response.reply
    assert llm.calls == []
    assert all(action[0] != "play" for action in player.actions)


@pytest.mark.asyncio
async def test_durable_preference_statement_is_saved_without_an_explicit_remember_verb(
    temp_db_path: Path,
) -> None:
    db = Database(temp_db_path)
    db.initialize()
    orch, player, llm = _build_orchestrator(db)

    response = await orch.handle("u1", "s1", "我平时爱听民谣")

    assert response.intent.type == IntentType.REMEMBER_PREFERENCE
    assert response.reply == "记住了，你喜欢民谣。"
    assert PreferenceRepository(db).list_for_user("u1") == [
        {"kind": "genre", "value": "民谣", "sentiment": "like"}
    ]
    assert llm.calls == []
    assert all(action[0] != "play" for action in player.actions)


@pytest.mark.asyncio
async def test_voice_style_change_track_without_yi_is_played_immediately(
    temp_db_path: Path,
) -> None:
    """“换首更轻快的” must not fall through to a confirmation recommendation."""
    db = Database(temp_db_path)
    db.initialize()

    class RecommendingLLM(FakeChatLLM):
        async def chat(self, user_text, history, preferences):
            assert user_text == "换首更轻快的"
            return "我推荐《晴天》；或者《稻香》也适合。"

    orch, player, _ = _build_orchestrator(db, llm=RecommendingLLM())
    await orch.handle("u1", "s1", "播放晴天")

    changed = await orch.handle("u1", "s1", "换首更轻快的")

    assert changed.intent.type == IntentType.PLAY
    assert changed.playback.current_track is not None
    assert changed.playback.current_track.name == "稻香"
    assert changed.reply == "正在播放：稻香 - 周杰伦"
    assert "需要直接播放吗" not in changed.reply
    assert [action[0] for action in player.actions].count("play") == 2


@pytest.mark.asyncio
async def test_plural_recommendation_supplements_a_single_llm_title(
    temp_db_path: Path,
) -> None:
    """“推荐几首歌” remains a selectable list when the model names one song."""
    db = Database(temp_db_path)
    db.initialize()

    class RecommendingLLM(FakeChatLLM):
        async def chat(self, user_text, history, preferences):
            assert user_text == "给我推荐几首歌"
            return "我推荐周杰伦的《晴天》。"

    orch, player, _ = _build_orchestrator(db, llm=RecommendingLLM())
    response = await orch.handle("u1", "s1", "给我推荐几首歌")

    assert [track.name for track in response.tracks] == ["晴天", "稻香"]
    assert "1. 《晴天》- 周杰伦" in response.reply
    assert "2. 《稻香》- 周杰伦" in response.reply
    assert "播放第一首" in response.reply
    assert all(action[0] != "play" for action in player.actions)


@pytest.mark.asyncio
async def test_recommendation_list_remains_selectable_after_first_selection(
    temp_db_path: Path,
) -> None:
    """Every ordinal keeps targeting the last recommendation list in-session."""
    db = Database(temp_db_path)
    db.initialize()

    class RecommendingLLM(FakeChatLLM):
        async def chat(self, user_text, history, preferences):
            assert user_text == "给我推荐几首歌"
            return "我推荐《晴天》、《稻香》和《十年》。"

    orch, player, _ = _build_orchestrator(db, llm=RecommendingLLM())
    await orch.handle("u1", "s1", "给我推荐几首歌")

    second = await orch.handle("u1", "s1", "播放第二首")
    first = await orch.handle("u1", "s1", "播放第一首")
    third = await orch.handle("u1", "s1", "播放第三首")
    third_reference = await orch.handle("u1", "s1", "播放刚才第三首")

    assert second.playback.current_track is not None
    assert second.playback.current_track.name == "稻香"
    assert first.playback.current_track is not None
    assert first.playback.current_track.name == "晴天"
    assert third.playback.current_track is not None
    assert third.playback.current_track.name == "十年"
    assert third_reference.playback.current_track is not None
    assert third_reference.playback.current_track.name == "十年"
    assert [action[0] for action in player.actions].count("play") == 4


@pytest.mark.asyncio
async def test_new_search_replaces_recent_recommendation_ordinal_context(
    temp_db_path: Path,
) -> None:
    """An explicit search makes subsequent bare ordinals select its results."""
    db = Database(temp_db_path)
    db.initialize()

    class RecommendingLLM(FakeChatLLM):
        async def chat(self, user_text, history, preferences):
            return "我推荐《晴天》和《稻香》。"

    orch, player, _ = _build_orchestrator(db, llm=RecommendingLLM())
    await orch.handle("u1", "s1", "给我推荐几首歌")
    await orch.handle("u1", "s1", "搜索陈奕迅")

    selected = await orch.handle("u1", "s1", "播放第一首")

    assert selected.playback.current_track is not None
    assert selected.playback.current_track.name == "十年"
    assert [action[0] for action in player.actions].count("play") == 1


@pytest.mark.asyncio
async def test_tagged_recommendation_prefers_curated_tracks_over_llm(
    temp_db_path: Path,
) -> None:
    """A style request uses local curated candidates before Gemini text."""
    from unittest.mock import AsyncMock

    from app.schemas import TrackDTO

    db = Database(temp_db_path)
    db.initialize()
    orch, _, llm = _build_orchestrator(db, llm=FakeChatLLM("我推荐《别的歌》。"))
    provider = orch._music._provider  # type: ignore[attr-defined]
    provider.recommendation_candidates = AsyncMock(  # type: ignore[method-assign]
        return_value=[
            TrackDTO(id="curated-1", name="华语精选", artists=["歌手甲"]),
        ]
    )
    provider.get_playable_url = AsyncMock(  # type: ignore[method-assign]
        return_value="http://example/audio.mp3"
    )

    response = await orch.handle("u1", "s1", "推荐一首华语流行音乐")

    assert response.reply == "正在播放：华语精选"
    assert response.playback.current_track is not None
    assert response.playback.current_track.name == "华语精选"
    assert response.tracks == []
    provider.recommendation_candidates.assert_awaited_once_with("华语", limit=12)
    assert llm.calls == []


@pytest.mark.asyncio
async def test_compound_durable_preference_saves_then_recommends_from_its_tag(
    temp_db_path: Path,
) -> None:
    """“我平时喜欢听民谣，推荐一首歌” completes both local actions."""
    from unittest.mock import AsyncMock

    from app.schemas import TrackDTO

    db = Database(temp_db_path)
    db.initialize()
    orch, _, llm = _build_orchestrator(db, llm=FakeChatLLM("不应调用"))
    provider = orch._music._provider  # type: ignore[attr-defined]
    provider.recommendation_candidates = AsyncMock(  # type: ignore[method-assign]
        return_value=[TrackDTO(id="folk-1", name="民谣候选", artists=["歌手乙"])]
    )
    provider.get_playable_url = AsyncMock(  # type: ignore[method-assign]
        return_value="http://example/audio.mp3"
    )

    response = await orch.handle("u1", "s1", "我平时喜欢听民谣，推荐一首歌")

    assert response.reply == "正在播放：民谣候选"
    assert response.playback.current_track is not None
    assert response.playback.current_track.name == "民谣候选"
    provider.recommendation_candidates.assert_awaited_once_with("民谣", limit=12)
    assert llm.calls == []
    assert db.fetchone(
        "SELECT value FROM preferences WHERE user_id = ? AND value = ?", ("u1", "民谣")
    )
