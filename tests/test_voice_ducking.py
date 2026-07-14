"""Tests for TTS ducking logic in the voice CLI assistant loop.

All tests use fakes/mocks; no real TTS model, no real audio playback,
no real MPV.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from app import voice_cli as vc
from app.config import Settings


def _settings(**overrides) -> Settings:
    base = dict(
        database_path="/tmp/duck_test.db",
        llm_provider="fake",
        gemini_api_key="",
        gemini_model="",
        music_provider="mock",
        music_api_base_url="http://x",
        music_api_timeout_seconds=1.0,
        player_backend="mpv",
        mpv_binary="mpv",
        mpv_socket_dir="/tmp",
        default_volume=60,
        max_context_messages=12,
        max_search_results=10,
        voice_input_device=None,
        voice_capture_sample_rate=24000,
        voice_asr_sample_rate=16000,
        voice_channels=1,
        voice_record_seconds=1.0,
        voice_vad_model="fsmn-vad",
        voice_asr_model="iic/SenseVoiceSmall",
        voice_asr_device="cpu",
        voice_language="zh",
        voice_vad_padding_ms=200,
        voice_tts_model="dummy",
        voice_tts_speaker="Serena",
        voice_tts_speed=1.0,
        voice_ducking_volume=20,
    )
    base.update(overrides)
    return Settings(**base)


class _FakeTTS:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def synthesize(self, text: str, output_path) -> float:
        self.calls.append(text)
        import struct
        import wave
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(p), "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(24000)
            f.writeframes(struct.pack("<100h", *([0] * 100)))
        return 0.001


class _FakeAudioPlayer:
    def __init__(self) -> None:
        self.played: list[Path] = []
        self.should_fail: bool = False

    def play_wav(self, path) -> None:
        if self.should_fail:
            raise RuntimeError("playback boom")
        self.played.append(Path(path))


class _FakeMusicService:
    """Minimal music service with snapshot_dto + set_volume."""

    def __init__(self, *, status: str = "playing", volume: int = 60) -> None:
        self._status = status
        self._volume = volume
        self.set_volume_calls: list[int] = []

    async def snapshot_dto(self, session_id: str) -> Any:
        return MagicMock(status=self._status, volume=self._volume)

    async def set_volume(self, session_id: str, volume: int) -> Any:
        self.set_volume_calls.append(volume)
        self._volume = volume
        return MagicMock(reply=f"音量 {volume}", playback=MagicMock(volume=volume))


# ---------------------------------------------------------------- ducking


@pytest.mark.asyncio
async def test_ducking_lowers_volume_before_tts_and_restores_after() -> None:
    music = _FakeMusicService(status="playing", volume=60)
    tts = _FakeTTS()
    player = _FakeAudioPlayer()
    runtime = MagicMock()
    runtime.orchestrator.music_service = music

    await vc._speak_reply(
        response_reply="正在播放晴天",
        runtime=runtime,
        session_id="s1",
        settings=_settings(
            voice_ducking_volume=20,
            voice_bluetooth_restore_delay=0.0,  # no sleep
        ),
        tts_synthesizer=tts,
        audio_player=player,
    )

    assert len(tts.calls) == 1
    assert tts.calls[0] == "正在播放晴天"
    assert len(player.played) == 1
    # Ducking: volume lowered to 20, then restored to 60.
    assert music.set_volume_calls == [20, 60]


@pytest.mark.asyncio
async def test_ducking_bluetooth_restore_delay_observes_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The configured voice_bluetooth_restore_delay is taken via
    ``asyncio.sleep`` between ``play_wav`` returning and the volume
    restore call.
    """
    music = _FakeMusicService(status="playing", volume=60)
    tts = _FakeTTS()
    player = _FakeAudioPlayer()
    runtime = MagicMock()
    runtime.orchestrator.music_service = music

    sleeps: list[float] = []
    real_sleep = asyncio.sleep

    async def _spy_sleep(value: float):
        sleeps.append(value)
        await real_sleep(0)  # skip the real delay for test speed

    monkeypatch.setattr(asyncio, "sleep", _spy_sleep)

    await vc._speak_reply(
        response_reply="测试",
        runtime=runtime,
        session_id="s1",
        settings=_settings(
            voice_ducking_volume=20,
            voice_bluetooth_restore_delay=0.3,
        ),
        tts_synthesizer=tts,
        audio_player=player,
    )

    # The delay was taken between playback and volume restore.
    assert 0.3 in sleeps
    # Volume was still lowered then restored after the delay.
    assert music.set_volume_calls == [20, 60]


@pytest.mark.asyncio
async def test_ducking_bluetooth_restore_delay_runs_on_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even when ``play_wav`` raises, the bluetooth delay + volume
    restore still execute inside ``finally``.
    """
    music = _FakeMusicService(status="playing", volume=60)
    tts = _FakeTTS()
    player = _FakeAudioPlayer()
    player.should_fail = True
    runtime = MagicMock()
    runtime.orchestrator.music_service = music

    sleeps: list[float] = []
    real_sleep = asyncio.sleep

    async def _spy_sleep(value: float):
        sleeps.append(value)
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", _spy_sleep)

    await vc._speak_reply(
        response_reply="测试",
        runtime=runtime,
        session_id="s1",
        settings=_settings(
            voice_ducking_volume=20,
            voice_bluetooth_restore_delay=0.3,
        ),
        tts_synthesizer=tts,
        audio_player=player,
    )

    # The delay was still taken even though playback failed.
    assert 0.3 in sleeps
    # And the volume was still restored to 60.
    assert music.set_volume_calls == [20, 60]


@pytest.mark.asyncio
async def test_ducking_not_triggered_when_idle() -> None:
    music = _FakeMusicService(status="idle", volume=60)
    tts = _FakeTTS()
    player = _FakeAudioPlayer()
    runtime = MagicMock()
    runtime.orchestrator.music_service = music

    await vc._speak_reply(
        response_reply="你好",
        runtime=runtime,
        session_id="s1",
        settings=_settings(voice_ducking_volume=20),
        tts_synthesizer=tts,
        audio_player=player,
    )

    assert len(tts.calls) == 1
    assert len(player.played) == 1
    # No volume adjustments because status is idle.
    assert music.set_volume_calls == []


@pytest.mark.asyncio
async def test_ducking_not_triggered_when_paused() -> None:
    music = _FakeMusicService(status="paused", volume=60)
    tts = _FakeTTS()
    player = _FakeAudioPlayer()
    runtime = MagicMock()
    runtime.orchestrator.music_service = music

    await vc._speak_reply(
        response_reply="已暂停",
        runtime=runtime,
        session_id="s1",
        settings=_settings(voice_ducking_volume=20),
        tts_synthesizer=tts,
        audio_player=player,
    )

    assert music.set_volume_calls == []


@pytest.mark.asyncio
async def test_ducking_restores_volume_even_if_playback_fails() -> None:
    music = _FakeMusicService(status="playing", volume=60)
    tts = _FakeTTS()
    player = _FakeAudioPlayer()
    player.should_fail = True
    runtime = MagicMock()
    runtime.orchestrator.music_service = music

    await vc._speak_reply(
        response_reply="测试",
        runtime=runtime,
        session_id="s1",
        settings=_settings(voice_ducking_volume=20),
        tts_synthesizer=tts,
        audio_player=player,
    )

    # TTS synthesised successfully but playback failed.
    assert len(tts.calls) == 1
    assert len(player.played) == 0
    # Volume was ducked to 20 and then restored to 60 despite failure.
    assert music.set_volume_calls == [20, 60]


@pytest.mark.asyncio
async def test_ducking_skips_when_volume_already_at_target() -> None:
    music = _FakeMusicService(status="playing", volume=20)
    tts = _FakeTTS()
    player = _FakeAudioPlayer()
    runtime = MagicMock()
    runtime.orchestrator.music_service = music

    await vc._speak_reply(
        response_reply="测试",
        runtime=runtime,
        session_id="s1",
        settings=_settings(voice_ducking_volume=20),
        tts_synthesizer=tts,
        audio_player=player,
    )

    # Current volume is already 20 == ducking target; no adjustment.
    assert music.set_volume_calls == []


@pytest.mark.asyncio
async def test_ducking_restores_when_tts_synthesis_fails() -> None:
    music = _FakeMusicService(status="playing", volume=60)
    tts = MagicMock()
    from app.voice.errors import VoiceTTSFailure
    tts.synthesize.side_effect = VoiceTTSFailure("model down")
    player = _FakeAudioPlayer()
    runtime = MagicMock()
    runtime.orchestrator.music_service = music

    await vc._speak_reply(
        response_reply="测试",
        runtime=runtime,
        session_id="s1",
        settings=_settings(voice_ducking_volume=20),
        tts_synthesizer=tts,
        audio_player=player,
    )

    # TTS failed; playback was never attempted.
    assert len(player.played) == 0
    # Ducking starts only once there is a synthesized clip ready to play, so
    # a synthesis failure leaves background music untouched.
    assert music.set_volume_calls == []


@pytest.mark.asyncio
async def test_tts_temp_file_cleaned_up_after_success() -> None:
    music = _FakeMusicService(status="idle")
    tts = _FakeTTS()
    player = _FakeAudioPlayer()
    runtime = MagicMock()
    runtime.orchestrator.music_service = music

    captured_paths: list[Path] = []

    original_play = player.play_wav

    def _spy_play(path) -> None:
        captured_paths.append(Path(path))
        assert Path(path).exists(), "wav should exist during playback"
        original_play(path)

    player.play_wav = _spy_play  # type: ignore[assignment]

    await vc._speak_reply(
        response_reply="测试",
        runtime=runtime,
        session_id="s1",
        settings=_settings(),
        tts_synthesizer=tts,
        audio_player=player,
    )

    # After _speak_reply returns, the temp wav has been deleted.
    for p in captured_paths:
        assert not p.exists(), f"temp wav was not cleaned up: {p}"


@pytest.mark.asyncio
async def test_tts_temp_file_cleaned_up_after_failure() -> None:
    music = _FakeMusicService(status="idle")
    tts = MagicMock()
    from app.voice.errors import VoiceTTSFailure
    tts.synthesize.side_effect = VoiceTTSFailure("fail")
    player = _FakeAudioPlayer()
    runtime = MagicMock()
    runtime.orchestrator.music_service = music

    await vc._speak_reply(
        response_reply="测试",
        runtime=runtime,
        session_id="s1",
        settings=_settings(),
        tts_synthesizer=tts,
        audio_player=player,
    )

    # No wav was produced so nothing to clean, but the temp dir was
    # still entered and exited cleanly (no exception leaked).
    assert len(player.played) == 0

@pytest.mark.asyncio
async def test_successful_playback_reply_waits_until_tts_has_finished() -> None:
    """A successful music-start reply owns a pause/resume around its full
    TTS turn, so music cannot overlap speech.
    """
    from app.schemas import Intent, IntentType

    events: list[str] = []

    class _CoordinatedMusic(_FakeMusicService):
        async def pause_for_voice_reply(self, session_id: str) -> bool:
            events.append("music-pause")
            self._status = "paused"
            return True

        async def resume_after_voice_reply(self, session_id: str) -> bool:
            events.append("music-resume")
            self._status = "playing"
            return True

    class _EventTTS(_FakeTTS):
        def synthesize(self, text: str, output_path) -> float:
            events.append("tts-synthesize")
            return super().synthesize(text, output_path)

    class _EventAudio(_FakeAudioPlayer):
        def play_wav(self, path) -> None:
            events.append("tts-play")
            super().play_wav(path)

    music = _CoordinatedMusic(status="playing")
    runtime = MagicMock()
    runtime.orchestrator.music_service = music
    runtime.orchestrator.handle = AsyncMock(
        return_value=MagicMock(
            reply="正在播放：晴天 - 周杰伦",
            intent=Intent(type=IntentType.PLAY),
            playback=MagicMock(status="playing"),
        )
    )

    await vc._handle_assistant_text(
        runtime,
        _settings(voice_bluetooth_restore_delay=0.0),
        "u1",
        "s1",
        "播放晴天",
        capture_asr_seconds=0.0,
        turn_started=0.0,
        tts_synthesizer=_EventTTS(),
        audio_player=_EventAudio(),
    )

    assert events == ["music-pause", "tts-synthesize", "tts-play", "music-resume"]


@pytest.mark.asyncio
async def test_failed_play_reply_does_not_pause_existing_music() -> None:
    """A PLAY intent alone is insufficient: only the local success reply
    should delay music for speech.
    """
    from app.schemas import Intent, IntentType

    music = _FakeMusicService(status="playing")
    music.pause_for_voice_reply = AsyncMock(return_value=True)
    runtime = MagicMock()
    runtime.orchestrator.music_service = music
    response = MagicMock(
        reply="没有找到这首歌。",
        intent=Intent(type=IntentType.PLAY),
        playback=MagicMock(status="playing"),
    )

    assert await vc._pause_started_music_for_speech(response, runtime, "s1") is False
    music.pause_for_voice_reply.assert_not_awaited()
