"""Concurrency tests for continuous-mode reply interruption."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.config import get_settings
from app.voice import NoSpeechDetected
from app.voice.models import TranscriptionResult
from app.voice_cli import _BargeInMonitor, _continuous_turn, _speak_reply


class _IdleMusic:
    def __init__(self) -> None:
        self.snapshot_dto = AsyncMock(
            return_value=SimpleNamespace(status="idle", volume=60)
        )
        self.set_volume = AsyncMock()


def _runtime():
    return SimpleNamespace(
        orchestrator=SimpleNamespace(music_service=_IdleMusic())
    )


@pytest.mark.asyncio
async def test_confirmed_near_speech_cancels_tts_and_preserves_capture() -> None:
    class _Pipeline:
        async def capture_and_transcribe(self, _duration, **kwargs):
            kwargs["on_endpoint_speech_started"]()
            return TranscriptionResult.from_raw(
                "暂停", text="暂停", inference_seconds=0.0
            )

    consumed: list[str] = []

    class _TTS:
        sample_rate = 32000

        def stream_pcm(self, _text):
            consumed.append("first")
            yield b"\x00\x00"
            consumed.append("second")
            yield b"\x01\x00"

    class _Player:
        def play_pcm_stream(self, chunks, *, cancel_event, **_kwargs):
            assert cancel_event.is_set()
            return False

    settings = get_settings().model_copy(
        update={"voice_bluetooth_restore_delay": 0}
    )
    monitor = _BargeInMonitor(_Pipeline(), settings)

    await _speak_reply(
        response_reply="这是一段较长回复",
        runtime=_runtime(),
        session_id="s1",
        settings=settings,
        tts_synthesizer=_TTS(),
        audio_player=_Player(),
        barge_in_monitor=monitor,
    )

    result = await monitor.finish()
    assert result.text == "暂停"
    assert consumed == ["first"]


@pytest.mark.asyncio
async def test_natural_tts_completion_stops_background_capture() -> None:
    class _Pipeline:
        async def capture_and_transcribe(self, _duration, **kwargs):
            stop_event = kwargs["endpoint_stop_event"]
            while not stop_event.is_set():
                await asyncio.sleep(0)
            raise NoSpeechDetected("reply ended without near speech")

    class _TTS:
        sample_rate = 32000

        def stream_pcm(self, _text):
            yield b"\x00\x00"

    class _Player:
        def play_pcm_stream(self, chunks, **_kwargs):
            list(chunks)
            return True

    settings = get_settings().model_copy(
        update={"voice_bluetooth_restore_delay": 0}
    )
    monitor = _BargeInMonitor(_Pipeline(), settings)

    await _speak_reply(
        response_reply="正常结束",
        runtime=_runtime(),
        session_id="s1",
        settings=settings,
        tts_synthesizer=_TTS(),
        audio_player=_Player(),
        barge_in_monitor=monitor,
    )

    assert await monitor.finish() is None
    assert monitor.cancel_event.is_set() is False


@pytest.mark.asyncio
async def test_continuous_turn_processes_interruption_as_exactly_one_next_turn() -> None:
    class _Pipeline:
        last_endpoint_speech_detected = True
        last_recording_path = None
        last_timing = None

        def __init__(self) -> None:
            self.calls = 0

        async def capture_and_transcribe(self, _duration, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return TranscriptionResult.from_raw("你好", text="你好", inference_seconds=0)
            if self.calls == 2:
                kwargs["on_endpoint_speech_started"]()
                return TranscriptionResult.from_raw("暂停", text="暂停", inference_seconds=0)
            while not kwargs["endpoint_stop_event"].is_set():
                await asyncio.sleep(0)
            raise NoSpeechDetected("second reply completed")

    class _TTS:
        sample_rate = 32000

        def stream_pcm(self, text):
            yield text.encode()

    class _Player:
        def __init__(self) -> None:
            self.calls = 0

        def play_pcm_stream(self, chunks, *, cancel_event=None, **_kwargs):
            self.calls += 1
            if self.calls == 1:
                while not cancel_event.is_set():
                    pass
                return False
            list(chunks)
            return True

    music = _IdleMusic()
    music.pause_for_voice_reply = AsyncMock(return_value=False)
    music.resume_after_voice_reply = AsyncMock()
    orchestrator = SimpleNamespace(
        music_service=music,
        handle=AsyncMock(
            side_effect=[
                SimpleNamespace(reply="第一段回复", intent=None, playback=None),
                SimpleNamespace(reply="已暂停", intent=None, playback=None),
            ]
        ),
    )
    runtime = SimpleNamespace(orchestrator=orchestrator, audio_coordinator=object())
    pipeline = _Pipeline()
    player = _Player()
    settings = get_settings().model_copy(update={"voice_bluetooth_restore_delay": 0})

    assert await _continuous_turn(
        pipeline,
        runtime,
        settings,
        "u1",
        "s1",
        tts_synthesizer=_TTS(),
        audio_player=player,
    )

    assert orchestrator.handle.await_args_list[0].args == ("u1", "s1", "你好")
    assert orchestrator.handle.await_args_list[1].args == ("u1", "s1", "暂停")
    assert orchestrator.handle.await_count == 2
    assert pipeline.calls == 3
    assert player.calls == 2
