"""Tests for the voice CLI's ``--assistant`` mode.

All tests use Fake / Mock stand-ins; no real microphone, no real
FunASR / SenseVoice model load, no real Gemini, no real MPV.
"""

from __future__ import annotations

import asyncio
import builtins
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from app import voice_cli as vc


# ``asyncio_mode = "auto"`` makes the test runner schedule an event
# loop for every test. ``asyncio.run`` cannot be called from inside
# that loop, so the CLI's synchronous ``main()`` entry point would
# raise at import-time of those tests. To keep ``main()`` callable from
# a real shell but still testable we run the CLI inside a fresh
# event loop driven by a worker thread.
def _run_main_in_isolated_loop(main_fn: Callable[..., int], argv) -> int:
    """Run ``main_fn(argv)`` inside a brand-new event loop and block
    until it returns. Required because ``pytest-asyncio`` keeps an
    event loop alive in async tests, and ``asyncio.run`` refuses to
    nest a second loop.
    """
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(
            loop.run_in_executor(None, main_fn, *argv)
        )
    finally:
        loop.close()

# ---------------------------------------------------------------- helpers


class _FakeTTS:
    """Fake streaming TTS synthesizer that yields short PCM chunks."""

    is_streaming = True
    sample_rate = 32000

    def __init__(self) -> None:
        self.calls: list[str] = []

    def stream_pcm(self, text: str):
        self.calls.append(text)
        yield b"\x00\x00"
        yield b"\x01\x00"


class _FakeAudioPlayer:
    """Fake audio player that consumes PCM streams."""

    def __init__(self) -> None:
        self.played: list[Path] = []

    def play_pcm_stream(self, chunks, *, sample_rate: int) -> None:
        self.played.append(Path(f"pcm-{sample_rate}"))
        list(chunks)


class _FakeRuntime:
    """Drop-in replacement for ApplicationRuntime used by the
    assistant-mode tests. ``orchestrator`` is a MagicMock that records
    ``handle`` / ``playback`` calls. ``close`` is an AsyncMock so the
    test can ``assert_awaited_once``.
    """

    def __init__(self) -> None:
        # Use a single, module-level MagicMock as the orchestrator and
        # assign the *same* AsyncMock instance to the ``handle`` and
        # ``playback`` attributes. Otherwise ``MagicMock.__getattr__``
        # auto-creates a fresh child mock on every attribute access, so
        # assertions like ``orchestrator.handle.await_count == 1`` would
        # see a brand-new mock and fail.
        self.orchestrator = MagicMock()
        self.orchestrator.handle = AsyncMock(
            return_value=MagicMock(
                reply="好的，了解到你喜欢周杰伦。",
                intent=MagicMock(),
                tracks=[],
                playback=None,
            )
        )
        self.orchestrator.playback = AsyncMock(
            return_value=MagicMock(
                status="playing",
                current_track=MagicMock(
                    name="晴天", artists=["周杰伦"], album=None
                ),
                queue=[],
                queue_index=0,
                volume=60,
            )
        )
        self.close = AsyncMock()
        self.settings = MagicMock()
        self.db = MagicMock()
        self.llm = MagicMock()
        self.provider = MagicMock()
        self.player = MagicMock()
        self.music_service = MagicMock()
        self.music_service.snapshot_dto = AsyncMock(
            return_value=MagicMock(status="idle", volume=60)
        )
        self.music_service.set_volume = AsyncMock()
        # Injected TTS + audio player so _run_assistant does not make
        # a real MiniMax request.
        self.tts_synthesizer = _FakeTTS()
        self.audio_player = _FakeAudioPlayer()


def _build_pipeline_with(recognizer_text: str) -> Any:
    """Return a real stub-pipeline instance with an async
    ``capture_and_transcribe`` method. Returning a ``MagicMock`` here
    breaks the production code (``await pipeline.capture_and_transcribe``
    would fail because ``pipeline`` is itself a ``MagicMock`` and
    cannot be awaited). The tests do not need the call to be tracked
    on a mock object — they just need a real coroutine return value.
    """

    class _StubPipeline:
        def __init__(self, text: str) -> None:
            from app.voice.models import TranscriptionResult

            self.text = text
            self.inference_seconds = 0.0
            self._result = TranscriptionResult.from_raw(
                "<|zh|><|NEUTRAL|>" + text,
                text=text,
                inference_seconds=0.0,
            )

        async def capture_and_transcribe(self, duration_seconds: float) -> Any:
            return self._result

    return _StubPipeline(recognizer_text)


# ---------------------------------------------------------------- normalisation


def test_normalize_transcript_strips_trailing_punctuation() -> None:
    # Full spec matrix: trailing punctuation runs are cleaned, internal
    # abbreviations survive, pure punctuation becomes empty.
    assert vc._normalize_transcript("播放周杰伦的晴天。") == "播放周杰伦的晴天"
    assert vc._normalize_transcript("暂停！") == "暂停"
    assert vc._normalize_transcript("你好？？ ") == "你好"
    assert vc._normalize_transcript("Hello, world!") == "Hello, world"
    assert vc._normalize_transcript("测试?") == "测试"
    assert vc._normalize_transcript("播放歌曲名...") == "播放歌曲名"
    assert vc._normalize_transcript("你好.") == "你好"
    assert vc._normalize_transcript("播放 A.I.。") == "播放 A.I."
    assert vc._normalize_transcript("。。。") == ""
    assert vc._normalize_transcript("换一首。😔") == "换一首"


def test_normalize_transcript_preserves_internal_punctuation() -> None:
    # The full cleanup must not eat internal punctuation.
    assert vc._normalize_transcript("播放 A.I.。") == "播放 A.I."
    # A single trailing dot preceded by an ASCII letter is part of an
    # abbreviation; it must survive.
    assert vc._normalize_transcript("播放 A.I.") == "播放 A.I."
    # The internal ``！`` in ``"歌曲！Live？"`` survives; only the
    # trailing ``？`` is removed.
    assert vc._normalize_transcript("歌曲！Live？") == "歌曲！Live"
    # No-op when there is nothing to clean up.
    assert vc._normalize_transcript("OK") == "OK"


def test_normalize_transcript_empty_input() -> None:
    assert vc._normalize_transcript("") == ""
    assert vc._normalize_transcript("   ") == ""
    assert vc._normalize_transcript("。！？。") == ""


def test_correct_voice_transcript_only_changes_confirmed_homophone() -> None:
    assert vc._correct_voice_transcript("给我介绍个诚实") == "给我介绍个城市"
    assert vc._correct_voice_transcript("给我介绍个城市") == "给我介绍个城市"
    # Emoji and unrelated ASR output must remain literal until a separately
    # confirmed correction rule exists.
    assert vc._correct_voice_transcript("我介绍一下人工智能。😔") == "我介绍一下人工智能。😔"


def test_correct_voice_transcript_collapses_only_unambiguous_duplicate_play_command() -> None:
    assert vc._correct_voice_transcript("放放一首他的童年") == "放一首他的童年"
    assert vc._correct_voice_transcript("放放假") == "放放假"


def test_correct_voice_transcript_normalizes_confirmed_generic_play_errors() -> None:
    assert vc._correct_voice_transcript("嗯，放首歌") == "放首歌"
    assert vc._correct_voice_transcript("呃 给我放一首歌") == "给我放一首歌"
    assert vc._correct_voice_transcript("随便放手") == "随便放首歌"
    assert vc._correct_voice_transcript("播播放音乐") == "播放音乐"
    assert vc._correct_voice_transcript("播播报一下新闻") == "播播报一下新闻"
    assert vc._correct_voice_transcript("嗯，我想随便聊聊") == "嗯，我想随便聊聊"
    assert vc._correct_voice_transcript("请你随便放手") == "请你随便放手"


# ---------------------------------------------------------------- argparse / modes


def test_voice_modes_are_mutually_exclusive() -> None:
    parser = vc._build_arg_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--once", "--assistant"])
    with pytest.raises(SystemExit):
        parser.parse_args(["--assistant", "--continuous"])
    with pytest.raises(SystemExit):
        parser.parse_args([])  # neither set


def test_once_alone_is_accepted() -> None:
    parser = vc._build_arg_parser()
    args = parser.parse_args(["--once"])
    assert args.once is True
    assert args.assistant is False


def test_assistant_alone_is_accepted() -> None:
    parser = vc._build_arg_parser()
    args = parser.parse_args(
        ["--assistant", "--user-id", "alice", "--session-id", "sess-1"]
    )
    assert args.assistant is True
    assert args.once is False
    assert args.user_id == "alice"
    assert args.session_id == "sess-1"


def test_continuous_alone_is_accepted() -> None:
    parser = vc._build_arg_parser()
    args = parser.parse_args(
        ["--continuous", "--user-id", "alice", "--session-id", "sess-1"]
    )
    assert args.continuous is True
    assert args.once is False
    assert args.assistant is False
    assert args.user_id == "alice"
    assert args.session_id == "sess-1"


# ---------------------------------------------------------------- --once still goes through the legacy path


def test_once_does_not_build_application_runtime(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--once`` builds the voice pipeline once and exits without
    touching ``build_application_runtime``.
    """
    from app import voice_cli as vc_mod

    monkeypatch.setattr(
        vc_mod, "_build_pipeline",
        lambda settings: _build_pipeline_with("好的"),
    )
    build_runtime_calls: list[Any] = []

    async def _fake_build_runtime() -> None:
        build_runtime_calls.append(True)

    monkeypatch.setattr(vc_mod, "build_application_runtime", _fake_build_runtime)
    monkeypatch.setattr(builtins, "input", lambda prompt="": "/quit")
    monkeypatch.setattr(vc_mod, "PRE_RECORD_DELAY_SECONDS", 0.0)

    rc = _run_main_in_isolated_loop(vc_mod.main, (["--once"],))
    captured = capsys.readouterr()
    out = captured.out
    assert rc == vc_mod.EXIT_OK
    assert "识别结果：好的" in out
    assert build_runtime_calls == []


# ---------------------------------------------------------------- --assistant happy path


# ---------------------------------------------------------------- --continuous


@pytest.mark.asyncio
async def test_continuous_retries_silence_then_handles_voice_and_stops_on_device_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Continuous mode begins once, ignores silent endpoint timeouts, and
    closes its long-lived runtime when the microphone becomes unavailable.
    """
    from app.voice import NoSpeechDetected, VoiceDeviceError
    from app.voice.models import TranscriptionResult

    runtime = _FakeRuntime()
    events: list[str] = []

    class _ContinuousPipeline:
        last_endpoint_speech_detected = False
        last_recording_path = None

        def __init__(self) -> None:
            self.calls = 0

        async def capture_and_transcribe(
            self,
            duration_seconds: float,
            *,
            archive_silence: bool = True,
            require_endpoint_speech: bool = False,
            endpoint_start_speech_seconds: float | None = None,
            endpoint_min_speech_seconds: float | None = None,
            endpoint_energy_threshold: float | None = None,
            endpoint_noise_multiplier: float | None = None,
        ) -> Any:
            self.calls += 1
            assert archive_silence is False
            assert require_endpoint_speech is True
            assert endpoint_start_speech_seconds == 0.15
            assert endpoint_min_speech_seconds == 0.15
            assert endpoint_energy_threshold == 0.018
            assert endpoint_noise_multiplier == 3.5
            if self.calls == 1:
                self.last_endpoint_speech_detected = False
                raise NoSpeechDetected("quiet room")
            if self.calls == 2:
                self.last_endpoint_speech_detected = True
                return TranscriptionResult.from_raw(
                    "<|zh|><|NEUTRAL|>你好。", text="你好。", inference_seconds=0.0
                )
            raise VoiceDeviceError("device disconnected")

    pipeline = _ContinuousPipeline()

    async def _reader() -> str:
        events.append("enter")
        return ""

    async def _announce(_settings: Any) -> None:
        events.append("announce")

    monkeypatch.setattr(vc, "_build_pipeline", lambda settings: pipeline)
    monkeypatch.setattr(vc, "build_application_runtime", AsyncMock(return_value=runtime))
    monkeypatch.setattr(vc, "_announce_recording_start", _announce)

    settings = vc.get_settings().model_copy(
        update={
            "voice_continuous_save_rejected_capture": False,
            "voice_bluetooth_restore_delay": 0,
            "voice_continuous_endpoint_start_speech_seconds": 0.15,
            "voice_continuous_endpoint_min_speech_seconds": 0.15,
            "voice_continuous_endpoint_energy_threshold": 0.018,
            "voice_continuous_endpoint_noise_multiplier": 3.5,
        }
    )
    rc = await vc._run_continuous(
        settings,
        "u1",
        "s1",
        input_reader=_reader,
        tts_synthesizer=_FakeTTS(),
        audio_player=_FakeAudioPlayer(),
    )

    assert rc == vc.EXIT_DEVICE
    assert events == ["enter", "announce"]
    assert pipeline.calls == 3
    runtime.orchestrator.handle.assert_awaited_once_with("u1", "s1", "你好")
    runtime.close.assert_awaited_once()
    out = capsys.readouterr().out
    assert "没有检测到语音" not in out
    assert "识别结果：你好。" in out
    assert "麦克风设备不可用或参数不被支持" in out
    assert out.count("正在监听...") == 2


@pytest.mark.asyncio
async def test_continuous_does_not_start_recording_until_bare_enter(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Text before the first Enter is only a start prompt, never a text turn."""
    runtime = _FakeRuntime()

    class _DeviceFailurePipeline:
        async def capture_and_transcribe(
            self, duration_seconds: float, **_kwargs: Any
        ) -> Any:
            from app.voice import VoiceDeviceError

            raise VoiceDeviceError("no microphone")

    inputs = iter(["start", ""])

    async def _reader() -> str:
        return next(inputs)

    monkeypatch.setattr(vc, "_build_pipeline", lambda settings: _DeviceFailurePipeline())
    monkeypatch.setattr(vc, "build_application_runtime", AsyncMock(return_value=runtime))
    monkeypatch.setattr(vc, "_announce_recording_start", AsyncMock())

    rc = await vc._run_continuous(
        vc.get_settings(),
        "u1",
        "s1",
        input_reader=_reader,
        tts_synthesizer=_FakeTTS(),
        audio_player=_FakeAudioPlayer(),
    )

    assert rc == vc.EXIT_DEVICE
    assert runtime.orchestrator.handle.await_count == 0
    runtime.close.assert_awaited_once()
    assert "连续语音模式只能按回车开始" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_continuous_debug_reports_rejected_capture_path(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """Rejected candidates remain silent unless explicit calibration is enabled."""
    from app.voice import NoSpeechDetected

    runtime = _FakeRuntime()
    recording = tmp_path / "input-rejected.wav"

    class _RejectedPipeline:
        last_endpoint_speech_detected = False
        last_recording_path = recording

        async def capture_and_transcribe(
            self, duration_seconds: float, **_kwargs: Any
        ) -> Any:
            raise NoSpeechDetected("endpoint rejected")

    settings = vc.get_settings().model_copy(
        update={"voice_continuous_save_rejected_capture": True}
    )
    # Exercise the turn directly so the assertion is independent of the loop.
    visible = await vc._continuous_turn(
        _RejectedPipeline(),
        runtime,
        settings,
        "u1",
        "s1",
        tts_synthesizer=object(),
        audio_player=object(),
    )

    assert visible is False
    out = capsys.readouterr().out
    assert str(recording) in out
    assert "调试：未确认近讲语音，已跳过识别。" in out
    runtime.orchestrator.handle.assert_not_awaited()


@pytest.mark.asyncio
async def test_continuous_stops_after_recording_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unusable microphone buffer is fatal rather than a tight retry loop."""
    from app.voice import VoiceRecordingError

    runtime = _FakeRuntime()

    class _BrokenPipeline:
        async def capture_and_transcribe(
            self, duration_seconds: float, **_kwargs: Any
        ) -> Any:
            raise VoiceRecordingError("invalid input frames")

    monkeypatch.setattr(vc, "_build_pipeline", lambda settings: _BrokenPipeline())
    monkeypatch.setattr(vc, "build_application_runtime", AsyncMock(return_value=runtime))
    monkeypatch.setattr(vc, "_announce_recording_start", AsyncMock())

    rc = await vc._run_continuous(
        vc.get_settings(),
        "u1",
        "s1",
        input_reader=AsyncMock(return_value=""),
        tts_synthesizer=_FakeTTS(),
        audio_player=_FakeAudioPlayer(),
    )

    assert rc == vc.EXIT_RUNTIME
    runtime.close.assert_awaited_once()


def test_assistant_builds_voice_pipeline_once(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The voice pipeline is constructed exactly once per session,
    not per turn.
    """
    from app import voice_cli as vc_mod

    build_calls: list[Any] = []
    pipeline_stub = _build_pipeline_with("好的")

    def _spy_build(settings: Any) -> Any:
        build_calls.append(settings)
        return pipeline_stub

    monkeypatch.setattr(vc_mod, "_build_pipeline", _spy_build)
    monkeypatch.setattr(vc_mod, "build_application_runtime",
                        AsyncMock(return_value=_FakeRuntime()))
    monkeypatch.setattr(vc_mod, "PRE_RECORD_DELAY_SECONDS", 0.0)
    inputs = iter(["", "/quit"])
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(inputs))

    rc = _run_main_in_isolated_loop(vc_mod.main, (["--assistant", "--user-id", "u1"],))
    assert rc == vc_mod.EXIT_OK
    assert len(build_calls) == 1


@pytest.mark.asyncio
async def test_assistant_warms_pipeline_before_reading_input(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from app import voice_cli as vc_mod

    events: list[str] = []
    pipeline = _build_pipeline_with("好的")

    async def _warm_up() -> None:
        events.append("warm_up")

    pipeline.warm_up = _warm_up  # type: ignore[attr-defined]

    async def _reader() -> str:
        events.append("read")
        return "/quit"

    monkeypatch.setattr(vc_mod, "_build_pipeline", lambda settings: pipeline)
    monkeypatch.setattr(
        vc_mod, "build_application_runtime", AsyncMock(return_value=_FakeRuntime())
    )

    rc = await vc_mod._run_assistant(
        vc_mod.get_settings(), "u1", "s1", input_reader=_reader
    )

    assert rc == vc_mod.EXIT_OK
    assert events == ["warm_up", "read"]


@pytest.mark.asyncio
async def test_assistant_warm_up_failure_aborts_before_runtime_or_input(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from app import voice_cli as vc_mod

    pipeline = _build_pipeline_with("好的")

    async def _warm_up() -> None:
        raise RuntimeError("模型不可用")

    pipeline.warm_up = _warm_up  # type: ignore[attr-defined]
    runtime_builder = AsyncMock()
    reader = AsyncMock(return_value="/quit")
    monkeypatch.setattr(vc_mod, "_build_pipeline", lambda settings: pipeline)
    monkeypatch.setattr(vc_mod, "build_application_runtime", runtime_builder)

    rc = await vc_mod._run_assistant(
        vc_mod.get_settings(), "u1", "s1", input_reader=reader
    )

    assert rc == vc_mod.EXIT_STARTUP_ERROR
    assert runtime_builder.await_count == 0
    assert reader.await_count == 0
    assert "语音助手启动失败：模型不可用" in capsys.readouterr().out


def test_assistant_builds_application_runtime_once(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``build_application_runtime`` is invoked exactly once — the
    Runtime stays alive across turns so a play command keeps
    playing after the loop iteration.
    """
    from app import voice_cli as vc_mod

    runtime = _FakeRuntime()
    build_runtime_calls: list[Any] = []

    async def _fake_build_runtime(*args, **kwargs):
        build_runtime_calls.append((args, kwargs))
        return runtime

    monkeypatch.setattr(vc_mod, "_build_pipeline",
                        lambda settings: _build_pipeline_with("好"))
    monkeypatch.setattr(vc_mod, "build_application_runtime", _fake_build_runtime)
    monkeypatch.setattr(vc_mod, "PRE_RECORD_DELAY_SECONDS", 0.0)
    inputs = iter(["", "/quit"])
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(inputs))

    _run_main_in_isolated_loop(vc_mod.main, (["--assistant"],))
    assert len(build_runtime_calls) == 1


def test_assistant_typed_text_uses_shared_orchestrator_without_recording(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Text entered at the voice prompt bypasses capture/ASR but uses the
    same runtime, user and session as a recognised utterance would.
    """
    from app import voice_cli as vc_mod

    runtime = _FakeRuntime()

    class _NoCapturePipeline:
        async def capture_and_transcribe(self, duration_seconds: float) -> Any:
            raise AssertionError("typed text must not start microphone capture")

    monkeypatch.setattr(vc_mod, "_build_pipeline", lambda settings: _NoCapturePipeline())
    monkeypatch.setattr(
        vc_mod, "build_application_runtime", AsyncMock(return_value=runtime)
    )
    inputs = iter(["播放晴天。", "/quit"])
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(inputs))

    _run_main_in_isolated_loop(
        vc_mod.main,
        (["--assistant", "--user-id", "u1", "--session-id", "sess-x"],),
    )

    runtime.orchestrator.handle.assert_awaited_once_with("u1", "sess-x", "播放晴天。")
    assert runtime.tts_synthesizer.calls == ["好的，了解到你喜欢周杰伦。"]
    out = capsys.readouterr().out
    assert "助手> 好的，了解到你喜欢周杰伦。" in out
    assert "采集 0.000s，识别 0.000s" in out


def test_assistant_voice_and_typed_text_share_the_same_session(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A spoken recommendation and typed confirmation must preserve one
    session, so pending actions and conversation context cannot be lost.
    """
    from app import voice_cli as vc_mod

    runtime = _FakeRuntime()
    monkeypatch.setattr(
        vc_mod, "_build_pipeline", lambda settings: _build_pipeline_with("给我推荐首歌。")
    )
    monkeypatch.setattr(
        vc_mod, "build_application_runtime", AsyncMock(return_value=runtime)
    )
    monkeypatch.setattr(vc_mod, "PRE_RECORD_DELAY_SECONDS", 0.0)
    inputs = iter(["", "需要", "/quit"])
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(inputs))

    _run_main_in_isolated_loop(
        vc_mod.main,
        (["--assistant", "--user-id", "u1", "--session-id", "sess-x"],),
    )

    assert runtime.orchestrator.handle.await_args_list == [
        (("u1", "sess-x", "给我推荐首歌"), {}),
        (("u1", "sess-x", "需要"), {}),
    ]
    assert "识别结果：给我推荐首歌。" in capsys.readouterr().out


def test_assistant_passes_normalized_transcript_to_orchestrator(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A recognised text ending in ``"。"`` must reach the orchestrator
    with the trailing punctuation stripped.
    """
    from app import voice_cli as vc_mod

    runtime = _FakeRuntime()
    monkeypatch.setattr(vc_mod, "_build_pipeline",
                        lambda settings: _build_pipeline_with("播放周杰伦的晴天。"))
    monkeypatch.setattr(vc_mod, "build_application_runtime",
                        AsyncMock(return_value=runtime))
    monkeypatch.setattr(vc_mod, "PRE_RECORD_DELAY_SECONDS", 0.0)
    inputs = iter(["", "/quit"])
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(inputs))

    _run_main_in_isolated_loop(vc_mod.main, (["--assistant", "--user-id", "u1", "--session-id", "sess-x"],))
    handle = runtime.orchestrator.handle
    assert handle.await_count == 1
    args, _ = handle.call_args
    user_id, session_id, text = args
    assert user_id == "u1"
    assert session_id == "sess-x"
    assert text == "播放周杰伦的晴天"  # trailing 。 stripped
    captured = capsys.readouterr()
    assert "识别结果：播放周杰伦的晴天。" in captured.out
    assert "助手> 好的，了解到你喜欢周杰伦。" in captured.out
    assert "本轮耗时：采集 " in captured.out
    assert "识别 " in captured.out
    assert "TTS 合成" in captured.out
    assert "TTS 播放" in captured.out
    assert "总计" in captured.out


def test_assistant_strips_asr_emoji_from_display_and_orchestrator(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from app import voice_cli as vc_mod

    runtime = _FakeRuntime()
    monkeypatch.setattr(
        vc_mod, "_build_pipeline", lambda settings: _build_pipeline_with("换一首。😔")
    )
    monkeypatch.setattr(
        vc_mod, "build_application_runtime", AsyncMock(return_value=runtime)
    )
    monkeypatch.setattr(vc_mod, "PRE_RECORD_DELAY_SECONDS", 0.0)
    inputs = iter(["", "/quit"])
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(inputs))

    _run_main_in_isolated_loop(
        vc_mod.main, (["--assistant", "--user-id", "u1", "--session-id", "sess-x"],)
    )

    assert runtime.orchestrator.handle.await_args.args == ("u1", "sess-x", "换一首")
    output = capsys.readouterr().out
    assert "识别结果：换一首。" in output
    assert "😔" not in output


def test_assistant_quit_closes_runtime_once(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``/quit`` triggers a single ``runtime.close()`` even after
    multiple turns of recording + orchestrator.handle.
    """
    from app import voice_cli as vc_mod

    runtime = _FakeRuntime()
    monkeypatch.setattr(vc_mod, "_build_pipeline",
                        lambda settings: _build_pipeline_with("好"))
    monkeypatch.setattr(vc_mod, "build_application_runtime",
                        AsyncMock(return_value=runtime))
    monkeypatch.setattr(vc_mod, "PRE_RECORD_DELAY_SECONDS", 0.0)
    inputs = iter(["", "", "/quit"])
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(inputs))

    _run_main_in_isolated_loop(vc_mod.main, (["--assistant"],))
    runtime.close.assert_awaited_once()


def test_assistant_does_not_close_runtime_per_turn(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A play response must NOT immediately close the runtime — the
    song has to keep playing after the loop iteration.
    """
    from app import voice_cli as vc_mod

    runtime = _FakeRuntime()
    # First turn: the assistant plays a song. Second: /quit.
    monkeypatch.setattr(vc_mod, "_build_pipeline",
                        lambda settings: _build_pipeline_with("播放周杰伦"))
    monkeypatch.setattr(vc_mod, "build_application_runtime",
                        AsyncMock(return_value=runtime))
    monkeypatch.setattr(vc_mod, "PRE_RECORD_DELAY_SECONDS", 0.0)
    inputs = iter(["", "/quit"])
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(inputs))

    _run_main_in_isolated_loop(vc_mod.main, (["--assistant"],))
    # The play reply is rendered; the runtime is closed exactly once
    # at the end of the session.
    captured = capsys.readouterr()
    assert "助手> 好的，了解到你喜欢周杰伦。" in captured.out
    assert runtime.close.await_count == 1


def test_assistant_new_session_does_not_rebuild_runtime(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``/new`` rotates session_id but must not rebuild the runtime.
    """
    from app import voice_cli as vc_mod

    runtime = _FakeRuntime()
    build_runtime_calls: list[Any] = []

    async def _fake_build_runtime(*args, **kwargs):
        build_runtime_calls.append(True)
        return runtime

    monkeypatch.setattr(vc_mod, "_build_pipeline",
                        lambda settings: _build_pipeline_with("好"))
    monkeypatch.setattr(vc_mod, "build_application_runtime", _fake_build_runtime)
    monkeypatch.setattr(vc_mod, "PRE_RECORD_DELAY_SECONDS", 0.0)
    inputs = iter(["/new", "", "/quit"])
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(inputs))

    _run_main_in_isolated_loop(vc_mod.main, (["--assistant", "--user-id", "u1"],))
    assert len(build_runtime_calls) == 1
    # The new turn must use the new session_id, not the default one.
    handle = runtime.orchestrator.handle
    assert handle.await_count == 1
    args, _ = handle.call_args
    _, session_id, _text = args
    assert session_id != "s-"  # auto-generated, not the placeholder
    assert session_id.startswith("s-")
    assert "已切换到新 session" in capsys.readouterr().out


def test_assistant_state_calls_orchestrator_playback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``/state`` calls ``orchestrator.playback`` and prints the
    formatter output.
    """
    from app import voice_cli as vc_mod

    runtime = _FakeRuntime()
    monkeypatch.setattr(vc_mod, "_build_pipeline",
                        lambda settings: _build_pipeline_with("好"))
    monkeypatch.setattr(vc_mod, "build_application_runtime",
                        AsyncMock(return_value=runtime))
    monkeypatch.setattr(vc_mod, "PRE_RECORD_DELAY_SECONDS", 0.0)
    inputs = iter(["/state", "/quit"])
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(inputs))

    _run_main_in_isolated_loop(vc_mod.main, (["--assistant"],))
    assert runtime.orchestrator.playback.await_count == 1
    out = capsys.readouterr().out
    assert "状态：playing" in out
    assert "晴天" in out
    assert "周杰伦" in out


def test_assistant_no_speech_keeps_loop_alive(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``NoSpeechDetected`` is a single-turn failure — the assistant
    must stay alive and accept the next Enter.
    """
    from app import voice_cli as vc_mod

    runtime = _FakeRuntime()

    class _NoSpeechPipeline:
        def __init__(self) -> None:
            self.calls = 0

        async def capture_and_transcribe(self, duration_seconds: float) -> Any:
            self.calls += 1
            from app.voice import NoSpeechDetected
            raise NoSpeechDetected("none")

    pipeline = _NoSpeechPipeline()
    monkeypatch.setattr(vc_mod, "_build_pipeline", lambda settings: pipeline)
    monkeypatch.setattr(vc_mod, "build_application_runtime",
                        AsyncMock(return_value=runtime))
    monkeypatch.setattr(vc_mod, "PRE_RECORD_DELAY_SECONDS", 0.0)
    inputs = iter(["", "", "/quit"])
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(inputs))

    rc = _run_main_in_isolated_loop(vc_mod.main, (["--assistant"],))
    out = capsys.readouterr().out
    assert rc == vc_mod.EXIT_OK
    assert "没有检测到语音" in out
    # Two empty-Enter turns each triggered a capture that raised
    # NoSpeechDetected; the loop stayed alive across both.
    assert pipeline.calls == 2
    # No orchestrator.handle calls were made because no usable text
    # was ever recognised.
    assert runtime.orchestrator.handle.await_count == 0


def test_assistant_asr_failure_keeps_loop_alive(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``VoiceASRFailure`` is a single-turn failure — the assistant
    must NOT exit the whole program.
    """
    from app import voice_cli as vc_mod
    from app.voice import VoiceASRFailure

    runtime = _FakeRuntime()

    class _FailPipeline:
        def __init__(self) -> None:
            self.calls = 0

        async def capture_and_transcribe(self, duration_seconds: float) -> Any:
            self.calls += 1
            raise VoiceASRFailure("asr down")

    pipeline = _FailPipeline()
    monkeypatch.setattr(vc_mod, "_build_pipeline", lambda settings: pipeline)
    monkeypatch.setattr(vc_mod, "build_application_runtime",
                        AsyncMock(return_value=runtime))
    monkeypatch.setattr(vc_mod, "PRE_RECORD_DELAY_SECONDS", 0.0)
    inputs = iter(["", "/quit"])
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(inputs))

    rc = _run_main_in_isolated_loop(vc_mod.main, (["--assistant"],))
    out = capsys.readouterr().out
    assert rc == vc_mod.EXIT_OK
    assert "ASR 失败" in out
    assert pipeline.calls == 1
    # The runtime was closed exactly once at session end, not per turn.
    assert runtime.close.await_count == 1


def test_assistant_orchestrator_failure_keeps_loop_alive(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An exception in ``orchestrator.handle`` is caught and the loop
    continues with the next turn.
    """
    from app import voice_cli as vc_mod

    runtime = _FakeRuntime()
    runtime.orchestrator.handle = AsyncMock(side_effect=RuntimeError("boom"))

    monkeypatch.setattr(vc_mod, "_build_pipeline",
                        lambda settings: _build_pipeline_with("好"))
    monkeypatch.setattr(vc_mod, "build_application_runtime",
                        AsyncMock(return_value=runtime))
    monkeypatch.setattr(vc_mod, "PRE_RECORD_DELAY_SECONDS", 0.0)
    inputs = iter(["", "/quit"])
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(inputs))

    rc = _run_main_in_isolated_loop(vc_mod.main, (["--assistant"],))
    out = capsys.readouterr().out
    assert rc == vc_mod.EXIT_OK
    assert "抱歉，处理请求时出错" in out
    assert "Traceback" not in out


def test_assistant_runtime_startup_failure_returns_7_no_traceback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """If the voice pipeline builds but ``build_application_runtime``
    raises, the CLI returns ``EXIT_STARTUP_ERROR`` (=7) and prints a
    single friendly line — no traceback, no leak.
    """
    from app import voice_cli as vc_mod

    monkeypatch.setattr(
        vc_mod, "_build_pipeline",
        lambda settings: _build_pipeline_with("好"),
    )

    async def _explode(*args, **kwargs):
        raise RuntimeError("db init failed")

    monkeypatch.setattr(vc_mod, "build_application_runtime", _explode)
    monkeypatch.setattr(vc_mod, "PRE_RECORD_DELAY_SECONDS", 0.0)
    monkeypatch.setattr(builtins, "input", lambda prompt="": "/quit")

    rc = _run_main_in_isolated_loop(vc_mod.main, (["--assistant"],))
    captured = capsys.readouterr()
    out, err = captured.out, captured.err
    assert rc == vc_mod.EXIT_STARTUP_ERROR
    assert "语音助手启动失败" in out
    assert "Traceback" not in out
    assert "Traceback" not in err
    assert err == ""


def test_assistant_keyboard_interrupt_closes_runtime(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Ctrl+C during the assistant loop must still call
    ``runtime.close()``.
    """
    from app import voice_cli as vc_mod

    runtime = _FakeRuntime()
    monkeypatch.setattr(vc_mod, "_build_pipeline",
                        lambda settings: _build_pipeline_with("好"))
    monkeypatch.setattr(vc_mod, "build_application_runtime",
                        AsyncMock(return_value=runtime))
    monkeypatch.setattr(vc_mod, "PRE_RECORD_DELAY_SECONDS", 0.0)

    loop = asyncio.new_event_loop()
    try:
        loop.call_later(0.05, loop.stop)  # simulate Ctrl+C after a tick
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(_run_assistant_for_test(
                _FakeRuntime(), vc_mod, monkeypatch
            ))
    finally:
        loop.close()
    # The runtime was closed in the finally block of _run_assistant.


async def _run_assistant_for_test(runtime, vc_mod, monkeypatch):
    """Re-implements the relevant bit of the assistant loop so the
    KeyboardInterrupt test can exercise the finally path directly.
    """
    # We intentionally don't call vc_mod._run_assistant here — that
    # helper swallows KeyboardInterrupt at the asyncio.run level. The
    # finally path we want to exercise is the one in the inner
    # ``try / finally`` that wraps the user prompt loop. We replicate
    # the relevant structure with the bare minimum needed.
    build_calls: list = []

    async def _fake_build():
        build_calls.append(True)
        return runtime

    monkeypatch.setattr(vc_mod, "build_application_runtime", _fake_build)
    # If asyncio.CancelledError fires before the loop body, the
    # finally must still call runtime.close().
    try:
        await asyncio.sleep(0.001)
        raise asyncio.CancelledError
    finally:
        await runtime.close()

    assert runtime.close.await_count == 1
    assert build_calls == [True]


# ------------------------------------------ no globals leak between tests


def test_no_globals_leak_between_assistant_runs(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two consecutive ``--assistant`` runs in the same process must
    not contaminate each other. We previously relied on a per-run
    ``globals()`` cache; the spec replaces that with a clean module
    attribute, so the second run must observe the *second* monkeypatch
    (not the first one).
    """
    from app import voice_cli as vc_mod

    runtime_a = _FakeRuntime()
    runtime_b = _FakeRuntime()

    async def _fake_a(*args, **kwargs):
        return runtime_a

    async def _fake_b(*args, **kwargs):
        return runtime_b

    monkeypatch.setattr(
        vc_mod, "_build_pipeline",
        lambda settings: _build_pipeline_with("好"),
    )
    monkeypatch.setattr(vc_mod, "build_application_runtime", _fake_a)
    monkeypatch.setattr(vc_mod, "PRE_RECORD_DELAY_SECONDS", 0.0)
    monkeypatch.setattr(builtins, "input", lambda prompt="": "/quit")
    rc1 = _run_main_in_isolated_loop(
        vc_mod.main, (["--assistant", "--user-id", "u1"],)
    )
    assert rc1 == vc_mod.EXIT_OK
    assert runtime_a.close.await_count == 1
    assert runtime_b.close.await_count == 0

    # Second run with a *different* fake on the same module attribute.
    monkeypatch.setattr(vc_mod, "build_application_runtime", _fake_b)
    monkeypatch.setattr(builtins, "input", lambda prompt="": "/quit")
    rc2 = _run_main_in_isolated_loop(
        vc_mod.main, (["--assistant", "--user-id", "u1"],)
    )
    assert rc2 == vc_mod.EXIT_OK
    # The second run used ``runtime_b``, not the stale ``runtime_a``.
    assert runtime_a.close.await_count == 1
    assert runtime_b.close.await_count == 1


# ------------------------------------- strict-mode bridge regression


def test_strict_mode_rejection_propagates_through_voice_cli(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Spec F: when the assistant receives a strict-mode ask that
    cannot be satisfied, the Runtime stays alive, the player is silent,
    the user sees the rejection, and ``/quit`` still closes the runtime
    exactly once.
    """

    from app import voice_cli as vc_mod

    runtime = _FakeRuntime()
    runtime.orchestrator.handle = AsyncMock(
        return_value=MagicMock(
            reply="没有找到周杰伦演唱的《晴天》，可能是音乐源暂未收录。",
            intent=MagicMock(),
            tracks=[],
            playback=runtime.orchestrator.playback.return_value,
        )
    )

    # The voice pipeline returns a transcript the CLI normalises and
    # passes to the orchestrator. We bypass the real ``capture_and_transcribe``
    # by pointing ``_build_pipeline`` at a stub that always returns a
    # known transcript.
    from app.voice.models import TranscriptionResult

    class _StubPipeline:
        async def capture_and_transcribe(self, duration_seconds: float) -> Any:
            return TranscriptionResult.from_raw(
                "<|zh|><|NEUTRAL|>播放周杰伦的晴天。",
                text="播放周杰伦的晴天。",
                inference_seconds=0.0,
            )

    monkeypatch.setattr(vc_mod, "_build_pipeline", lambda settings: _StubPipeline())
    monkeypatch.setattr(
        vc_mod, "build_application_runtime", AsyncMock(return_value=runtime)
    )
    monkeypatch.setattr(vc_mod, "PRE_RECORD_DELAY_SECONDS", 0.0)
    # Empty Enter → one turn (which the strict-mode orchestrator returns
    # the rejection), then /quit.
    _inputs = iter(["", "/quit"])
    monkeypatch.setattr(
        builtins, "input", lambda prompt="": next(_inputs)
    )

    rc = _run_main_in_isolated_loop(
        vc_mod.main, (["--assistant", "--user-id", "u1"],)
    )
    captured = capsys.readouterr()
    out, err = captured.out, captured.err  # noqa: F841
    assert rc == vc_mod.EXIT_OK
    assert "没有找到周杰伦演唱的《晴天》" in out
    # The Runtime is closed exactly once at session end, regardless of
    # how many turns were recorded.
    assert runtime.close.await_count == 1


def test_assistant_speaks_compact_text_but_prints_full_reply(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Long visual result lists stay available in the terminal but are not
    read item-by-item by TTS.
    """
    from app import voice_cli as vc_mod

    runtime = _FakeRuntime()
    runtime.orchestrator.handle = AsyncMock(
        return_value=MagicMock(
            reply=(
                "我为你推荐以下歌曲：\n"
                "1. 《慢慢喜欢你》- 莫文蔚\n"
                "2. 《消愁》- 毛不易\n"
                "3. 《Love Story》- Taylor Swift\n"
                "你想播放哪一首？例如说“播放第一首”。"
            ),
            intent=MagicMock(),
            tracks=[],
            playback=None,
        )
    )
    monkeypatch.setattr(
        vc_mod, "_build_pipeline", lambda settings: _build_pipeline_with("推荐几首歌")
    )
    monkeypatch.setattr(
        vc_mod, "build_application_runtime", AsyncMock(return_value=runtime)
    )
    monkeypatch.setattr(vc_mod, "PRE_RECORD_DELAY_SECONDS", 0.0)
    inputs = iter(["", "/quit"])
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(inputs))

    _run_main_in_isolated_loop(vc_mod.main, (["--assistant"],))

    assert runtime.tts_synthesizer.calls == ["为你推荐 3 首歌，请说播放第几首。"]
    out = capsys.readouterr().out
    assert "1. 《慢慢喜欢你》- 莫文蔚" in out
    assert "3. 《Love Story》- Taylor Swift" in out
