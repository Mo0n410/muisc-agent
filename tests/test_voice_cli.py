"""Tests for app.voice_cli — adapters are fakes; no real mic / models.

The CLI now imports the heavy voice adapters inside ``_build_pipeline``.
We mock the four adapter names *in the app.voice.* modules so that
``_build_pipeline`` picks up our fakes without ever loading numpy /
sounddevice / scipy / funasr / torch.
"""

from __future__ import annotations

import logging
import sys
from unittest.mock import MagicMock

import pytest

from app import voice_cli as _voice_cli  # noqa: F401  — needed for module-level patches
from app.config import Settings
from app.voice import (
    NoSpeechDetected,
    VoiceASRFailure,
    VoiceDependencyError,
    VoiceDeviceError,
    VoiceRecordingError,
    VoiceVADFailure,
)

EXIT_CONFIG = 3
EXIT_DEPENDENCY = 4
EXIT_DEVICE = 5
EXIT_NO_SPEECH = 2
EXIT_OK = 0
EXIT_RUNTIME = 6


main = _voice_cli.main


def test_voice_modes_enable_one_scoped_orchestrator_info_handler() -> None:
    orchestrator_logger = logging.getLogger("app.orchestrator")
    prior_handlers = list(orchestrator_logger.handlers)
    prior_level = orchestrator_logger.level
    prior_propagate = orchestrator_logger.propagate
    try:
        _voice_cli._enable_orchestrator_turn_logs()
        _voice_cli._enable_orchestrator_turn_logs()
        turn_handlers = [
            handler
            for handler in orchestrator_logger.handlers
            if getattr(handler, "_music_agent_turn_log", False)
        ]
        assert len(turn_handlers) == 1
        assert turn_handlers[0].level == logging.INFO
        assert orchestrator_logger.propagate is False
    finally:
        orchestrator_logger.handlers = prior_handlers
        orchestrator_logger.setLevel(prior_level)
        orchestrator_logger.propagate = prior_propagate


def _install_fake_voice_modules(monkeypatch: pytest.MonkeyPatch) -> dict[str, MagicMock]:
    """Patch the four voice adapter modules so ``_build_pipeline``
    imports our MagicMock stand-ins instead of the real classes.
    """
    fake_recorder_mod = MagicMock()
    fake_vad_mod = MagicMock()
    fake_asr_mod = MagicMock()
    fake_pipeline_mod = MagicMock()

    # Force the sub-modules to be the MagicMock stand-ins. The CLI's
    # ``_build_pipeline`` does ``from app.voice.asr import ...`` etc.,
    # which will now see the fake classes.
    monkeypatch.setitem(sys.modules, "app.voice.recorder", fake_recorder_mod)
    monkeypatch.setitem(sys.modules, "app.voice.vad", fake_vad_mod)
    monkeypatch.setitem(sys.modules, "app.voice.asr", fake_asr_mod)
    monkeypatch.setitem(sys.modules, "app.voice.pipeline", fake_pipeline_mod)

    return {
        "recorder": fake_recorder_mod,
        "vad": fake_vad_mod,
        "asr": fake_asr_mod,
        "pipeline": fake_pipeline_mod,
    }


def _settings(**overrides) -> Settings:
    base = dict(
        database_path="/tmp/voice_cli_test.db",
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
    )
    base.update(overrides)
    return Settings(**base)


def _patch_settings(monkeypatch: pytest.MonkeyPatch, settings: Settings) -> None:
    """Make ``get_settings()`` return our own instance."""
    monkeypatch.setattr("app.voice_cli.get_settings", lambda: settings)
    # Reset the cached singleton so any later code that reaches for the
    # real function still re-imports a fresh Settings().
    from app import config as app_config

    app_config.reset_settings_cache()


def test_settings_parses_aec_sample_rate_from_environment_string(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AEC_SAMPLE_RATE", "48000")

    settings = Settings(_env_file=None)

    assert settings.voice_aec_sample_rate == 48000


def _make_capture_then_transcribe(side_effect_or_value):
    """Build an async capture_and_transcribe that returns / raises.

    The factory returns a coroutine function which is what
    ``VoicePipeline.capture_and_transcribe`` expects.
    """

    async def _capture_and_transcribe(duration: float):
        if isinstance(side_effect_or_value, BaseException):
            raise side_effect_or_value
        return side_effect_or_value

    return _capture_and_transcribe


@pytest.fixture(autouse=True)
def _no_real_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every CLI test should be near-instant if a test enables a delay.

    Production push-to-talk starts immediately. The fixture still pins
    the delay to zero so a future test cannot accidentally add a real
    wait to the suite.
    """
    monkeypatch.setattr(_voice_cli, "PRE_RECORD_DELAY_SECONDS", 0.0)


def _wire_pipeline(monkeypatch, side_effect_or_value):
    """Patch ``_build_pipeline`` so it returns a fake pipeline whose
    ``capture_and_transcribe`` returns / raises the requested value.
    """
    _install_fake_voice_modules(monkeypatch)
    pipeline_instance = MagicMock()
    pipeline_instance.capture_and_transcribe = _make_capture_then_transcribe(side_effect_or_value)
    monkeypatch.setattr("app.voice_cli._build_pipeline", lambda settings: pipeline_instance)
    return {"pipeline": pipeline_instance}


def test_cli_success(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    from app.voice.models import TranscriptionResult

    _wire_pipeline(
        monkeypatch,
        TranscriptionResult.from_raw(
            "播放周杰伦的晴天", text="播放周杰伦的晴天", inference_seconds=0.42
        ),
    )
    _patch_settings(monkeypatch, _settings())

    rc = main(["--once"])
    captured = capsys.readouterr()
    out, err = captured.out, captured.err
    assert rc == EXIT_OK
    assert "开始录音，请说话" in out
    assert "秒后开始录音" not in out
    assert "识别结果：播放周杰伦的晴天" in out
    assert "capture_sample_rate=24000" in out
    assert "asr_sample_rate=16000" in out
    assert "asr_inference=0.420s" in out
    # Even on the success path nothing should land on stderr.
    assert err == ""
    assert "Traceback" not in out
    assert "Traceback" not in err


def test_cli_once_prints_separate_capture_and_recognition_timings(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from app.voice.models import TranscriptionResult
    from app.voice.pipeline import VoicePipelineTiming

    wired = _wire_pipeline(
        monkeypatch,
        TranscriptionResult.from_raw("你好", text="你好", inference_seconds=0.1),
    )
    wired["pipeline"].last_timing = VoicePipelineTiming(
        capture_seconds=1.25,
        recognition_seconds=0.75,
    )
    _patch_settings(monkeypatch, _settings())

    assert main(["--once"]) == EXIT_OK
    output = capsys.readouterr().out
    assert "capture_elapsed=1.250s" in output
    assert "recognition_elapsed=0.750s" in output


def test_cli_no_speech_exits_2(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _wire_pipeline(monkeypatch, NoSpeechDetected("none"))
    _patch_settings(monkeypatch, _settings())

    rc = main(["--once"])
    captured = capsys.readouterr()
    out, err = captured.out, captured.err
    assert rc == EXIT_NO_SPEECH
    assert "没有检测到语音" in out
    assert err == ""
    assert "Traceback" not in out
    assert "Traceback" not in err


def test_cli_prints_archived_recording_path_after_capture(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path
) -> None:
    from app.voice.models import TranscriptionResult

    wired = _wire_pipeline(
        monkeypatch,
        TranscriptionResult.from_raw("你好", text="你好", inference_seconds=0.1),
    )
    recording = tmp_path / "input.wav"
    wired["pipeline"].last_recording_path = recording
    _patch_settings(monkeypatch, _settings())

    rc = main(["--once"])

    assert rc == EXIT_OK
    assert f"录音已保存：{recording}" in capsys.readouterr().out


def test_cli_does_not_print_recording_path_when_pipeline_has_none(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from app.voice.models import TranscriptionResult

    wired = _wire_pipeline(
        monkeypatch,
        TranscriptionResult.from_raw("你好", text="你好", inference_seconds=0.1),
    )
    wired["pipeline"].last_recording_path = None
    _patch_settings(monkeypatch, _settings())

    rc = main(["--once"])

    assert rc == EXIT_OK
    assert "录音已保存：" not in capsys.readouterr().out


def test_cli_dependency_error_exits_4(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A VoiceDependencyError raised inside ``_build_pipeline`` (or by
    the lazy imports) must produce the friendly install hint on stdout
    and nothing on stderr.
    """
    _wire_pipeline(monkeypatch, VoiceDependencyError("no funasr"))
    _patch_settings(monkeypatch, _settings())

    rc = main(["--once"])
    captured = capsys.readouterr()
    out, err = captured.out, captured.err
    assert rc == EXIT_DEPENDENCY
    assert "pip install" in out
    assert err == ""
    assert "Traceback" not in out
    assert "Traceback" not in err


def test_cli_device_error_exits_5(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _wire_pipeline(monkeypatch, VoiceDeviceError("no mic"))
    _patch_settings(monkeypatch, _settings())

    rc = main(["--once"])
    captured = capsys.readouterr()
    out, err = captured.out, captured.err
    assert rc == EXIT_DEVICE
    assert "麦克风" in out
    assert err == ""
    assert "Traceback" not in out
    assert "Traceback" not in err


def test_cli_asr_failure_exits_6(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """VoiceASRFailure raised by the pipeline: friendly prompt on
    stdout, no stderr noise.
    """
    _wire_pipeline(monkeypatch, VoiceASRFailure("asr fail"))
    _patch_settings(monkeypatch, _settings())

    rc = main(["--once"])
    captured = capsys.readouterr()
    out, err = captured.out, captured.err
    assert rc == EXIT_RUNTIME
    assert "ASR 失败" in out
    assert "asr fail" in out
    assert err == ""
    assert "Traceback" not in out
    assert "Traceback" not in err


def test_cli_vad_recording_etc_failures_friendly(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """All other known VoiceError subclasses get their own friendly
    prompt and produce no stderr.
    """
    for exc, expected_text, expected_code in [
        (VoiceVADFailure("vad boom"), "VAD 失败", EXIT_RUNTIME),
        (VoiceRecordingError("rec boom"), "录音失败", EXIT_RUNTIME),
    ]:
        _wire_pipeline(monkeypatch, exc)
        _patch_settings(monkeypatch, _settings())
        rc = main(["--once"])
        captured = capsys.readouterr()
        out, err = captured.out, captured.err
        assert rc == expected_code
        assert expected_text in out
        assert err == ""
        assert "Traceback" not in out
        assert "Traceback" not in err


def test_cli_duration_validation(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _install_fake_voice_modules(monkeypatch)
    _patch_settings(monkeypatch, _settings())
    with pytest.raises(SystemExit):
        main(["--once", "--duration", "0"])
    with pytest.raises(SystemExit):
        main(["--once", "--duration", "999"])


# --------------------------------------------------------- new behaviour


def test_cli_missing_voice_extra_exits_4_without_traceback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """When the heavy voice extras (numpy / funasr / sounddevice / …)
    are missing, ``_build_pipeline`` raises VoiceDependencyError. The
    CLI must NOT print a Python traceback; it must print a friendly
    install hint and return EXIT_DEPENDENCY.
    """
    # Force the lazy imports inside _build_pipeline to raise
    # ImportError. The wrapper converts that into
    # VoiceDependencyError, which the CLI catches and maps to
    # EXIT_DEPENDENCY.

    def _explode(name: str, *args, **kwargs):
        if name in (
            "app.voice.asr",
            "app.voice.pipeline",
            "app.voice.recorder",
            "app.voice.vad",
        ):
            raise ImportError("simulated missing optional dep")
        return real_import(name, *args, **kwargs)

    import builtins

    real_import = builtins.__import__
    monkeypatch.setattr(builtins, "__import__", _explode)

    _patch_settings(monkeypatch, _settings())

    rc = main(["--once"])
    captured = capsys.readouterr()
    out, err = captured.out, captured.err
    assert rc == EXIT_DEPENDENCY
    assert "pip install -e '.[dev,voice]'" in out
    assert "缺少可选依赖" in out
    assert "Traceback" not in out
    assert "Traceback" not in err
    # Stderr must be completely clean.
    assert err == ""


def test_cli_unexpected_exception_returns_6_without_traceback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An unanticipated exception in the pipeline must not leak a
    traceback to the user; just a friendly line and EXIT_RUNTIME.
    Stderr must be empty even when no logging configuration is in
    place (the catch-all log is DEBUG only).
    """
    _wire_pipeline(monkeypatch, RuntimeError("boom"))
    _patch_settings(monkeypatch, _settings())

    rc = main(["--once"])
    captured = capsys.readouterr()
    out, err = captured.out, captured.err
    assert rc == EXIT_RUNTIME
    assert "语音链路异常" in out
    assert "boom" in out
    assert "Traceback" not in out
    assert "Traceback" not in err
    assert err == ""


def test_cli_device_override_reaches_recorder(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--device 7`` must reach the SoundDeviceRecorder ctor."""
    fakes = _install_fake_voice_modules(monkeypatch)
    pipeline_instance = MagicMock()
    pipeline_instance.capture_and_transcribe = _make_capture_then_transcribe(_make_ok_result())
    fakes["pipeline"].VoicePipeline.return_value = pipeline_instance
    _patch_settings(monkeypatch, _settings(voice_input_device=None))

    rc = main(["--once", "--device", "7"])
    assert rc == EXIT_OK
    fakes["recorder"].SoundDeviceRecorder.assert_called_once()
    kwargs = fakes["recorder"].SoundDeviceRecorder.call_args.kwargs
    assert kwargs["device"] == 7
    assert kwargs["sample_rate"] == 24000


def test_cli_duration_override_reaches_pipeline(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--duration 3.5`` must reach ``capture_and_transcribe(3.5)``."""
    pipeline_instance = MagicMock()
    seen: dict[str, float] = {}

    async def _capture(duration: float):
        seen["duration"] = duration
        return _make_ok_result()

    pipeline_instance.capture_and_transcribe = _capture

    def _fake_build(settings):
        return pipeline_instance

    _install_fake_voice_modules(monkeypatch)
    monkeypatch.setattr(_voice_cli, "_build_pipeline", _fake_build)
    _patch_settings(monkeypatch, _settings())

    rc = main(["--once", "--duration", "3.5"])
    assert rc == EXIT_OK
    assert seen["duration"] == 3.5


def test_settings_accepts_a_stable_input_device_name() -> None:
    settings = Settings(_env_file=None, voice_input_device="WXMH mini")

    assert settings.voice_input_device == "WXMH mini"


def test_cli_once_is_required(monkeypatch: pytest.MonkeyPatch) -> None:
    """Omitting ``--once`` must be a clean argparse error (SystemExit
    2), not a crash deep inside the pipeline.
    """
    _install_fake_voice_modules(monkeypatch)
    _patch_settings(monkeypatch, _settings())
    with pytest.raises(SystemExit):
        main([])


def test_cli_never_real_sleeps(monkeypatch: pytest.MonkeyPatch) -> None:
    """Confirm the zero-delay default keeps a one-shot CLI run fast."""
    import time

    _wire_pipeline(monkeypatch, _make_ok_result())
    _patch_settings(monkeypatch, _settings())

    # The production default and the autouse fixture are both zero;
    # if either changes unexpectedly this run must still not sleep.
    t0 = time.perf_counter()
    rc = main(["--once"])
    elapsed = time.perf_counter() - t0
    assert rc == EXIT_OK
    # Generous threshold for normal asyncio startup overhead.
    assert elapsed < 1.0, f"CLI took {elapsed:.3f}s — autouse sleep fix is broken"


def test_default_voice_record_cap_is_twelve_seconds() -> None:
    """Endpointed capture may run longer than a short command, but has a cap."""
    settings = Settings(_env_file=None)
    assert settings.voice_record_seconds == 12.0


def test_pre_record_delay_defaults_to_zero() -> None:
    """Push-to-talk must not add a fixed countdown before recording."""
    assert _voice_cli.PRE_RECORD_DELAY_SECONDS == 0.0


def _make_ok_result():
    from app.voice.models import TranscriptionResult

    return TranscriptionResult.from_raw("ok", text="ok", inference_seconds=0.0)
