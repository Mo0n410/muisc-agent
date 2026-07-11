"""Voice diagnostic CLI.

This batch covers a single-shot microphone capture → VAD → ASR
diagnostic. It does NOT touch the orchestrator, the music service,
the player, or any text-side persistence.

Usage::

    python -m app.voice_cli --once
    python -m app.voice_cli --once --duration 4 --device 1

The CLI is intentionally tolerant of missing optional dependencies:
the heavy voice extras (``numpy`` / ``sounddevice`` / ``scipy`` /
``funasr`` / ``torch`` / ``torchaudio`` / ``soundfile``) are imported
*inside* ``_build_pipeline``, so running ``python -m app.voice_cli``
in an environment without them prints a friendly install hint and
exits with ``EXIT_DEPENDENCY`` instead of a Python traceback.
"""

from __future__ import annotations

import argparse
import asyncio
import logging

from app.config import Settings, get_settings
from app.voice import (
    NoSpeechDetected,
    VoiceError,
)

# Heavy adapters and the pipeline are deliberately NOT imported at
# module load time — see _build_pipeline below. The bare exception
# classes we need are light-weight and live in app.voice.errors,
# which only depends on stdlib.

EXIT_OK = 0
EXIT_NO_SPEECH = 2
EXIT_CONFIG = 3
EXIT_DEPENDENCY = 4
EXIT_DEVICE = 5
EXIT_RUNTIME = 6


# Visible delay between "准备录音" and the actual capture start.
# Pulled into a module-level constant so tests can monkeypatch it.
PRE_RECORD_DELAY_SECONDS: float = 2.0


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.voice_cli",
        description="Phase 2 voice diagnostic — one-shot capture + ASR.",
    )
    parser.add_argument(
        "--once", action="store_true", required=True,
        help="Capture one utterance and exit (the only "
             "mode supported in this batch).",
    )
    parser.add_argument(
        "--duration", type=float, default=None,
        help="Override VOICE_RECORD_SECONDS (must be > 0 and <= 60).",
    )
    parser.add_argument(
        "--device", type=int, default=None,
        help="Override VOICE_INPUT_DEVICE (PortAudio device index).",
    )
    parser.add_argument(
        "--user-id", default=None,
        help="Reserved for a later batch; ignored here.",
    )
    parser.add_argument(
        "--session-id", default=None,
        help="Reserved for a later batch; ignored here.",
    )
    return parser


def _resolve_settings(args: argparse.Namespace, settings: Settings) -> Settings:
    """Apply CLI overrides on top of the loaded settings."""
    overrides: dict[str, object] = {}
    if args.duration is not None:
        if args.duration <= 0 or args.duration > 60:
            raise SystemExit(f"--duration must be in (0, 60], got {args.duration}")
        overrides["voice_record_seconds"] = float(args.duration)
    if args.device is not None:
        overrides["voice_input_device"] = int(args.device)
    if not overrides:
        return settings
    return settings.model_copy(update=overrides)


def _build_pipeline(settings: Settings):
    """Construct the four voice adapters inside a guarded import.

    All heavy deps (numpy / sounddevice / scipy / funasr / torch)
    are pulled in here. Any ``ImportError`` is converted into a
    typed :class:`VoiceDependencyError` so ``main`` can return
    ``EXIT_DEPENDENCY`` with a friendly install hint.
    """
    # Imports happen *inside* the function so the CLI module can be
    # imported and ``main()`` can run in environments that lack the
    # ``[voice]`` extra.
    try:
        from app.voice.asr import SenseVoiceRecognizer
        from app.voice.pipeline import VoicePipeline
        from app.voice.recorder import SoundDeviceRecorder
        from app.voice.vad import FunASRVAD
    except ImportError as exc:
        from app.voice import VoiceDependencyError

        raise VoiceDependencyError(
            "缺少可选依赖，无法运行语音链路。请执行：\n"
            "    pip install -e '.[dev,voice]'"
        ) from exc

    recorder = SoundDeviceRecorder(
        device=settings.voice_input_device,
        sample_rate=settings.voice_capture_sample_rate,
        channels=settings.voice_channels,
        dtype="float32",
    )
    vad = FunASRVAD(
        model_name=settings.voice_vad_model,
        device=settings.voice_asr_device,
        disable_update=True,
    )
    recognizer = SenseVoiceRecognizer(
        model_name=settings.voice_asr_model,
        device=settings.voice_asr_device,
        language=settings.voice_language,
        disable_update=True,
    )
    pipeline = VoicePipeline(
        recorder=recorder,
        vad=vad,
        recognizer=recognizer,
        capture_sample_rate=settings.voice_capture_sample_rate,
        asr_sample_rate=settings.voice_asr_sample_rate,
        vad_padding_ms=settings.voice_vad_padding_ms,
    )
    return pipeline


def _format_error(exc: VoiceError) -> tuple[str, int]:
    # ``_format_error`` keeps the same exit-code matrix as before but
    # imports the heavy-error classes lazily so a missing dep in
    # ``_build_pipeline`` doesn't also break this helper.
    from app.voice import (
        VoiceASRFailure,
        VoiceDependencyError,
        VoiceDeviceError,
        VoiceRecordingError,
        VoiceVADFailure,
    )

    if isinstance(exc, VoiceDependencyError):
        return (
            "缺少可选依赖，无法运行语音链路。请执行：\n"
            "    pip install -e '.[dev,voice]'",
            EXIT_DEPENDENCY,
        )
    if isinstance(exc, VoiceDeviceError):
        return (
            f"麦克风设备不可用或参数不被支持：{exc}",
            EXIT_DEVICE,
        )
    if isinstance(exc, VoiceRecordingError):
        return (f"录音失败：{exc}", EXIT_RUNTIME)
    if isinstance(exc, VoiceVADFailure):
        return (f"VAD 失败：{exc}", EXIT_RUNTIME)
    if isinstance(exc, VoiceASRFailure):
        return (f"ASR 失败：{exc}", EXIT_RUNTIME)
    return (str(exc), EXIT_RUNTIME)


async def _run_once(settings: Settings) -> int:
    try:
        pipeline = _build_pipeline(settings)
    except VoiceError as exc:
        message, code = _format_error(exc)
        print(message)
        return code

    print(f"{PRE_RECORD_DELAY_SECONDS:g} 秒后开始录音……")
    await asyncio.sleep(PRE_RECORD_DELAY_SECONDS)
    print("请开始说话")

    try:
        result = await pipeline.capture_and_transcribe(settings.voice_record_seconds)
    except NoSpeechDetected:
        print("没有检测到语音。")
        return EXIT_NO_SPEECH
    except VoiceError as exc:
        message, code = _format_error(exc)
        print(message)
        return code

    print(f"识别结果：{result.text}")
    print(
        f"capture_sample_rate={settings.voice_capture_sample_rate} "
        f"asr_sample_rate={settings.voice_asr_sample_rate} "
        f"duration={settings.voice_record_seconds}s "
        f"asr_inference={result.inference_seconds:.3f}s"
    )
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    # The CLI writes only to stdout under normal operation. Stderr is
    # intentionally untouched so the user only ever sees the friendly
    # Chinese prompts we ``print()``. ``logging.lastResort`` is the
    # implicit handler Python installs when no configuration is in
    # place; it sends WARNING+ to stderr. To make sure even an
    # unhandled exception produces zero stderr noise we never call
    # ``logger.error`` / ``logger.exception`` here — the catch-all
    # log below is DEBUG, which is OFF by default and only surfaces
    # when the operator explicitly configures DEBUG-level logging. The
    # user-visible message is always the next ``print()`` line.
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    try:
        settings = _resolve_settings(args, get_settings())
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001
        print(f"配置错误：{exc}")
        return EXIT_CONFIG

    try:
        return asyncio.run(_run_once(settings))
    except KeyboardInterrupt:
        print("\n已取消。")
        return EXIT_OK
    except Exception as exc:  # noqa: BLE001
        # Catch-all. DEBUG-only, no exc_info, no traceback. Operators
        # who want diagnostics should set ``LOGURU_LEVEL=DEBUG`` /
        # ``logging.basicConfig(level=DEBUG)`` themselves; the default
        # run never reaches stderr through this branch.
        logging.getLogger(__name__).debug(
            "voice_cli unexpected error: %s", exc
        )
        print(f"语音链路异常：{exc}")
        return EXIT_RUNTIME


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
