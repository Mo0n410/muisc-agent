"""Voice CLI: diagnostic, push-to-talk, and continuous assistant modes.

Diagnostic mode (``--once``) is a one-shot capture that prints the
transcript and exits without touching the orchestrator.

Assistant mode (``--assistant``) wires the same voice pipeline into
:data:`ApplicationRuntime.orchestrator` and runs a push-to-talk loop.
Each Enter press triggers a single recording; the recognised text is
forwarded to the orchestrator and the assistant's reply is printed.
Runtime and MPV stay alive across turns so a play command keeps
playing after the loop iteration.

Continuous mode (``--continuous``) starts after one Enter press. During TTS it
keeps an AEC-cleaned microphone capture active; confirmed near speech cancels
the reply and the same captured utterance becomes the next turn.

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
import re
import time
import unicodedata
import uuid
from collections.abc import Awaitable, Callable
from itertools import chain
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING, Any

from app.cli_format import format_playback_state
from app.config import Settings, get_settings
from app.voice import (
    NoSpeechDetected,
    VoiceASRFailure,
    VoiceError,
)
from app.voice.gui_events import VoiceGuiEventReporter, reporter_for_gui

# ``VoicePipeline`` is deliberately NOT imported at module level: we
# import it inside ``_build_pipeline`` so the test fixture's monkeypatch
# of ``sys.modules['app.voice.pipeline']`` is honoured. The
# ``TYPE_CHECKING`` import below is only seen by type checkers and
# keeps IDEs / mypy happy without triggering a real import at
# runtime.
if TYPE_CHECKING:
    from app.voice.pipeline import VoicePipeline

# ``app.runtime`` is a lightweight module: it pulls in only
# ``app.builders`` / ``app.db`` / ``app.music.*`` / ``app.llm`` /
# ``app.orchestrator``, none of which import ``app.voice`` or the
# optional ``[voice]`` extra. Importing ``build_application_runtime``
# at the top of this module therefore keeps the phase-1 environment
# importable (``python -c "import app.voice_cli"`` works without
# numpy / sounddevice / FunASR) while letting tests monkeypatch
# ``app.voice_cli.build_application_runtime`` directly.
from app.runtime import build_application_runtime

logger = logging.getLogger(__name__)


EXIT_OK = 0
EXIT_NO_SPEECH = 2
EXIT_CONFIG = 3
EXIT_DEPENDENCY = 4
EXIT_DEVICE = 5
EXIT_RUNTIME = 6
EXIT_STARTUP_ERROR = 7


class _ContinuousVoiceFatal(Exception):
    """Stop continuous mode after a microphone or dependency failure."""

    def __init__(self, exit_code: int) -> None:
        self.exit_code = exit_code


class _BargeInMonitor:
    """Own one microphone capture running concurrently with a TTS reply."""

    def __init__(self, pipeline: Any, settings: Settings) -> None:
        self.pipeline = pipeline
        self.settings = settings
        self.cancel_event = Event()
        self.stop_event = Event()
        self.speech_started = Event()
        self.task: asyncio.Task[Any] | None = None
        self.cancel_stream: Callable[[], None] | None = None

    def confirm_speech(self) -> None:
        self.speech_started.set()
        self.cancel_event.set()
        if self.cancel_stream is not None:
            try:
                self.cancel_stream()
            except Exception as exc:  # noqa: BLE001
                logger.debug("could not cancel active TTS response: %s", exc)

    async def start(self) -> None:
        if self.task is not None:
            return
        self.task = asyncio.create_task(
            self.pipeline.capture_and_transcribe(
                self.settings.voice_record_seconds,
                archive_silence=self.settings.voice_continuous_save_rejected_capture,
                require_endpoint_speech=True,
                endpoint_start_speech_seconds=(
                    self.settings.voice_continuous_endpoint_start_speech_seconds
                ),
                endpoint_min_speech_seconds=(
                    self.settings.voice_continuous_endpoint_min_speech_seconds
                ),
                endpoint_energy_threshold=(
                    self.settings.voice_continuous_endpoint_energy_threshold
                ),
                endpoint_noise_multiplier=(
                    self.settings.voice_continuous_endpoint_noise_multiplier
                ),
                on_endpoint_speech_started=self.confirm_speech,
                endpoint_stop_event=self.stop_event,
            )
        )

    async def finish(self) -> Any | None:
        if self.task is None:
            return None
        try:
            return await self.task
        except NoSpeechDetected:
            return None


# Optional visible delay before capture. Push-to-talk starts immediately by
# default so short commands do not pay an unnecessary two-second penalty.
# Kept module-level so tests and local experiments can monkeypatch it.
PRE_RECORD_DELAY_SECONDS: float = 0.0


# Trailing punctuation we are happy to strip from a recognised
# transcript. The regex is anchored at end-of-string and matches
# one or more punctuation tokens, but only when the run is
# **not** preceded by an ASCII letter or digit. That keeps internal
# abbreviations like ``"A.I."`` intact (``I.`` is preceded by the
# ASCII letter ``I``) while still cleaning up end-of-utterance
# clusters such as ``"Hello, world!"``, ``"暂停！"`` (CJK character
# before the ``！`` is non-ASCII-letter) and ``"你好？？"``.
_CN_PUNCT_RUN = re.compile(r"[。！？]+\s*$")
_ASCII_DOTS_RUN = re.compile(r"\.{2,}\s*$")
_ASCII_DOT_END = re.compile(r"(?<![A-Za-z0-9])\.\s*$")
_EMOJI_FORMAT_CHARS = {"\u200d", "\ufe0e", "\ufe0f", "\u20e3"}

# These corrections are deliberately narrow and are only applied to
# microphone transcripts. They cover confirmed SenseVoice homophone errors
# where the intended request is unambiguous; terminal text input remains
# literal and is never passed through this mapping.
_VOICE_HIGH_CONFIDENCE_CORRECTIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^给我介绍个诚实$"), "给我介绍个城市"),
)


# ---------------------------------------------------------------- CLI parsing


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.voice_cli",
        description=(
            "Voice CLI. Choose one of three modes: "
            "``--once`` (single-shot capture) or ``--assistant`` "
            "(push-to-talk), or ``--continuous`` (continuous voice with barge-in)."
        ),
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--once",
        action="store_true",
        help="Capture one utterance, print the transcript, exit.",
    )
    mode.add_argument(
        "--assistant",
        action="store_true",
        help="Push-to-talk loop that forwards each transcript to the "
        "ApplicationRuntime.orchestrator.",
    )
    mode.add_argument(
        "--continuous",
        action="store_true",
        help="After one Enter, run continuous voice turns with AEC barge-in until Ctrl+C.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Override the endpointed capture safety cap (must be > 0 and <= 60).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Override VOICE_INPUT_DEVICE (PortAudio device name or index).",
    )
    parser.add_argument(
        "--output-device",
        default=None,
        help="Override VOICE_OUTPUT_DEVICE (PortAudio device name or index).",
    )
    parser.add_argument(
        "--user-id",
        default="default-user",
        help="Long-term preferences are keyed on this id (default-user).",
    )
    parser.add_argument(
        "--session-id",
        default=None,
        help="Short-term conversation session id (default: random).",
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
        device = args.device.strip()
        if not device:
            raise SystemExit("--device must be a non-empty PortAudio device name or index")
        overrides["voice_input_device"] = int(device) if device.isdecimal() else device
    if args.output_device is not None:
        device = args.output_device.strip()
        if not device:
            raise SystemExit("--output-device must be a non-empty PortAudio device name or index")
        overrides["voice_output_device"] = int(device) if device.isdecimal() else device
    if not overrides:
        return settings
    return settings.model_copy(update=overrides)


# ---------------------------------------------------------------- builder


def _build_pipeline(
    settings: Settings,
    *,
    capture_sample_rate: int | None = None,
    aec_processor: Any | None = None,
    aec_reference_provider: Callable[[], bytes] | None = None,
    on_input_level: Callable[[float], None] | None = None,
) -> VoicePipeline:
    """Construct the four voice adapters inside a guarded import."""
    try:
        from app.voice.asr import SenseVoiceRecognizer
        from app.voice.recorder import SoundDeviceRecorder
        from app.voice.vad import FunASRVAD
    except ImportError as exc:
        from app.voice import VoiceDependencyError

        raise VoiceDependencyError(
            "缺少可选依赖，无法运行语音链路。请执行：\n    pip install -e '.[dev,voice]'"
        ) from exc

    active_capture_rate = capture_sample_rate or settings.voice_capture_sample_rate
    recorder = SoundDeviceRecorder(
        device=settings.voice_input_device,
        sample_rate=active_capture_rate,
        channels=settings.voice_channels,
        dtype="float32",
        noise_suppression=settings.voice_noise_suppression,
        automatic_gain_control=settings.voice_automatic_gain_control,
        highpass_hz=settings.voice_highpass_hz,
        agc_target_rms=settings.voice_agc_target_rms,
        noise_multiplier=settings.voice_endpoint_noise_multiplier,
        aec_processor=aec_processor,
        aec_reference_provider=aec_reference_provider,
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
    # ``from app.voice.pipeline import VoicePipeline`` is performed
    # inside this function so test fixtures that patch
    # ``sys.modules['app.voice.pipeline']`` see the fake and not the
    # real class loaded at module import time.
    from app.voice.pipeline import VoicePipeline

    return VoicePipeline(
        recorder=recorder,
        vad=vad,
        recognizer=recognizer,
        capture_sample_rate=active_capture_rate,
        asr_sample_rate=settings.voice_asr_sample_rate,
        vad_padding_ms=settings.voice_vad_padding_ms,
        endpoint_start_timeout_seconds=settings.voice_endpoint_start_timeout_seconds,
        endpoint_silence_seconds=settings.voice_endpoint_silence_seconds,
        endpoint_min_speech_seconds=settings.voice_endpoint_min_speech_seconds,
        endpoint_start_speech_seconds=settings.voice_endpoint_start_speech_seconds,
        endpoint_energy_threshold=settings.voice_endpoint_energy_threshold,
        endpoint_chunk_ms=settings.voice_endpoint_chunk_ms,
        endpoint_preroll_ms=settings.voice_endpoint_preroll_ms,
        recordings_directory=(
            Path(settings.voice_recordings_dir) if settings.voice_save_recordings else None
        ),
        save_processed_recordings=settings.voice_save_processed_recordings,
        on_input_level=on_input_level,
    )


def _format_error(exc: VoiceError) -> tuple[str, int]:
    from app.voice import (
        VoiceDependencyError,
        VoiceDeviceError,
        VoiceRecordingError,
        VoiceVADFailure,
    )

    if isinstance(exc, VoiceDependencyError):
        return (
            "缺少可选依赖，无法运行语音链路。请执行：\n    pip install -e '.[dev,voice]'",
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


# ---------------------------------------------------------------- transcript


def _strip_asr_emoji(text: str) -> str:
    """Remove emoji-like ASR artefacts while preserving ordinary text."""
    if not isinstance(text, str):
        return ""
    return "".join(
        char
        for char in text
        if unicodedata.category(char) != "So"
        and char not in _EMOJI_FORMAT_CHARS
        and not "\U0001F3FB" <= char <= "\U0001F3FF"
    )


def _normalize_transcript(text: str) -> str:
    """Lightly clean a transcript before handing it to the orchestrator.

    Rules (applied in order; each step only touches the very end of
    the string):

    1. Emoji-like ASR artefacts are removed everywhere in the transcript.
    2. ``str.strip()`` removes surrounding whitespace.
    3. A trailing run of Chinese / full-width punctuation
       (``。！？``) is stripped.
    4. A trailing run of two or more ASCII dots (``..`` / ``...``) is
       stripped — SenseVoice's trailing-dot artefact.
    5. A single trailing ASCII dot is stripped only when the
       previous character is **not** an ASCII letter or digit. This
       protects abbreviations like ``"A.I."`` while still cleaning up
       stray Chinese sentences such as ``"你好."``.

    Internal punctuation is never touched. ``"歌曲！Live？"`` keeps
    its internal ``！``; only the trailing ``？`` is stripped.
    """
    if not isinstance(text, str):
        return ""
    cleaned = _strip_asr_emoji(text).strip()
    # Strip the CJK end-of-sentence punctuation run (1+ chars).
    cleaned = _CN_PUNCT_RUN.sub("", cleaned)
    # Strip ``...`` (2+ ASCII dots).
    cleaned = _ASCII_DOTS_RUN.sub("", cleaned)
    # Strip a single ASCII dot only if the previous char is not an
    # ASCII letter / digit.
    cleaned = _ASCII_DOT_END.sub("", cleaned)
    # Strip trailing ASCII ``!`` / ``?`` (always — these are unambiguous
    # sentence-ending markers; they have no internal-abbreviation
    # semantics the way ``.`` does).
    cleaned = re.sub(r"[!?]+\s*$", "", cleaned)
    return cleaned


def _correct_voice_transcript(text: str) -> str:
    """Apply only explicit, high-confidence ASR corrections to voice input."""
    duplicated_broadcast = re.fullmatch(r"播{2,}放(?P<remainder>.+)", text)
    if duplicated_broadcast is not None:
        corrected = "播放" + duplicated_broadcast.group("remainder")
        logger.info("voice transcript corrected: %r -> %r", text, corrected)
        return corrected
    filler_generic_play = re.fullmatch(
        r"(?:嗯+|呃+|额+)[，,\s]*"
        r"(?P<command>(?:给我|帮我)?(?:播放|放|来)(?:一|1)?首?(?:歌|歌曲|音乐))",
        text,
    )
    if filler_generic_play is not None:
        corrected = filler_generic_play.group("command")
        logger.info("voice transcript corrected: %r -> %r", text, corrected)
        return corrected
    # SenseVoice occasionally doubles the leading command syllable. Restrict
    # this correction to an unambiguous music-command shape so titles such as
    # "放放假" remain literal text.
    duplicated_play = re.fullmatch(
        r"放{2,}((?:一|1)?首(?:他|她|它)(?:的)?.+)", text
    )
    if duplicated_play is not None:
        corrected = "放" + duplicated_play.group(1)
        logger.info("voice transcript corrected: %r -> %r", text, corrected)
        return corrected
    if text == "随便放手":
        corrected = "随便放首歌"
        logger.info("voice transcript corrected: %r -> %r", text, corrected)
        return corrected
    for pattern, replacement in _VOICE_HIGH_CONFIDENCE_CORRECTIONS:
        if pattern.fullmatch(text):
            logger.info("voice transcript corrected: %r -> %r", text, replacement)
            return replacement
    return text


# ---------------------------------------------------------------- --once


async def _run_once(settings: Settings) -> int:
    try:
        pipeline = _build_pipeline(settings)
    except VoiceError as exc:
        message, code = _format_error(exc)
        print(message)
        return code

    await _announce_recording_start(settings)
    capture_started = time.perf_counter()

    try:
        result = await pipeline.capture_and_transcribe(settings.voice_record_seconds)
    except NoSpeechDetected:
        _print_saved_recording_path(pipeline)
        print("没有检测到语音。")
        return EXIT_NO_SPEECH
    except VoiceError as exc:
        _print_saved_recording_path(pipeline)
        message, code = _format_error(exc)
        print(message)
        return code

    _print_saved_recording_path(pipeline)
    capture_elapsed = time.perf_counter() - capture_started
    capture_seconds, recognition_seconds = _pipeline_stage_timings(
        pipeline, fallback_total_seconds=capture_elapsed
    )
    print(f"识别结果：{_strip_asr_emoji(result.text)}")
    print(
        f"capture_sample_rate={settings.voice_capture_sample_rate} "
        f"asr_sample_rate={settings.voice_asr_sample_rate} "
        f"max_duration={settings.voice_record_seconds}s "
        f"capture_elapsed={capture_seconds:.3f}s "
        f"recognition_elapsed={recognition_seconds:.3f}s "
        f"asr_inference={result.inference_seconds:.3f}s"
    )
    return EXIT_OK


# ---------------------------------------------------------------- assistant sessions


async def _start_assistant_session(
    settings: Settings,
    tts_synthesizer: Any | None = None,
    audio_player: Any | None = None,
    *,
    coordinated_audio: bool = False,
) -> tuple[int, tuple[Any, Any, Any, Any] | None]:
    """Build the voice pipeline, application runtime, and TTS adapters once."""
    reporter = reporter_for_gui()
    reporter.status("starting", message="正在准备语音助手")
    coordinator = None
    player_override = None
    if coordinated_audio and audio_player is None:
        try:
            if settings.voice_endpoint_chunk_ms % 10:
                raise ValueError("VOICE_ENDPOINT_CHUNK_MS 必须是 10ms 的整数倍才能启用 AEC")
            from app.music.player import MpvPlayer  # noqa: WPS433
            from app.voice.audio_coordinator import VoiceAudioCoordinator  # noqa: WPS433

            coordinator = VoiceAudioCoordinator(
                Path(settings.mpv_socket_dir or "/tmp"),
                tts_sample_rate=settings.minimax_tts_sample_rate,
                sample_rate=settings.voice_aec_sample_rate,
                output_device=settings.voice_output_device,
                on_output_level=reporter.speaker_level if reporter.enabled else None,
            )
            coordinator.start()
            from app.voice.aec import WebRTCAecProcessor  # noqa: WPS433

            pipeline_kwargs: dict[str, Any] = {
                "capture_sample_rate": settings.voice_aec_sample_rate,
                "aec_processor": WebRTCAecProcessor(
                    sample_rate=settings.voice_aec_sample_rate,
                    delay_ms=settings.voice_aec_delay_ms,
                ),
                "aec_reference_provider": coordinator.take_aec_reference,
            }
            if reporter.enabled:
                pipeline_kwargs["on_input_level"] = reporter.microphone_level
            pipeline = _build_pipeline(settings, **pipeline_kwargs)
            player_override = MpvPlayer(
                mpv_binary=settings.mpv_binary,
                socket_dir=Path(settings.mpv_socket_dir or "/tmp"),
                pcm_output_path=coordinator.music_fifo.path,
                pcm_sample_rate=settings.voice_aec_sample_rate,
            )
        except Exception as exc:  # noqa: BLE001
            if coordinator is not None:
                coordinator.close()
            reporter.close()
            print(f"语音助手启动失败：统一音频输出不可用：{exc}")
            return EXIT_STARTUP_ERROR, None
    else:
        try:
            pipeline_kwargs = {}
            if reporter.enabled:
                pipeline_kwargs["on_input_level"] = reporter.microphone_level
            pipeline = _build_pipeline(settings, **pipeline_kwargs)
        except VoiceError as exc:
            message, code = _format_error(exc)
            reporter.close()
            print(message)
            return code, None

    print("正在加载语音识别模型...")
    try:
        warm_up = getattr(pipeline, "warm_up", None)
        if callable(warm_up):
            await warm_up()
    except Exception as exc:  # noqa: BLE001
        if coordinator is not None:
            coordinator.close()
        reporter.close()
        print(f"语音助手启动失败：{exc}")
        return EXIT_STARTUP_ERROR, None

    # The runtime builder is bound at module import time so tests can
    # monkeypatch it without loading the real provider/player stack.
    try:
        runtime = await build_application_runtime(
            settings,
            player_override=player_override,
            audio_coordinator=coordinator,
        )
    except Exception as exc:  # noqa: BLE001
        # ``build_application_runtime`` is responsible for cleaning up
        # any partially-constructed Provider / Player; the partial
        # voice-pipeline state is not owned by the ApplicationRuntime
        # and does not need explicit cleanup.
        if coordinator is not None:
            coordinator.close()
        reporter.close()
        print(f"语音助手启动失败：{exc}")
        return EXIT_STARTUP_ERROR, None

    # TTS adapter + local audio player. These are injected so the test suite
    # can swap them out with fakes; production uses MiniMax streaming PCM.
    # Allow the runtime to carry a pre-injected TTS / audio player
    # (used by tests). If absent, build the real production adapters.
    if tts_synthesizer is None:
        tts_synthesizer = getattr(runtime, "tts_synthesizer", None)
    if audio_player is None:
        audio_player = getattr(runtime, "audio_player", None)
    if audio_player is None and coordinator is not None:
        audio_player = coordinator
    if tts_synthesizer is None or audio_player is None:
        from app.voice.audio_player import VoiceAudioPlayer  # noqa: WPS433
        from app.voice.tts import MiniMaxStreamingTTSSynthesizer  # noqa: WPS433

        if tts_synthesizer is None:
            tts_synthesizer = MiniMaxStreamingTTSSynthesizer(
                api_key=settings.minimax_api_key,
                model=settings.minimax_tts_model,
                voice_id=settings.minimax_tts_voice_id,
                sample_rate=settings.minimax_tts_sample_rate,
                base_url=settings.minimax_tts_base_url,
                connect_timeout_seconds=settings.minimax_tts_connect_timeout_seconds,
                first_audio_timeout_seconds=settings.minimax_tts_first_audio_timeout_seconds,
                read_timeout_seconds=settings.minimax_tts_read_timeout_seconds,
            )
        if audio_player is None:
            audio_player = VoiceAudioPlayer()

    runtime.gui_event_reporter = reporter
    return EXIT_OK, (pipeline, runtime, tts_synthesizer, audio_player)


# ---------------------------------------------------------------- --assistant


async def _run_assistant(
    settings: Settings,
    user_id: str,
    session_id: str,
    input_reader: Callable[[], Awaitable[str]] | None = None,
    tts_synthesizer: Any | None = None,
    audio_player: Any | None = None,
) -> int:
    """Run the terminal push-to-talk assistant loop.

    The pipeline and the runtime are both built exactly once and stay
    alive for the lifetime of the loop. Single-turn failures (VAD
    miss, ASR error, orchestrator exception) print a friendly line and
    continue; the loop only terminates on ``/quit`` or ``Ctrl+C``.
    """
    code, session = await _start_assistant_session(
        settings,
        tts_synthesizer=tts_synthesizer,
        audio_player=audio_player,
    )
    if session is None:
        return code
    pipeline, runtime, tts_synthesizer, audio_player = session

    print("语音音乐助手已启动")
    print(f"user_id = {user_id}")
    print(f"session_id = {session_id}")
    print("直接输入文字可对话；按回车开始录音；输入 /help 查看命令。")

    reader = input_reader if input_reader is not None else await _default_input_reader()

    try:
        while True:
            try:
                line = await reader()
            except EOFError:
                break
            except asyncio.CancelledError:
                raise
            text = (line or "").strip()
            if not text:
                # Bare Enter: record one utterance.
                await _assistant_turn(
                    pipeline,
                    runtime,
                    settings,
                    user_id,
                    session_id,
                    tts_synthesizer=tts_synthesizer,
                    audio_player=audio_player,
                )
                continue
            if text in ("/help", "?", "？"):
                print(_ASSISTANT_HELP)
                continue
            if text == "/state":
                try:
                    playback = await runtime.orchestrator.playback(session_id)
                    print(format_playback_state(playback))
                except Exception as exc:  # noqa: BLE001
                    print(f"助手> 抱歉，处理 /state 时出错：{exc}")
                continue
            if text == "/new":
                session_id = f"s-{uuid.uuid4().hex[:8]}"
                print(f"已切换到新 session: {session_id}")
                continue
            if text == "/quit":
                break
            # Typed text is deliberately passed through untouched (apart from
            # ``strip`` above), matching app.cli. Only ASR output gets the
            # conservative punctuation cleanup in ``_assistant_turn``.
            await _assistant_text_turn(
                runtime,
                settings,
                user_id,
                session_id,
                text,
                tts_synthesizer=tts_synthesizer,
                audio_player=audio_player,
            )
    finally:
        await runtime.close()
        _close_gui_reporter(runtime)

    print("\n再见。")
    return EXIT_OK


# ---------------------------------------------------------------- --continuous


async def _run_continuous(
    settings: Settings,
    user_id: str,
    session_id: str,
    input_reader: Callable[[], Awaitable[str]] | None = None,
    tts_synthesizer: Any | None = None,
    audio_player: Any | None = None,
) -> int:
    """Run a no-wake-word continuous conversation with AEC barge-in.

    The caller presses Enter once after startup. Each later turn is driven by
    endpointing: no confirmed speech retries silently, while successful and
    recoverable failed turns return to listening after their terminal output.
    Ctrl+C is the only exit path after listening has begun.
    """
    code, session = await _start_assistant_session(
        settings,
        tts_synthesizer=tts_synthesizer,
        audio_player=audio_player,
        coordinated_audio=True,
    )
    if session is None:
        return code
    pipeline, runtime, tts_synthesizer, audio_player = session
    reader = input_reader if input_reader is not None else await _default_input_reader()

    print("连续语音模式已启动")
    print(f"user_id = {user_id}")
    print(f"session_id = {session_id}")
    print("按回车开始持续监听；开始后使用 Ctrl+C 退出。")

    try:
        while True:
            try:
                line = await reader()
            except EOFError:
                return EXIT_OK
            except asyncio.CancelledError:
                raise
            if not (line or "").strip():
                break
            print("连续语音模式只能按回车开始；开始后使用 Ctrl+C 退出。")

        await _announce_recording_start(settings)
        print("正在监听...")
        _set_gui_status(runtime, "listening", "正在聆听")
        while True:
            visible = await _continuous_turn(
                pipeline,
                runtime,
                settings,
                user_id,
                session_id,
                tts_synthesizer=tts_synthesizer,
                audio_player=audio_player,
            )
            if visible:
                print("正在监听...")
    except _ContinuousVoiceFatal as exc:
        return exc.exit_code
    finally:
        await runtime.close()
        _close_gui_reporter(runtime)


async def _continuous_turn(
    pipeline: VoicePipeline,
    runtime: Any,
    settings: Settings,
    user_id: str,
    session_id: str,
    *,
    tts_synthesizer: Any,
    audio_player: Any,
) -> bool:
    """Run one continuous-mode turn and report whether it printed output."""
    from app.voice import VoiceDependencyError, VoiceDeviceError, VoiceRecordingError

    turn_started = time.perf_counter()
    _set_gui_status(runtime, "listening", "正在聆听")
    capture_started = time.perf_counter()
    try:
        result = await pipeline.capture_and_transcribe(
            settings.voice_record_seconds,
            archive_silence=settings.voice_continuous_save_rejected_capture,
            require_endpoint_speech=True,
            endpoint_start_speech_seconds=(
                settings.voice_continuous_endpoint_start_speech_seconds
            ),
            endpoint_min_speech_seconds=(
                settings.voice_continuous_endpoint_min_speech_seconds
            ),
            endpoint_energy_threshold=settings.voice_continuous_endpoint_energy_threshold,
            endpoint_noise_multiplier=settings.voice_continuous_endpoint_noise_multiplier,
        )
    except NoSpeechDetected:
        if not bool(getattr(pipeline, "last_endpoint_speech_detected", False)):
            if settings.voice_continuous_save_rejected_capture:
                _print_saved_recording_path(pipeline)
                print("调试：未确认近讲语音，已跳过识别。")
            return False
        _print_saved_recording_path(pipeline)
        print("没有检测到语音。")
        return True
    except (VoiceDeviceError, VoiceDependencyError, VoiceRecordingError) as exc:
        message, code = _format_error(exc)
        print(message)
        raise _ContinuousVoiceFatal(code) from exc
    except VoiceError as exc:
        _print_saved_recording_path(pipeline)
        message, _code = _format_error(exc)
        print(message)
        return True
    except Exception as exc:  # noqa: BLE001
        _print_saved_recording_path(pipeline)
        print(f"语音链路异常：{exc}")
        return True

    _print_saved_recording_path(pipeline)
    capture_elapsed = time.perf_counter() - capture_started
    capture_seconds, recognition_seconds = _pipeline_stage_timings(
        pipeline, fallback_total_seconds=capture_elapsed
    )
    transcript = _strip_asr_emoji(result.text)
    normalized = _correct_voice_transcript(_normalize_transcript(transcript))
    if not normalized:
        return False

    while normalized:
        print(f"识别结果：{transcript}")
        _set_gui_transcript(runtime, transcript)
        _set_gui_status(runtime, "thinking", "正在理解")
        coordinator = getattr(runtime, "audio_coordinator", None)
        monitor = _BargeInMonitor(pipeline, settings) if coordinator is not None else None
        await _handle_assistant_text(
            runtime,
            settings,
            user_id,
            session_id,
            normalized,
            capture_seconds=capture_seconds,
            recognition_seconds=recognition_seconds,
            turn_started=turn_started,
            tts_synthesizer=tts_synthesizer,
            audio_player=audio_player,
            barge_in_monitor=monitor,
        )
        if monitor is None:
            return True
        try:
            result = await monitor.finish()
        except (VoiceDeviceError, VoiceDependencyError, VoiceRecordingError) as exc:
            message, code = _format_error(exc)
            print(message)
            raise _ContinuousVoiceFatal(code) from exc
        except VoiceError as exc:
            message, _code = _format_error(exc)
            print(message)
            return True
        if result is None or not monitor.speech_started.is_set():
            return True
        _print_saved_recording_path(pipeline)
        transcript = _strip_asr_emoji(result.text)
        normalized = _correct_voice_transcript(_normalize_transcript(transcript))
        capture_seconds, recognition_seconds = _pipeline_stage_timings(
            pipeline, fallback_total_seconds=0.0
        )
        turn_started = time.perf_counter()
    return True


_ASSISTANT_HELP = """命令：
  直接输入文字 以文本方式和语音助手对话（回复仍会语音播报）
  按回车      录制一次语音并交给助手
  /help       显示此帮助
  /state      显示当前播放状态
  /new        创建新 session（保留 user_id 长期偏好）
  /quit       退出程序"""


async def _default_input_reader() -> Callable[[], Awaitable[str]]:
    """Return an async ``input()`` reader bound to the running loop.

    ``input()`` is blocking; we offload it to the default executor so
    the event loop stays responsive (the same pattern used by the
    text CLI).
    """
    loop = asyncio.get_running_loop()

    def _blocking() -> str:
        try:
            return input("你> ")
        except StopIteration:
            return "/quit"

    async def _read() -> str:
        return await loop.run_in_executor(None, _blocking)

    return _read


async def _announce_recording_start(settings: Settings | None = None) -> None:
    """Give a short audible cue, then begin the deliberate-speech window."""
    if PRE_RECORD_DELAY_SECONDS > 0:
        print(f"{PRE_RECORD_DELAY_SECONDS:g} 秒后开始录音……")
        await asyncio.sleep(PRE_RECORD_DELAY_SECONDS)
    if settings is None or settings.voice_start_tone:
        await _play_start_tone()
    print("开始录音，请说话；说完后会自动识别。")


async def _play_start_tone() -> None:
    """Best-effort 70 ms cue; an unavailable output device must not block input."""
    try:
        import numpy as np  # type: ignore[import-not-found]
        import sounddevice as sd  # type: ignore[import-not-found]

        sample_rate = 16_000
        samples = np.arange(int(sample_rate * 0.07), dtype=np.float32)
        tone = 0.08 * np.sin(2 * np.pi * 880.0 * samples / sample_rate)

        def _play() -> None:
            sd.play(tone, samplerate=sample_rate)
            sd.wait()

        await asyncio.to_thread(_play)
    except Exception as exc:  # noqa: BLE001
        # The terminal text cue is sufficient on headless or output-less
        # setups. Do not fail a microphone turn because playback is absent.
        logger.debug("unable to play voice capture start tone: %s", exc)


def _print_turn_timing(
    *,
    capture_seconds: float,
    recognition_seconds: float,
    orchestrator_seconds: float,
    tts_synthesis_seconds: float,
    tts_playback_seconds: float,
    total_seconds: float,
) -> None:
    """Print safe per-stage wall-clock timings for a completed assistant turn."""
    print(
        "本轮耗时："
        f"采集 {capture_seconds:.3f}s，"
        f"识别 {recognition_seconds:.3f}s，"
        f"处理 {orchestrator_seconds:.3f}s，"
        f"TTS 合成 {tts_synthesis_seconds:.3f}s，"
        f"TTS 播放 {tts_playback_seconds:.3f}s，"
        f"总计 {total_seconds:.3f}s"
    )


def _pipeline_stage_timings(
    pipeline: VoicePipeline,
    *,
    fallback_total_seconds: float,
) -> tuple[float, float]:
    """Read pipeline timings without breaking lightweight external adapters."""
    timing = getattr(pipeline, "last_timing", None)
    capture_seconds = getattr(timing, "capture_seconds", None)
    recognition_seconds = getattr(timing, "recognition_seconds", None)
    if isinstance(capture_seconds, (int, float)) and isinstance(
        recognition_seconds, (int, float)
    ):
        return max(0.0, float(capture_seconds)), max(0.0, float(recognition_seconds))

    # Older test doubles and third-party adapters only expose a combined call.
    # Preserve a truthful total without inventing a recognition split for them.
    return max(0.0, fallback_total_seconds), 0.0


async def _assistant_turn(
    pipeline: VoicePipeline,
    runtime,
    settings: Settings,
    user_id: str,
    session_id: str,
    tts_synthesizer: Any,
    audio_player: Any,
) -> None:
    """One push-to-talk iteration. Always returns normally; per-turn
    errors are turned into a printed line.
    """
    turn_started = time.perf_counter()
    await _announce_recording_start(settings)
    capture_started = time.perf_counter()

    try:
        result = await pipeline.capture_and_transcribe(settings.voice_record_seconds)
    except NoSpeechDetected:
        _print_saved_recording_path(pipeline)
        print("没有检测到语音。")
        return
    except VoiceError as exc:
        _print_saved_recording_path(pipeline)
        message, _code = _format_error(exc)
        print(message)
        return
    except Exception as exc:  # noqa: BLE001
        # The voice pipeline is the part that can fail in exotic ways
        # we don't classify (e.g. soundfile write failure). Stay in
        # the loop, but don't dump a traceback to the user.
        _print_saved_recording_path(pipeline)
        print(f"语音链路异常：{exc}")
        return

    _print_saved_recording_path(pipeline)
    capture_elapsed = time.perf_counter() - capture_started
    capture_seconds, recognition_seconds = _pipeline_stage_timings(
        pipeline, fallback_total_seconds=capture_elapsed
    )
    transcript = _strip_asr_emoji(result.text)
    print(f"识别结果：{transcript}")
    _set_gui_transcript(runtime, transcript)
    normalized = _correct_voice_transcript(_normalize_transcript(transcript))
    if not normalized:
        print("没有识别到有效文字。")
        return

    await _handle_assistant_text(
        runtime,
        settings,
        user_id,
        session_id,
        normalized,
        capture_seconds=capture_seconds,
        recognition_seconds=recognition_seconds,
        turn_started=turn_started,
        tts_synthesizer=tts_synthesizer,
        audio_player=audio_player,
    )


def _print_saved_recording_path(pipeline: VoicePipeline) -> None:
    """Print the optional archive path without requiring all test doubles."""
    path = getattr(pipeline, "last_recording_path", None)
    if isinstance(path, Path):
        print(f"录音已保存：{path}")


async def _assistant_text_turn(
    runtime,
    settings: Settings,
    user_id: str,
    session_id: str,
    text: str,
    *,
    tts_synthesizer: Any,
    audio_player: Any,
) -> None:
    """Handle text entered at the voice CLI prompt.

    This is an input convenience, not a parallel business path: it uses the
    exact ``Orchestrator.handle(user_id, session_id, text)`` call as both the
    normal text CLI and recognised voice input. The reply is still spoken so
    this remains a voice-assistant session.
    """
    turn_started = time.perf_counter()
    await _handle_assistant_text(
        runtime,
        settings,
        user_id,
        session_id,
        text,
        capture_seconds=0.0,
        recognition_seconds=0.0,
        turn_started=turn_started,
        tts_synthesizer=tts_synthesizer,
        audio_player=audio_player,
    )


async def _handle_assistant_text(
    runtime,
    settings: Settings,
    user_id: str,
    session_id: str,
    text: str,
    *,
    capture_seconds: float,
    recognition_seconds: float,
    turn_started: float,
    tts_synthesizer: Any,
    audio_player: Any,
    barge_in_monitor: _BargeInMonitor | None = None,
) -> None:
    """Run the shared orchestrator/TTS response path for text from any source."""
    orchestrator_started = time.perf_counter()
    try:
        response = await runtime.orchestrator.handle(user_id, session_id, text)
    except Exception as exc:  # noqa: BLE001
        print(f"助手> 抱歉，处理请求时出错：{exc}")
        return

    orchestrator_elapsed = time.perf_counter() - orchestrator_started
    print(f"助手> {response.reply}")

    # A freshly-started song must not overlap its acknowledgement. Pause it
    # before synthesis (not merely before WAV playback), then resume only
    # after speech is completely done. Other chat replies retain the normal
    # ducking behaviour in ``_speak_reply``.
    paused_for_speech = await _pause_started_music_for_speech(response, runtime, session_id)
    try:
        # TTS + ducking. The reply is short-circuited silently if it is
        # empty; otherwise we always try to speak it, and we never let a
        # TTS / playback failure take the loop down.
        if not (response.reply or "").strip():
            _print_turn_timing(
                capture_seconds=capture_seconds,
                recognition_seconds=recognition_seconds,
                orchestrator_seconds=orchestrator_elapsed,
                tts_synthesis_seconds=0.0,
                tts_playback_seconds=0.0,
                total_seconds=time.perf_counter() - turn_started,
            )
            return
        _set_gui_status(runtime, "speaking", "正在播报")
        from app.voice.speech_text import prepare_speech_text  # noqa: WPS433

        speech_text = prepare_speech_text(
            response.reply, max_chars=settings.voice_tts_max_chars
        )
        if speech_text != response.reply:
            logger.debug("speech-only TTS text: %r", speech_text)
        if not speech_text:
            _print_turn_timing(
                capture_seconds=capture_seconds,
                recognition_seconds=recognition_seconds,
                orchestrator_seconds=orchestrator_elapsed,
                tts_synthesis_seconds=0.0,
                tts_playback_seconds=0.0,
                total_seconds=time.perf_counter() - turn_started,
            )
            return

        tts_synthesis_elapsed, tts_playback_elapsed = await _speak_reply(
            response_reply=speech_text,
            runtime=runtime,
            session_id=session_id,
            settings=settings,
            tts_synthesizer=tts_synthesizer,
            audio_player=audio_player,
            barge_in_monitor=barge_in_monitor,
        )
        _print_turn_timing(
            capture_seconds=capture_seconds,
            recognition_seconds=recognition_seconds,
            orchestrator_seconds=orchestrator_elapsed,
            tts_synthesis_seconds=tts_synthesis_elapsed,
            tts_playback_seconds=tts_playback_elapsed,
            total_seconds=time.perf_counter() - turn_started,
        )
    finally:
        if paused_for_speech:
            await _resume_music_after_speech(runtime, session_id)


async def _pause_started_music_for_speech(response: Any, runtime: Any, session_id: str) -> bool:
    """Pause a successful start/skip/resume until its reply is spoken."""
    from app.schemas import IntentType  # noqa: WPS433

    intent = getattr(response, "intent", None)
    playback = getattr(response, "playback", None)
    reply = str(getattr(response, "reply", "")).strip()
    if (
        getattr(intent, "type", None)
        not in {IntentType.PLAY, IntentType.NEXT, IntentType.PREVIOUS, IntentType.RESUME}
        or getattr(playback, "status", None) != "playing"
        # A failed PLAY can retain an older ``playing`` snapshot. Only these
        # local MusicService success replies prove that this exact turn
        # started, switched, or resumed a track.
        or not reply.startswith(("正在播放", "已继续播放"))
    ):
        return False
    music = runtime.orchestrator.music_service
    try:
        return bool(await music.pause_for_voice_reply(session_id))
    except Exception as exc:  # noqa: BLE001
        logger.debug("could not coordinate music before voice reply: %s", exc)
        return False


async def _resume_music_after_speech(runtime: Any, session_id: str) -> None:
    """Best-effort completion of a temporary voice-owned music pause."""
    try:
        await runtime.orchestrator.music_service.resume_after_voice_reply(session_id)
    except Exception as exc:  # noqa: BLE001
        logger.debug("could not resume music after voice reply: %s", exc)


def _set_gui_status(runtime: Any, value: str, message: str = "") -> None:
    """Publish optional UI state without coupling the CLI to a GUI toolkit."""
    reporter = getattr(runtime, "gui_event_reporter", None)
    if isinstance(reporter, VoiceGuiEventReporter):
        reporter.status(value, message=message)


def _set_gui_transcript(runtime: Any, text: str) -> None:
    reporter = getattr(runtime, "gui_event_reporter", None)
    if isinstance(reporter, VoiceGuiEventReporter):
        reporter.transcript(text)


def _close_gui_reporter(runtime: Any) -> None:
    reporter = getattr(runtime, "gui_event_reporter", None)
    if isinstance(reporter, VoiceGuiEventReporter):
        reporter.status("stopped", message="语音助手已停止")
        reporter.close()


async def _speak_reply(
    *,
    response_reply: str,
    runtime,
    session_id: str,
    settings: Settings,
    tts_synthesizer: Any,
    audio_player: Any,
    barge_in_monitor: _BargeInMonitor | None = None,
) -> tuple[float, float]:
    """Speak a reply and restore music even when the TTS provider fails.

    Volume ducking is applied around the playback window: the music
    background volume is dropped to ``settings.voice_ducking_volume``
    (capped at the current volume) while the TTS clip plays, and
    restored to the original value once it finishes. The volume
    restore is in a ``finally`` so a TTS or playback error does not
    leave the user with a permanently low volume.

    Bluetooth headsets (eg AirPods) need a brief pause after
    voice playback returns so their internal sample-rate / routing
    state can settle before MPV resumes at the previous level. The
    pause is also taken in the ``finally`` block (before
    ``set_volume``) so it always executes.
    """
    from app.voice.errors import VoiceTTSFailure  # noqa: WPS433

    music = runtime.orchestrator.music_service
    synthesis_elapsed = 0.0
    playback_elapsed = 0.0
    original_volume: int | None = None
    ducked = False

    async def _duck_before_audio() -> None:
        nonlocal original_volume, ducked
        snapshot = None
        try:
            snapshot = await music.snapshot_dto(session_id)
        except Exception as exc:  # noqa: BLE001
            logger.debug("ducking snapshot failed: %s", exc)
        if snapshot is None or snapshot.status != "playing":
            return
        original_volume = snapshot.volume
        target = min(snapshot.volume, settings.voice_ducking_volume)
        if target < snapshot.volume:
            try:
                await music.set_volume(session_id, target)
                ducked = True
            except Exception as exc:  # noqa: BLE001
                logger.debug("ducking set_volume failed: %s", exc)

    try:
        synthesis_started = time.perf_counter()
        try:
            chunks = iter(tts_synthesizer.stream_pcm(response_reply))
            # Do not lower music while MiniMax is only connecting. The first
            # valid PCM chunk proves there is speech to play.
            first_chunk = next(chunks)
        except StopIteration:
            print("TTS 合成失败：MiniMax TTS 未返回可播放音频")
            return synthesis_elapsed, playback_elapsed
        except VoiceTTSFailure as exc:
            print(f"TTS 合成失败：{exc}")
            return synthesis_elapsed, playback_elapsed
        except Exception as exc:  # noqa: BLE001
            print(f"TTS 合成异常：{exc}")
            return synthesis_elapsed, playback_elapsed
        synthesis_elapsed = time.perf_counter() - synthesis_started
        await _duck_before_audio()
        if barge_in_monitor is not None:
            cancel_stream = getattr(tts_synthesizer, "cancel_current_stream", None)
            if callable(cancel_stream):
                barge_in_monitor.cancel_stream = cancel_stream
            await barge_in_monitor.start()
        playback_started = time.perf_counter()
        try:
            # Audio rendering blocks for its duration. Keep it off the event
            # loop so the active barge-in capture can signal cancellation.
            playback_kwargs: dict[str, Any] = {
                "sample_rate": tts_synthesizer.sample_rate,
            }
            if barge_in_monitor is not None:
                playback_kwargs["cancel_event"] = barge_in_monitor.cancel_event
            completed = await asyncio.to_thread(
                audio_player.play_pcm_stream,
                chain((first_chunk,), chunks),
                **playback_kwargs,
            )
            if completed is False:
                close = getattr(chunks, "close", None)
                if callable(close):
                    close()
                logger.info("TTS reply interrupted by confirmed near speech")
        except Exception as exc:  # noqa: BLE001
            print(f"播放 TTS 失败：{exc}")
            return synthesis_elapsed, playback_elapsed
        playback_elapsed = time.perf_counter() - playback_started
        return synthesis_elapsed, playback_elapsed
    finally:
        if barge_in_monitor is not None and not barge_in_monitor.speech_started.is_set():
            barge_in_monitor.stop_event.set()
        # 1. Give Bluetooth audio devices a moment to reset their
        # internal sample-rate / routing state before we restore
        # MPV's level. The delay runs even if synthesis / playback
        # failed so a stale low volume does not leak across turns.
        try:
            delay = float(settings.voice_bluetooth_restore_delay or 0.0)
        except Exception:  # noqa: BLE001
            delay = 0.0
        if delay > 0:
            try:
                await asyncio.sleep(delay)
            except Exception as exc:  # noqa: BLE001
                logger.debug("bluetooth restore sleep failed: %s", exc)
        # 2. Restore the original music background volume.
        if ducked and original_volume is not None:
            try:
                await music.set_volume(session_id, original_volume)
            except Exception as exc:  # noqa: BLE001
                logger.debug("ducking restore failed: %s", exc)

    return synthesis_elapsed, playback_elapsed


# ---------------------------------------------------------------- main


def _enable_orchestrator_turn_logs() -> None:
    """Show safe per-turn orchestration and catalog INFO logs in voice modes.

    The CLI intentionally leaves the root logger quiet, so ASR and HTTP
    libraries do not flood the terminal. Attach a dedicated handler instead
    of changing the root level; neither scoped logger emits user text or
    secrets in these INFO diagnostics.
    """
    for name in ("app.orchestrator", "app.music.service"):
        scoped_logger = logging.getLogger(name)
        if any(
            getattr(handler, "_music_agent_turn_log", False)
            for handler in scoped_logger.handlers
        ):
            continue
        handler = logging.StreamHandler()
        handler._music_agent_turn_log = True  # type: ignore[attr-defined]
        handler.setLevel(logging.INFO)
        handler.setFormatter(logging.Formatter("日志> %(message)s"))
        scoped_logger.addHandler(handler)
        scoped_logger.setLevel(logging.INFO)
        scoped_logger.propagate = False


def main(argv: list[str] | None = None) -> int:
    # The root logger remains quiet so audio dependencies do not flood the
    # terminal. Voice modes selectively enable safe turn and catalog traces.
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    try:
        settings = _resolve_settings(args, get_settings())
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001
        print(f"配置错误：{exc}")
        return EXIT_CONFIG

    if args.assistant or args.continuous:
        _enable_orchestrator_turn_logs()

    if args.once:
        try:
            return asyncio.run(_run_once(settings))
        except KeyboardInterrupt:
            print("\n已取消。")
            return EXIT_OK
        except Exception as exc:  # noqa: BLE001
            # DEBUG-only, no exc_info. The user-visible line is the
            # only output the operator should see on the CLI.
            logger.debug("voice_cli unexpected error: %s", exc)
            print(f"语音链路异常：{exc}")
            return EXIT_RUNTIME
    if args.assistant:
        user_id = args.user_id or "default-user"
        session_id = args.session_id or f"s-{uuid.uuid4().hex[:8]}"
        try:
            return asyncio.run(_run_assistant(settings, user_id, session_id))
        except KeyboardInterrupt:
            print("\n已取消。")
            return EXIT_OK
    if args.continuous:
        user_id = args.user_id or "default-user"
        session_id = args.session_id or f"s-{uuid.uuid4().hex[:8]}"
        try:
            return asyncio.run(_run_continuous(settings, user_id, session_id))
        except KeyboardInterrupt:
            print("\n已取消。")
            return EXIT_OK

    # argparse ``required=True`` group means we never reach here, but
    # keep a defensive fallback.
    return EXIT_CONFIG


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
