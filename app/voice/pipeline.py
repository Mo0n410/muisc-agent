"""Voice capture → resample → VAD → ASR pipeline.

The pipeline is intentionally narrow in scope for this batch:

    recorder → resample (to 16 kHz) → full WAV → VAD → speech clip WAV → ASR

No TTS, no ducking, no KWS, no AEC. A single
``capture_and_transcribe`` call performs one endpointed utterance;
``voice_cli`` is its only consumer.
"""

from __future__ import annotations

import asyncio
import logging
import tempfile
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from threading import Event
from typing import Any

import numpy as np

from app.voice.asr import SpeechRecognizer
from app.voice.errors import (
    NoSpeechDetected,
    VoiceDependencyError,
    VoiceRecordingError,
)
from app.voice.models import AudioBuffer, TranscriptionResult
from app.voice.recorder import AudioRecorder
from app.voice.resampler import resample_audio
from app.voice.vad import VoiceActivityDetector

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VoicePipelineTiming:
    """Wall-clock timings for the latest capture and recognition pass."""

    capture_seconds: float = 0.0
    recognition_seconds: float = 0.0


def _import_soundfile() -> Any:
    try:
        import soundfile as sf  # type: ignore[import-not-found]
    except Exception as exc:  # noqa: BLE001
        raise VoiceDependencyError(
            "缺少可选依赖 soundfile，请执行 pip install -e '.[dev,voice]'"
        ) from exc
    return sf


class VoicePipeline:
    """Wire the three adapters together."""

    def __init__(
        self,
        *,
        recorder: AudioRecorder,
        vad: VoiceActivityDetector,
        recognizer: SpeechRecognizer,
        capture_sample_rate: int,
        asr_sample_rate: int,
        vad_padding_ms: int = 200,
        endpoint_start_timeout_seconds: float = 3.0,
        endpoint_silence_seconds: float = 1.0,
        endpoint_min_speech_seconds: float = 0.25,
        endpoint_start_speech_seconds: float = 0.15,
        endpoint_energy_threshold: float = 0.012,
        endpoint_chunk_ms: int = 50,
        endpoint_preroll_ms: int = 400,
        recordings_directory: Path | None = None,
        save_processed_recordings: bool = True,
        on_input_level: Callable[[float], None] | None = None,
    ) -> None:
        if capture_sample_rate <= 0:
            raise ValueError(f"capture_sample_rate must be > 0, got {capture_sample_rate}")
        if asr_sample_rate <= 0:
            raise ValueError(f"asr_sample_rate must be > 0, got {asr_sample_rate}")
        if vad_padding_ms < 0:
            raise ValueError(f"vad_padding_ms must be >= 0, got {vad_padding_ms}")
        if endpoint_start_timeout_seconds <= 0:
            raise ValueError("endpoint_start_timeout_seconds must be > 0")
        if endpoint_silence_seconds <= 0:
            raise ValueError("endpoint_silence_seconds must be > 0")
        if endpoint_min_speech_seconds < 0:
            raise ValueError("endpoint_min_speech_seconds must be >= 0")
        if endpoint_start_speech_seconds < 0:
            raise ValueError("endpoint_start_speech_seconds must be >= 0")
        if not 0 < endpoint_energy_threshold <= 1:
            raise ValueError("endpoint_energy_threshold must be in (0, 1]")
        if endpoint_chunk_ms <= 0:
            raise ValueError("endpoint_chunk_ms must be > 0")
        if endpoint_preroll_ms < 0:
            raise ValueError("endpoint_preroll_ms must be >= 0")
        self._recorder = recorder
        self._vad = vad
        self._recognizer = recognizer
        self._capture_sample_rate = int(capture_sample_rate)
        self._asr_sample_rate = int(asr_sample_rate)
        self._vad_padding_ms = int(vad_padding_ms)
        self._endpoint_start_timeout_seconds = endpoint_start_timeout_seconds
        self._endpoint_silence_seconds = endpoint_silence_seconds
        self._endpoint_min_speech_seconds = endpoint_min_speech_seconds
        self._endpoint_start_speech_seconds = endpoint_start_speech_seconds
        self._endpoint_energy_threshold = endpoint_energy_threshold
        self._endpoint_chunk_ms = endpoint_chunk_ms
        self._endpoint_preroll_ms = endpoint_preroll_ms
        self._recordings_directory = recordings_directory
        self._save_processed_recordings = bool(save_processed_recordings)
        self._on_input_level = on_input_level
        self._last_recording_path: Path | None = None
        self._last_timing = VoicePipelineTiming()
        self._last_endpoint_speech_detected = False

    @property
    def last_recording_path(self) -> Path | None:
        """Path of the most recently archived microphone input, if enabled."""
        return self._last_recording_path

    @property
    def last_timing(self) -> VoicePipelineTiming:
        """Measured capture and recognition durations for the latest turn."""
        return self._last_timing

    @property
    def last_endpoint_speech_detected(self) -> bool:
        """Whether endpointing confirmed speech during the latest capture."""
        return self._last_endpoint_speech_detected

    async def warm_up(self) -> None:
        """Load VAD and ASR models without opening the microphone.

        Test doubles and third-party adapters need not implement a warm-up
        hook; production FunASR adapters do, and their exceptions deliberately
        abort assistant startup.
        """
        for adapter in (self._vad, self._recognizer):
            warm_up = getattr(adapter, "warm_up", None)
            if callable(warm_up):
                await asyncio.to_thread(warm_up)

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
        on_endpoint_speech_started: Callable[[], None] | None = None,
        endpoint_stop_event: Event | None = None,
    ) -> TranscriptionResult:
        if endpoint_start_speech_seconds is not None and endpoint_start_speech_seconds <= 0:
            raise ValueError("endpoint_start_speech_seconds must be > 0")
        if endpoint_min_speech_seconds is not None and endpoint_min_speech_seconds < 0:
            raise ValueError("endpoint_min_speech_seconds must be >= 0")
        if endpoint_energy_threshold is not None and not 0 < endpoint_energy_threshold <= 1:
            raise ValueError("endpoint_energy_threshold must be in (0, 1]")
        if endpoint_noise_multiplier is not None and endpoint_noise_multiplier < 1:
            raise ValueError("endpoint_noise_multiplier must be >= 1")
        self._last_timing = VoicePipelineTiming()
        self._last_endpoint_speech_detected = False
        self._last_recording_path = None
        # 1) Capture. SoundDeviceRecorder provides endpointed capture;
        # keep the fixed-window fallback for small test doubles and external
        # AudioRecorder implementations that have not adopted it yet.
        capture_started = time.perf_counter()
        try:
            endpoint_capture = getattr(self._recorder, "record_until_silence", None)
            if callable(endpoint_capture):
                endpoint_kwargs = dict(
                    max_duration_seconds=duration_seconds,
                    start_timeout_seconds=min(
                        self._endpoint_start_timeout_seconds, duration_seconds
                    ),
                    silence_seconds=self._endpoint_silence_seconds,
                    min_speech_seconds=(
                        endpoint_min_speech_seconds
                        if endpoint_min_speech_seconds is not None
                        else self._endpoint_min_speech_seconds
                    ),
                    start_speech_seconds=(
                        endpoint_start_speech_seconds
                        if endpoint_start_speech_seconds is not None
                        else self._endpoint_start_speech_seconds
                    ),
                    energy_threshold=(
                        endpoint_energy_threshold
                        if endpoint_energy_threshold is not None
                        else self._endpoint_energy_threshold
                    ),
                    noise_multiplier=endpoint_noise_multiplier,
                    chunk_ms=self._endpoint_chunk_ms,
                    preroll_ms=self._endpoint_preroll_ms,
                )
                # Preserve compatibility with existing recorder adapters:
                # barge-in-only controls are absent unless actively requested.
                if on_endpoint_speech_started is not None:
                    endpoint_kwargs["on_speech_start"] = on_endpoint_speech_started
                if self._on_input_level is not None:
                    endpoint_kwargs["on_level"] = self._on_input_level
                if endpoint_stop_event is not None:
                    endpoint_kwargs["stop_event"] = endpoint_stop_event
                raw_buffer = await endpoint_capture(**endpoint_kwargs)
                self._last_endpoint_speech_detected = bool(
                    getattr(self._recorder, "last_endpoint_speech_detected", True)
                )
            else:
                raw_buffer = await self._recorder.record(duration_seconds)
                self._last_endpoint_speech_detected = True
        finally:
            self._last_timing = VoicePipelineTiming(
                capture_seconds=time.perf_counter() - capture_started
            )

        if require_endpoint_speech and not self._last_endpoint_speech_detected:
            if archive_silence:
                self._archive_captured_buffers(raw_buffer)
            raise NoSpeechDetected("端点未确认近讲语音")

        recognition_started = time.perf_counter()
        try:
            return await self._recognize_captured_buffer(
                raw_buffer, archive_silence=archive_silence
            )
        finally:
            self._last_timing = VoicePipelineTiming(
                capture_seconds=self._last_timing.capture_seconds,
                recognition_seconds=time.perf_counter() - recognition_started,
            )

    async def _recognize_captured_buffer(
        self,
        raw_buffer: AudioBuffer,
        *,
        archive_silence: bool = True,
    ) -> TranscriptionResult:
        if raw_buffer.sample_rate != self._capture_sample_rate:
            raise VoiceRecordingError(
                f"录音采样率 {raw_buffer.sample_rate} 与配置 {self._capture_sample_rate} 不一致"
            )
        # ``SoundDeviceRecorder`` retains the corresponding untouched capture
        # for calibration. The processed buffer is what endpointing, VAD and
        # ASR consume. Keeping both locally makes recognition regressions
        # diagnosable without pretending the raw microphone signal was used.
        if self._last_endpoint_speech_detected or archive_silence:
            self._archive_captured_buffers(raw_buffer)

        # 2) Resample to 16 kHz for VAD + ASR.
        asr_buffer = resample_audio(raw_buffer, self._asr_sample_rate)

        # 3) Write full WAV, run VAD, write speech clip, run ASR. The
        #    TemporaryDirectory guarantees cleanup even if an exception
        #    is raised mid-flight.
        with tempfile.TemporaryDirectory(prefix="ma-voice-") as tmp_dir:
            tmp = Path(tmp_dir)
            full_wav = tmp / "full.wav"
            self._write_wav(asr_buffer, full_wav)
            logger.debug("wrote full WAV: %s (%.2f s)", full_wav, asr_buffer.duration_seconds)

            # VAD and ASR are synchronous, CPU-bound, and can take
            # hundreds of milliseconds per call. Run them in a worker
            # thread so the asyncio event loop stays responsive.
            # Both run sequentially (VAD before ASR) — the speech
            # WAV must still exist on disk when ASR reads it.
            segments = await asyncio.to_thread(self._vad.detect, full_wav)
            if not segments:
                raise NoSpeechDetected("VAD 未检测到语音")

            speech_buffer = self._clip_to_segments(asr_buffer, segments)
            if speech_buffer.samples.size == 0:
                raise NoSpeechDetected("裁剪后语音为空")

            speech_wav = tmp / "speech.wav"
            self._write_wav(speech_buffer, speech_wav)
            logger.debug(
                "wrote speech WAV: %s (%.2f s, segments=%d)",
                speech_wav,
                speech_buffer.duration_seconds,
                len(segments),
            )

            return await asyncio.to_thread(self._recognizer.transcribe, speech_wav)

    # ---------------------------------------------------------------- helpers

    def _archive_capture(self, buffer: AudioBuffer, *, kind: str, primary: bool) -> None:
        """Best-effort archive of microphone input for local inspection.

        The archive is written before VAD so recordings remain available when
        endpointing, VAD, or ASR rejects the utterance. This diagnostic output
        must never make a voice turn fail.
        """
        if self._recordings_directory is None:
            return

        try:
            directory = self._recordings_directory.expanduser()
            directory.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            target = directory / f"{kind}-{timestamp}-{uuid.uuid4().hex[:8]}.wav"
            temporary = target.with_suffix(".tmp.wav")
            self._write_wav(buffer, temporary)
            temporary.replace(target)
            if primary:
                self._last_recording_path = target.resolve()
            logger.info(
                "archived %s microphone capture: %s (%.2f s)",
                kind,
                target.resolve(),
                buffer.duration_seconds,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("unable to archive microphone input: %s", exc)

    def _archive_captured_buffers(self, raw_buffer: AudioBuffer) -> None:
        """Archive raw and processed buffers while preserving the input path."""
        original_buffer = getattr(self._recorder, "last_raw_buffer", None) or raw_buffer
        self._archive_capture(original_buffer, kind="input", primary=True)
        if self._save_processed_recordings and original_buffer is not raw_buffer:
            self._archive_capture(raw_buffer, kind="processed", primary=False)

    def _write_wav(self, buffer: AudioBuffer, path: Path) -> None:
        sf = _import_soundfile()
        # Always mono at this stage (resampler guarantees 1 channel).
        if buffer.channels == 1:
            mono = buffer.samples.reshape(-1)
        else:
            mono = buffer.samples.mean(axis=0)
        mono = np.asarray(mono, dtype=np.float32)
        try:
            sf.write(str(path), mono, buffer.sample_rate, subtype="PCM_16")
        except Exception as exc:  # noqa: BLE001
            raise VoiceDependencyError(f"写入 WAV 失败: {exc}") from exc

    def _clip_to_segments(self, buffer: AudioBuffer, segments: list[Any]) -> AudioBuffer:
        if not segments:
            raise NoSpeechDetected("VAD 未检测到语音")
        sr = buffer.sample_rate
        if buffer.channels == 1:
            n_samples = buffer.samples.shape[0]
        else:
            n_samples = buffer.samples.shape[1]
        total_ms = int(round(n_samples * 1000.0 / sr))
        if total_ms <= 0:
            raise NoSpeechDetected("音频总时长为 0")

        first_start = segments[0].start_ms
        last_end = segments[-1].end_ms
        # Validate that the segments fall inside the captured audio at
        # least once after padding.
        if first_start >= total_ms:
            raise NoSpeechDetected("VAD segment.start_ms 超出音频边界")
        if last_end <= 0:
            raise NoSpeechDetected("VAD segment.end_ms 非正")

        # Apply padding and clamp to the audio boundaries.
        start_ms = max(0, first_start - self._vad_padding_ms)
        end_ms = min(total_ms, last_end + self._vad_padding_ms)

        start_sample = int(start_ms * sr / 1000)
        end_sample = min(n_samples, int(end_ms * sr / 1000))
        if end_sample <= start_sample:
            # Window fell outside the audio entirely, or to zero width.
            raise NoSpeechDetected("裁剪后语音为空")

        if buffer.channels == 1:
            clipped_samples = buffer.samples[start_sample:end_sample].astype(np.float32, copy=True)
        else:
            clipped_samples = buffer.samples[:, start_sample:end_sample].astype(
                np.float32, copy=True
            )
        return AudioBuffer(samples=clipped_samples, sample_rate=sr, channels=buffer.channels)
