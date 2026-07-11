"""Voice capture → resample → VAD → ASR pipeline.

The pipeline is intentionally narrow in scope for this batch:

    recorder → resample (to 16 kHz) → full WAV → VAD → speech clip WAV → ASR

No TTS, no ducking, no KWS, no AEC, no streaming. A single
``capture_and_transcribe`` call performs one shot; ``voice_cli`` is
its only consumer.
"""

from __future__ import annotations

import asyncio
import logging
import tempfile
from pathlib import Path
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
    ) -> None:
        if capture_sample_rate <= 0:
            raise ValueError(f"capture_sample_rate must be > 0, got {capture_sample_rate}")
        if asr_sample_rate <= 0:
            raise ValueError(f"asr_sample_rate must be > 0, got {asr_sample_rate}")
        if vad_padding_ms < 0:
            raise ValueError(f"vad_padding_ms must be >= 0, got {vad_padding_ms}")
        self._recorder = recorder
        self._vad = vad
        self._recognizer = recognizer
        self._capture_sample_rate = int(capture_sample_rate)
        self._asr_sample_rate = int(asr_sample_rate)
        self._vad_padding_ms = int(vad_padding_ms)

    async def capture_and_transcribe(
        self,
        duration_seconds: float,
    ) -> TranscriptionResult:
        # 1) Capture.
        raw_buffer = await self._recorder.record(duration_seconds)
        if raw_buffer.sample_rate != self._capture_sample_rate:
            raise VoiceRecordingError(
                f"录音采样率 {raw_buffer.sample_rate} 与配置 {self._capture_sample_rate} 不一致"
            )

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

            return await asyncio.to_thread(
                self._recognizer.transcribe, speech_wav
            )

    # ---------------------------------------------------------------- helpers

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

    def _clip_to_segments(
        self, buffer: AudioBuffer, segments: list[Any]
    ) -> AudioBuffer:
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
            clipped_samples = buffer.samples[start_sample:end_sample].astype(
                np.float32, copy=True
            )
        else:
            clipped_samples = (
                buffer.samples[:, start_sample:end_sample]
                .astype(np.float32, copy=True)
            )
        return AudioBuffer(samples=clipped_samples, sample_rate=sr, channels=buffer.channels)
