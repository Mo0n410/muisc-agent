"""Microphone capture adapter.

The recorder is the *only* module that talks to PortAudio. It accepts
the device / sample-rate / channels from configuration, validates them
up-front, and runs the blocking ``sd.rec`` / ``sd.wait`` inside
``asyncio.to_thread`` so the event loop stays free.

The actual ``sounddevice`` import is deferred to ``record()`` so the
rest of the package (and the test suite) can be imported without the
optional ``voice`` dependency installed.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Protocol

import numpy as np

from app.voice.errors import (
    NoSpeechDetected,
    VoiceDependencyError,
    VoiceDeviceError,
    VoiceRecordingError,
)
from app.voice.models import AudioBuffer

logger = logging.getLogger(__name__)


class AudioRecorder(Protocol):
    """Abstract microphone recorder."""

    async def record(self, duration_seconds: float) -> AudioBuffer: ...

    async def record_until_silence(
        self,
        *,
        max_duration_seconds: float,
        start_timeout_seconds: float,
        silence_seconds: float,
        min_speech_seconds: float,
        energy_threshold: float,
        chunk_ms: int,
        preroll_ms: int,
    ) -> AudioBuffer: ...


def _import_sounddevice() -> Any:
    try:
        import sounddevice as sd  # type: ignore[import-not-found]
    except Exception as exc:  # noqa: BLE001
        raise VoiceDependencyError(
            "缺少可选依赖 sounddevice，请执行 pip install -e '.[dev,voice]'"
        ) from exc
    return sd


class SoundDeviceRecorder:
    """sounddevice-based mono / multichannel recorder."""

    def __init__(
        self,
        *,
        device: int | str | None = None,
        sample_rate: int = 24000,
        channels: int = 1,
        dtype: str = "float32",
    ) -> None:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be > 0, got {sample_rate}")
        if channels < 1:
            raise ValueError(f"channels must be >= 1, got {channels}")
        self._device = device
        self._sample_rate = int(sample_rate)
        self._channels = int(channels)
        self._dtype = dtype

    async def record(self, duration_seconds: float) -> AudioBuffer:
        if duration_seconds <= 0:
            raise ValueError(f"duration_seconds must be > 0, got {duration_seconds}")
        sd = _import_sounddevice()
        try:
            sd.check_input_settings(
                device=self._device,
                channels=self._channels,
                dtype=self._dtype,
                samplerate=self._sample_rate,
            )
        except Exception as exc:  # noqa: BLE001
            raise VoiceDeviceError(f"麦克风设备不可用或参数不被支持: {exc}") from exc

        def _blocking_capture() -> np.ndarray:
            frames = int(round(duration_seconds * self._sample_rate))
            try:
                data = sd.rec(
                    frames=frames,
                    samplerate=self._sample_rate,
                    channels=self._channels,
                    dtype=self._dtype,
                    device=self._device,
                )
                sd.wait()
            except Exception as exc:  # noqa: BLE001
                raise VoiceDeviceError(f"录音失败: {exc}") from exc
            return data

        try:
            raw = await asyncio.to_thread(_blocking_capture)
        except (NoSpeechDetected, VoiceDeviceError):
            raise
        except Exception as exc:  # noqa: BLE001
            raise VoiceRecordingError(f"录音线程异常: {exc}") from exc

        if raw is None or raw.size == 0:
            raise VoiceRecordingError("录音为空：未捕获到任何帧")

        # ``sounddevice`` always returns ``(frames, channels)``. The
        # downstream :class:`AudioBuffer` convention is mono 1-D and
        # multichannel ``(channels, frames)`` — transpose here.
        arr = np.asarray(raw)
        if arr.ndim == 3 or arr.ndim > 2:
            raise VoiceRecordingError(f"录音数据维度异常: ndim={arr.ndim}")
        if arr.size == 0:
            raise VoiceRecordingError("录音为空：未捕获到任何帧")

        # --- shape validation against the configured channel count ---
        if self._channels == 1:
            if arr.ndim == 1:
                pass  # already (frames,)
            elif arr.ndim == 2 and arr.shape[1] == 1:
                arr = arr.reshape(-1)  # (frames, 1) -> (frames,)
            else:
                raise VoiceRecordingError(f"单声道录音形状异常: shape={arr.shape}")
        else:  # channels > 1
            if arr.ndim != 2 or arr.shape[1] != self._channels:
                raise VoiceRecordingError(
                    f"多声道录音形状异常: shape={arr.shape}, expected last dim == {self._channels}"
                )
            # Transpose (frames, channels) -> (channels, frames).
            arr = arr.T

        # --- dtype handling ---
        # Integer PCM (int16 / int32) must be normalised to
        # [-1.0, 1.0] before being cast to float32 — otherwise the raw
        # integer magnitudes (~+/-32767) would survive and the
        # downstream VAD / ASR would treat them as ultra-hot audio.
        #
        # We divide by ``max(|min|, |max|)`` rather than by ``max``
        # so that the most negative sample maps to exactly -1.0 and
        # the most positive sample stays strictly inside [-1.0, 1.0].
        # For int16 this means a scale of 32768 instead of 32767:
        #   -32768 / 32768 = -1.0 exactly
        #   +32767 / 32768 = +0.9999695  (no overshoot)
        # Using ``info.max`` alone would push -32768/32767 to
        # approximately -1.0000305, violating AudioBuffer's
        # ``[-1.0, 1.0]`` invariant.
        #
        # Unsigned integer PCM is intentionally NOT supported in this
        # phase: dividing by ``info.max`` would map the silence midpoint
        # (i.e. 128 for uint8 / 32768 for uint16) to 0.5 instead of 0.0,
        # which corrupts any downstream silence-aware VAD. We refuse it
        # loudly rather than silently mis-normalise.
        if np.issubdtype(arr.dtype, np.integer):
            if not np.issubdtype(arr.dtype, np.signedinteger):
                raise VoiceRecordingError(f"录音 dtype 不被支持（无符号整数 PCM）: {arr.dtype}")
            info = np.iinfo(arr.dtype)
            scale = float(max(abs(info.min), abs(info.max)))
            arr = arr.astype(np.float32) / scale
        elif np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float32, copy=False)
        else:
            raise VoiceRecordingError(f"录音 dtype 不被支持: {arr.dtype}")

        if not np.all(np.isfinite(arr)):
            raise VoiceRecordingError("录音包含 NaN / Inf，无法继续")

        if not arr.flags["C_CONTIGUOUS"]:
            arr = np.ascontiguousarray(arr)

        # Frame count: mono -> arr.shape[0]; multichannel channels-first
        # -> arr.shape[1].
        frames = arr.shape[1] if arr.ndim == 2 else arr.shape[0]
        logger.debug(
            "recorded %d frames @ %d Hz, channels=%d",
            frames,
            self._sample_rate,
            self._channels,
        )
        return AudioBuffer(
            samples=arr,
            sample_rate=self._sample_rate,
            channels=self._channels,
        )

    async def record_until_silence(
        self,
        *,
        max_duration_seconds: float,
        start_timeout_seconds: float,
        silence_seconds: float,
        min_speech_seconds: float,
        energy_threshold: float,
        chunk_ms: int,
        preroll_ms: int,
    ) -> AudioBuffer:
        """Capture one utterance using lightweight real-time endpointing.

        The full FSMN VAD still validates and trims this recording in
        :class:`VoicePipeline`. This small RMS gate only controls the
        microphone lifetime, so the CLI does not wait for a fixed capture
        window after the speaker has finished.
        """
        if max_duration_seconds <= 0:
            raise ValueError("max_duration_seconds must be > 0")
        if start_timeout_seconds <= 0:
            raise ValueError("start_timeout_seconds must be > 0")
        if silence_seconds <= 0:
            raise ValueError("silence_seconds must be > 0")
        if min_speech_seconds < 0:
            raise ValueError("min_speech_seconds must be >= 0")
        if not 0 < energy_threshold <= 1:
            raise ValueError("energy_threshold must be in (0, 1]")
        if chunk_ms <= 0:
            raise ValueError("chunk_ms must be > 0")
        if preroll_ms < 0:
            raise ValueError("preroll_ms must be >= 0")

        sd = _import_sounddevice()
        try:
            sd.check_input_settings(
                device=self._device,
                channels=self._channels,
                dtype=self._dtype,
                samplerate=self._sample_rate,
            )
        except Exception as exc:  # noqa: BLE001
            raise VoiceDeviceError(f"麦克风设备不可用或参数不被支持: {exc}") from exc

        chunk_frames = max(1, round(self._sample_rate * chunk_ms / 1000))

        def _blocking_capture() -> np.ndarray:
            chunks: list[np.ndarray] = []
            # Keep the actual input observed before endpointing too. Normally
            # only ``chunks`` is returned (speech + pre-roll), but when no
            # speech crosses the RMS threshold this lets the pipeline archive
            # the quiet input for later inspection before VAD rejects it.
            observed_chunks: list[np.ndarray] = []
            preroll: list[np.ndarray] = []
            started = False
            elapsed_frames = 0
            speech_frames = 0
            trailing_silence_frames = 0
            max_frames = round(max_duration_seconds * self._sample_rate)
            start_timeout_frames = round(start_timeout_seconds * self._sample_rate)
            silence_frames = round(silence_seconds * self._sample_rate)
            min_speech_frames = round(min_speech_seconds * self._sample_rate)
            preroll_frames = round(preroll_ms * self._sample_rate)

            try:
                with sd.InputStream(
                    samplerate=self._sample_rate,
                    blocksize=chunk_frames,
                    channels=self._channels,
                    dtype=self._dtype,
                    device=self._device,
                ) as stream:
                    while elapsed_frames < max_frames:
                        frames_to_read = min(chunk_frames, max_frames - elapsed_frames)
                        block, overflowed = stream.read(frames_to_read)
                        if overflowed:
                            logger.warning("microphone input overflow during endpoint capture")
                        block = np.asarray(block)
                        if block.size == 0:
                            continue
                        observed_chunks.append(block.copy())
                        elapsed_frames += block.shape[0]
                        mono = block if block.ndim == 1 else block.mean(axis=1)
                        rms = float(np.sqrt(np.mean(np.square(mono, dtype=np.float64))))
                        is_speech = rms >= energy_threshold

                        if not started:
                            if is_speech:
                                started = True
                                chunks.extend(preroll)
                                chunks.append(block.copy())
                                speech_frames += block.shape[0]
                            elif elapsed_frames >= start_timeout_frames:
                                break
                            else:
                                preroll.append(block.copy())
                                retained_frames = sum(item.shape[0] for item in preroll)
                                while preroll and retained_frames > preroll_frames:
                                    retained_frames -= preroll.pop(0).shape[0]
                            continue

                        chunks.append(block.copy())
                        if is_speech:
                            speech_frames += block.shape[0]
                            trailing_silence_frames = 0
                        else:
                            trailing_silence_frames += block.shape[0]
                            if (
                                speech_frames >= min_speech_frames
                                and trailing_silence_frames >= silence_frames
                            ):
                                break
            except Exception as exc:  # noqa: BLE001
                raise VoiceDeviceError(f"录音失败: {exc}") from exc

            if chunks:
                return np.concatenate(chunks, axis=0)
            if observed_chunks:
                return np.concatenate(observed_chunks, axis=0)
            raise NoSpeechDetected("录音为空：未捕获到任何帧")

        try:
            raw = await asyncio.to_thread(_blocking_capture)
        except (NoSpeechDetected, VoiceDeviceError):
            raise
        except Exception as exc:  # noqa: BLE001
            raise VoiceRecordingError(f"录音线程异常: {exc}") from exc

        return self._audio_buffer_from_raw(raw)

    def _audio_buffer_from_raw(self, raw: np.ndarray) -> AudioBuffer:
        """Validate PortAudio data and convert it to an :class:`AudioBuffer."""
        if raw is None or raw.size == 0:
            raise VoiceRecordingError("录音为空：未捕获到任何帧")

        arr = np.asarray(raw)
        if arr.ndim == 3 or arr.ndim > 2:
            raise VoiceRecordingError(f"录音数据维度异常: ndim={arr.ndim}")
        if arr.size == 0:
            raise VoiceRecordingError("录音为空：未捕获到任何帧")
        if self._channels == 1:
            if arr.ndim == 1:
                pass
            elif arr.ndim == 2 and arr.shape[1] == 1:
                arr = arr.reshape(-1)
            else:
                raise VoiceRecordingError(f"单声道录音形状异常: shape={arr.shape}")
        else:
            if arr.ndim != 2 or arr.shape[1] != self._channels:
                raise VoiceRecordingError(
                    f"多声道录音形状异常: shape={arr.shape}, expected last dim == {self._channels}"
                )
            arr = arr.T
        if np.issubdtype(arr.dtype, np.integer):
            if not np.issubdtype(arr.dtype, np.signedinteger):
                raise VoiceRecordingError(f"录音 dtype 不被支持（无符号整数 PCM）: {arr.dtype}")
            info = np.iinfo(arr.dtype)
            scale = float(max(abs(info.min), abs(info.max)))
            arr = arr.astype(np.float32) / scale
        elif np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float32, copy=False)
        else:
            raise VoiceRecordingError(f"录音 dtype 不被支持: {arr.dtype}")
        if not np.all(np.isfinite(arr)):
            raise VoiceRecordingError("录音包含 NaN / Inf，无法继续")
        if not arr.flags["C_CONTIGUOUS"]:
            arr = np.ascontiguousarray(arr)
        frames = arr.shape[1] if arr.ndim == 2 else arr.shape[0]
        logger.debug(
            "recorded %d frames @ %d Hz, channels=%d",
            frames,
            self._sample_rate,
            self._channels,
        )
        return AudioBuffer(samples=arr, sample_rate=self._sample_rate, channels=self._channels)
