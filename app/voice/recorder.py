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
    VoiceDependencyError,
    VoiceDeviceError,
    VoiceRecordingError,
)
from app.voice.models import AudioBuffer

logger = logging.getLogger(__name__)


class AudioRecorder(Protocol):
    """Abstract microphone recorder."""

    async def record(self, duration_seconds: float) -> AudioBuffer: ...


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
            raise VoiceDeviceError(
                f"麦克风设备不可用或参数不被支持: {exc}"
            ) from exc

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
        except VoiceDeviceError:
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
            raise VoiceRecordingError(
                f"录音数据维度异常: ndim={arr.ndim}"
            )
        if arr.size == 0:
            raise VoiceRecordingError("录音为空：未捕获到任何帧")

        # --- shape validation against the configured channel count ---
        if self._channels == 1:
            if arr.ndim == 1:
                pass  # already (frames,)
            elif arr.ndim == 2 and arr.shape[1] == 1:
                arr = arr.reshape(-1)  # (frames, 1) -> (frames,)
            else:
                raise VoiceRecordingError(
                    f"单声道录音形状异常: shape={arr.shape}"
                )
        else:  # channels > 1
            if arr.ndim != 2 or arr.shape[1] != self._channels:
                raise VoiceRecordingError(
                    f"多声道录音形状异常: shape={arr.shape}, "
                    f"expected last dim == {self._channels}"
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
                raise VoiceRecordingError(
                    f"录音 dtype 不被支持（无符号整数 PCM）: {arr.dtype}"
                )
            info = np.iinfo(arr.dtype)
            scale = float(max(abs(info.min), abs(info.max)))
            arr = arr.astype(np.float32) / scale
        elif np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float32, copy=False)
        else:
            raise VoiceRecordingError(
                f"录音 dtype 不被支持: {arr.dtype}"
            )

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
