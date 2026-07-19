"""Polyphase resampling using ``scipy.signal.resample_poly``.

The pipeline captures at 24 kHz (configurable) and resamples to 16 kHz
in memory before handing the audio to FunASR, so no ffmpeg subprocess
or on-disk resample step is required.

``scipy`` is imported lazily so the module is loadable when the
optional ``voice`` extra is not installed.

Public contract: ``resample_audio`` ALWAYS returns a mono float32
buffer. A same-sample-rate multichannel input is averaged down to
mono before being returned, and a different-sample-rate input is
reduced to mono before being passed to ``scipy.signal.resample_poly``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from app.voice.errors import VoiceDependencyError, VoiceRecordingError
from app.voice.models import AudioBuffer


def _import_scipy_signal() -> Any:
    try:
        from scipy import signal  # type: ignore[import-not-found]
    except Exception as exc:  # noqa: BLE001
        raise VoiceDependencyError(
            "缺少可选依赖 scipy，请执行 pip install -e '.[dev,voice]'"
        ) from exc
    return signal


def _to_mono_float32(audio: AudioBuffer) -> np.ndarray:
    """Reduce any AudioBuffer to a contiguous 1-D float32 mono stream.

    Always copies so the caller can mutate the returned array without
    touching the source buffer.
    """
    if audio.channels == 1:
        mono = audio.samples.reshape(-1).astype(np.float32, copy=True)
    else:
        mono = audio.samples.mean(axis=0).astype(np.float32, copy=True)
    if not mono.flags["C_CONTIGUOUS"]:
        mono = np.ascontiguousarray(mono)
    return mono


def resample_audio(audio: AudioBuffer, target_sample_rate: int) -> AudioBuffer:
    """Resample ``audio`` to mono float32 PCM at ``target_sample_rate``.

    Always returns a single-channel buffer. The original sample rate
    match path is handled WITHOUT touching scipy.
    """
    if target_sample_rate <= 0:
        raise ValueError(f"target_sample_rate must be > 0, got {target_sample_rate}")

    mono = _to_mono_float32(audio)
    if mono.size == 0:
        raise VoiceRecordingError("重采样输入为空")

    if audio.sample_rate == target_sample_rate:
        # Same-rate path: never call scipy, just return the mono copy.
        out = mono.copy()
    else:
        signal = _import_scipy_signal()
        g = math.gcd(audio.sample_rate, target_sample_rate)
        up = target_sample_rate // g
        down = audio.sample_rate // g
        out = signal.resample_poly(mono, up=up, down=down)
        out = np.asarray(out, dtype=np.float32)
        if out.size == 0:
            raise VoiceDependencyError("resample_poly 返回了空数组")
        if not out.flags["C_CONTIGUOUS"]:
            out = np.ascontiguousarray(out)

    if not np.all(np.isfinite(out)):
        raise VoiceDependencyError("重采样输出包含 NaN / Inf")

    return AudioBuffer(
        samples=out,
        sample_rate=target_sample_rate,
        channels=1,
    )
