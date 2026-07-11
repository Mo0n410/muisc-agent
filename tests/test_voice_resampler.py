"""Tests for app.voice.resampler — uses both mocked scipy and the
real scipy.signal.resample_poly (the latter is part of the phase-2
``[voice]`` extra which is installed in this environment).
"""

from __future__ import annotations

import sys
from unittest.mock import MagicMock

import numpy as np
import pytest

from app.voice.errors import VoiceDependencyError, VoiceRecordingError
from app.voice.models import AudioBuffer
from app.voice.resampler import resample_audio


def test_same_sample_rate_mono_returns_mono_copy() -> None:
    samples = np.array([0.1, -0.2, 0.3, -0.4], dtype=np.float32)
    buf = AudioBuffer(samples=samples, sample_rate=16000, channels=1)
    out = resample_audio(buf, 16000)
    assert out.sample_rate == 16000
    assert out.channels == 1
    assert out.samples.dtype == np.float32
    assert out.samples.flags["C_CONTIGUOUS"]
    assert np.allclose(out.samples, samples, atol=1e-7)


def test_same_sample_rate_stereo_is_averaged_to_mono(monkeypatch: pytest.MonkeyPatch) -> None:
    """A same-rate resample of stereo input must still return mono, and
    must NOT touch scipy.
    """
    fake_scipy = MagicMock(name="scipy.signal")
    fake_scipy.resample_poly = MagicMock()
    monkeypatch.setitem(sys.modules, "scipy", fake_scipy)
    monkeypatch.setitem(sys.modules, "scipy.signal", fake_scipy)

    left = np.ones(8000, dtype=np.float32) * 0.4
    right = np.ones(8000, dtype=np.float32) * 0.8
    stereo = np.stack([left, right])
    buf = AudioBuffer(samples=stereo, sample_rate=16000, channels=2)

    out = resample_audio(buf, 16000)

    assert out.channels == 1
    # Average of (0.4, 0.8) = 0.6 everywhere.
    assert np.allclose(out.samples, 0.6, atol=1e-6)
    fake_scipy.resample_poly.assert_not_called()


def test_24k_to_16k_length_is_correct(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_signal = MagicMock()
    fake_signal.resample_poly.return_value = np.zeros(16000, dtype=np.float32)
    monkeypatch.setitem(sys.modules, "scipy", MagicMock(signal=fake_signal))
    monkeypatch.setitem(sys.modules, "scipy.signal", fake_signal)

    samples = np.zeros(24000, dtype=np.float32)
    buf = AudioBuffer(samples=samples, sample_rate=24000, channels=1)
    out = resample_audio(buf, 16000)

    fake_signal.resample_poly.assert_called_once()
    call_args = fake_signal.resample_poly.call_args
    assert call_args.kwargs["up"] == 2
    assert call_args.kwargs["down"] == 3
    assert out.sample_rate == 16000
    assert out.channels == 1
    assert out.samples.dtype == np.float32
    assert out.samples.flags["C_CONTIGUOUS"]


def test_resample_handles_multichannel_input(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_signal = MagicMock()
    fake_signal.resample_poly.return_value = np.zeros(8000, dtype=np.float32)
    monkeypatch.setitem(sys.modules, "scipy", MagicMock(signal=fake_signal))
    monkeypatch.setitem(sys.modules, "scipy.signal", fake_signal)

    left = np.ones(24000, dtype=np.float32)
    right = np.ones(24000, dtype=np.float32) * 0.5
    stereo = np.stack([left, right])
    buf = AudioBuffer(samples=stereo, sample_rate=24000, channels=2)
    out = resample_audio(buf, 16000)

    assert out.channels == 1
    sent = fake_signal.resample_poly.call_args.args[0]
    assert sent.shape == (24000,)
    # Averaged value is 0.75.
    assert np.allclose(sent, 0.75, atol=1e-6)


# ------------------------------------------------------------- real scipy


def test_real_scipy_24k_to_16k_dimensions_and_finiteness() -> None:
    """Run the genuine scipy.signal.resample_poly: 24 kHz -> 16 kHz."""
    samples = np.zeros(24000, dtype=np.float32)
    buf = AudioBuffer(samples=samples, sample_rate=24000, channels=1)
    out = resample_audio(buf, 16000)

    # Length must be ~16000 (allow ±1 frame for polyphase rounding).
    assert abs(out.samples.shape[0] - 16000) <= 1, (
        f"len={out.samples.shape[0]} expected≈16000"
    )
    assert out.sample_rate == 16000
    assert out.channels == 1
    assert out.samples.dtype == np.float32
    assert out.samples.flags["C_CONTIGUOUS"]
    # All-zero input stays all-zero (no spurious values).
    assert np.all(np.isfinite(out.samples))
    assert np.all(out.samples == 0.0)


def test_real_scipy_sine_wave_preserves_amplitude() -> None:
    """A 100 Hz sine resampled from 24 kHz to 16 kHz must keep its
    amplitude and remain non-empty.
    """
    sr_in = 24000
    duration = 0.1  # 100 ms -> 2400 samples
    t = np.arange(int(sr_in * duration), dtype=np.float64) / sr_in
    sine = (0.7 * np.sin(2 * np.pi * 100 * t)).astype(np.float32)
    buf = AudioBuffer(samples=sine, sample_rate=sr_in, channels=1)

    out = resample_audio(buf, 16000)
    assert out.samples.size > 0
    assert out.channels == 1
    # Peak should still be near 0.7 (within 5% — polyphase is not perfect).
    assert out.samples.max() > 0.65
    assert out.samples.max() < 0.75
    assert np.all(np.isfinite(out.samples))


def test_resample_returns_empty_array_safely(monkeypatch: pytest.MonkeyPatch) -> None:
    """If scipy returns an empty array, we must NOT construct an
    empty AudioBuffer — raise a typed error instead.
    """
    fake_signal = MagicMock()
    fake_signal.resample_poly.return_value = np.zeros(0, dtype=np.float32)
    monkeypatch.setitem(sys.modules, "scipy", MagicMock(signal=fake_signal))
    monkeypatch.setitem(sys.modules, "scipy.signal", fake_signal)

    buf = AudioBuffer(samples=np.zeros(24000, dtype=np.float32), sample_rate=24000, channels=1)
    with pytest.raises((VoiceDependencyError, VoiceRecordingError)):
        resample_audio(buf, 16000)


def test_resampler_output_is_finite_on_random_input() -> None:
    """A random float32 input should resample into finite values."""
    rng = np.random.default_rng(seed=42)
    samples = rng.standard_normal(24000).astype(np.float32) * 0.5
    buf = AudioBuffer(samples=samples, sample_rate=24000, channels=1)
    out = resample_audio(buf, 16000)
    assert out.samples.size > 0
    assert np.all(np.isfinite(out.samples))


# --------------------------------------------------------------- misc


def test_missing_scipy_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    monkeypatch.delitem(sys.modules, "scipy.signal", raising=False)
    real_import = __import__

    def _blocked(name, *args, **kwargs):
        if name == "scipy" or name.startswith("scipy."):
            raise ImportError("no scipy")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", _blocked)
    buf = AudioBuffer(samples=np.zeros(100, dtype=np.float32), sample_rate=24000, channels=1)
    with pytest.raises(VoiceDependencyError):
        resample_audio(buf, 16000)


def test_target_sample_rate_must_be_positive() -> None:
    buf = AudioBuffer(samples=np.zeros(10, dtype=np.float32), sample_rate=16000, channels=1)
    with pytest.raises(ValueError):
        resample_audio(buf, 0)
