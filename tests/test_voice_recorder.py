"""Tests for app.voice.recorder — sounddevice is mocked; no real mic."""

from __future__ import annotations

import asyncio
from unittest.mock import MagicMock

import numpy as np
import pytest

from app.voice.errors import VoiceDependencyError, VoiceDeviceError, VoiceRecordingError
from app.voice.recorder import SoundDeviceRecorder


def _install_sd(
    monkeypatch: pytest.MonkeyPatch,
    *,
    check_raises: Exception | None = None,
    rec_returns: np.ndarray | None = None,
    rec_raises: Exception | None = None,
) -> MagicMock:
    """Patch sys.modules with a fake ``sounddevice`` module."""
    fake_sd = MagicMock(name="sounddevice")
    if check_raises is not None:
        fake_sd.check_input_settings.side_effect = check_raises
    if rec_raises is not None:
        fake_sd.rec.side_effect = rec_raises
    else:
        fake_sd.rec.return_value = (
            rec_returns if rec_returns is not None else np.zeros((1, 0), dtype=np.float32)
        )
    fake_sd.wait.return_value = None
    monkeypatch.setitem(__import__("sys").modules, "sounddevice", fake_sd)
    return fake_sd


@pytest.mark.asyncio
async def test_record_returns_audio_buffer(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_sd = _install_sd(monkeypatch)
    fake_sd.rec.return_value = np.ones((24000, 1), dtype=np.float32)  # 1 s mono

    recorder = SoundDeviceRecorder(sample_rate=24000, channels=1)
    buf = await recorder.record(1.0)

    assert isinstance(buf.samples, np.ndarray)
    assert buf.samples.dtype == np.float32
    assert buf.channels == 1
    assert buf.sample_rate == 24000
    assert buf.samples.shape[0] == 24000
    assert buf.duration_seconds == pytest.approx(1.0)
    fake_sd.check_input_settings.assert_called_once()
    fake_sd.rec.assert_called_once()
    fake_sd.wait.assert_called_once()


@pytest.mark.asyncio
async def test_record_validates_settings_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_sd(
        monkeypatch,
        check_raises=RuntimeError("invalid device"),
    )
    recorder = SoundDeviceRecorder(sample_rate=24000, channels=1)
    with pytest.raises(VoiceDeviceError):
        await recorder.record(1.0)


@pytest.mark.asyncio
async def test_record_wraps_rec_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_sd(monkeypatch, rec_raises=RuntimeError("PortAudio"))
    recorder = SoundDeviceRecorder(sample_rate=24000, channels=1)
    with pytest.raises(VoiceDeviceError):
        await recorder.record(1.0)


@pytest.mark.asyncio
async def test_record_rejects_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_sd(monkeypatch, rec_returns=np.zeros((0, 1), dtype=np.float32))
    recorder = SoundDeviceRecorder(sample_rate=24000, channels=1)
    with pytest.raises(VoiceRecordingError):
        await recorder.record(1.0)


def test_missing_sounddevice_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    """If sounddevice is not importable, recording raises VoiceDependencyError."""
    import sys

    monkeypatch.delitem(sys.modules, "sounddevice", raising=False)

    real_import = __import__

    def _blocked(name, *args, **kwargs):
        if name == "sounddevice":
            raise ImportError("no sounddevice")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", _blocked)
    recorder = SoundDeviceRecorder(sample_rate=24000, channels=1)
    with pytest.raises(VoiceDependencyError):
        asyncio.run(recorder.record(0.5))


# ---------------------------------------------------------- endpointed capture


class _FakeInputStream:
    def __init__(self, blocks: list[np.ndarray]) -> None:
        self._blocks = iter(blocks)
        self.read_sizes: list[int] = []

    def __enter__(self) -> _FakeInputStream:
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        return None

    def read(self, frames: int) -> tuple[np.ndarray, bool]:
        self.read_sizes.append(frames)
        return next(self._blocks), False


@pytest.mark.asyncio
async def test_endpoint_capture_starts_on_speech_and_stops_after_silence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Leading silence is discarded; trailing silence ends the utterance."""
    fake_sd = _install_sd(monkeypatch)
    frames = 1200  # 50 ms at 24 kHz
    stream = _FakeInputStream(
        [
            np.zeros((frames, 1), dtype=np.float32),
            np.full((frames, 1), 0.05, dtype=np.float32),
            np.full((frames, 1), 0.05, dtype=np.float32),
            np.zeros((frames, 1), dtype=np.float32),
            np.zeros((frames, 1), dtype=np.float32),
        ]
    )
    fake_sd.InputStream.side_effect = lambda **kwargs: stream

    recorder = SoundDeviceRecorder(sample_rate=24000, channels=1)
    buffer = await recorder.record_until_silence(
        max_duration_seconds=2.0,
        start_timeout_seconds=1.0,
        silence_seconds=0.1,
        min_speech_seconds=0.1,
        energy_threshold=0.01,
        chunk_ms=50,
        preroll_ms=150,
    )

    assert buffer.samples.shape == (frames * 5,)
    assert buffer.samples[:frames].mean() == pytest.approx(0.0)
    assert buffer.samples[frames : frames * 2].mean() == pytest.approx(0.05)


@pytest.mark.asyncio
async def test_endpoint_capture_requires_continuous_speech_before_starting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One noisy 50 ms block must not open a full utterance capture."""
    fake_sd = _install_sd(monkeypatch)
    frames = 1_200
    stream = _FakeInputStream(
        [
            np.zeros((frames, 1), dtype=np.float32),
            np.full((frames, 1), 0.06, dtype=np.float32),  # transient noise
            np.zeros((frames, 1), dtype=np.float32),
            np.full((frames, 1), 0.06, dtype=np.float32),
            np.full((frames, 1), 0.06, dtype=np.float32),
            np.full((frames, 1), 0.06, dtype=np.float32),
            np.zeros((frames, 1), dtype=np.float32),
            np.zeros((frames, 1), dtype=np.float32),
        ]
    )
    fake_sd.InputStream.side_effect = lambda **kwargs: stream

    recorder = SoundDeviceRecorder(sample_rate=24_000, channels=1)
    buffer = await recorder.record_until_silence(
        max_duration_seconds=2.0,
        start_timeout_seconds=1.0,
        silence_seconds=0.1,
        min_speech_seconds=0.1,
        start_speech_seconds=0.15,
        energy_threshold=0.01,
        chunk_ms=50,
        preroll_ms=150,
    )

    # The returned utterance contains only the 150 ms pre-roll immediately
    # before the real contiguous speech, then real speech and tail silence.
    assert buffer.samples.shape == (frames * 7,)
    assert np.all(buffer.samples[: frames * 2] == 0)
    assert np.all(buffer.samples[frames * 2 : frames * 5] == 0.06)
    assert buffer.samples[-frames:].mean() == pytest.approx(0.0)
    fake_sd.InputStream.assert_called_once()


@pytest.mark.asyncio
async def test_endpoint_capture_notifies_only_after_near_speech_gate_opens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_sd = _install_sd(monkeypatch)
    frames = 1_200
    stream = _FakeInputStream(
        [
            np.full((frames, 1), 0.06, dtype=np.float32),
            np.zeros((frames, 1), dtype=np.float32),
            np.full((frames, 1), 0.06, dtype=np.float32),
            np.full((frames, 1), 0.06, dtype=np.float32),
            np.full((frames, 1), 0.06, dtype=np.float32),
            np.zeros((frames, 1), dtype=np.float32),
            np.zeros((frames, 1), dtype=np.float32),
        ]
    )
    fake_sd.InputStream.side_effect = lambda **kwargs: stream
    started: list[None] = []

    recorder = SoundDeviceRecorder(sample_rate=24_000, channels=1)
    await recorder.record_until_silence(
        max_duration_seconds=2.0,
        start_timeout_seconds=1.0,
        silence_seconds=0.1,
        min_speech_seconds=0.15,
        start_speech_seconds=0.15,
        energy_threshold=0.01,
        chunk_ms=50,
        preroll_ms=150,
        on_speech_start=lambda: started.append(None),
    )

    assert started == [None]


@pytest.mark.asyncio
async def test_endpoint_capture_rejects_short_transients_with_strict_continuous_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Continuous mode rejects short transients before a near-mic utterance."""
    fake_sd = _install_sd(monkeypatch)
    frames = 1_200
    stream = _FakeInputStream(
        [
            np.full((frames, 1), 0.08, dtype=np.float32),
            np.full((frames, 1), 0.08, dtype=np.float32),
            np.zeros((frames, 1), dtype=np.float32),
            np.full((frames, 1), 0.08, dtype=np.float32),
            np.full((frames, 1), 0.08, dtype=np.float32),
            np.zeros((frames, 1), dtype=np.float32),
            np.zeros((frames, 1), dtype=np.float32),
        ]
    )
    fake_sd.InputStream.side_effect = lambda **kwargs: stream

    recorder = SoundDeviceRecorder(sample_rate=24_000, channels=1)
    buffer = await recorder.record_until_silence(
        max_duration_seconds=2.0,
        start_timeout_seconds=0.25,
        silence_seconds=0.1,
        min_speech_seconds=0.1,
        start_speech_seconds=0.15,
        energy_threshold=0.018,
        noise_multiplier=3.5,
        chunk_ms=50,
        preroll_ms=150,
    )

    assert recorder.last_endpoint_speech_detected is False
    assert buffer.samples.shape == (frames * 6,)
    fake_sd.InputStream.assert_called_once()


@pytest.mark.asyncio
async def test_endpoint_capture_ignores_isolated_tail_noise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One noisy block after speech must not extend capture to the safety cap."""
    fake_sd = _install_sd(monkeypatch)
    frames = 1_200
    stream = _FakeInputStream(
        [
            np.full((frames, 1), 0.06, dtype=np.float32),
            np.full((frames, 1), 0.06, dtype=np.float32),
            np.zeros((frames, 1), dtype=np.float32),
            np.zeros((frames, 1), dtype=np.float32),
            np.full((frames, 1), 0.03, dtype=np.float32),  # click / room spike
            np.zeros((frames, 1), dtype=np.float32),
            np.zeros((frames, 1), dtype=np.float32),
            np.zeros((frames, 1), dtype=np.float32),
            np.zeros((frames, 1), dtype=np.float32),
            np.zeros((frames, 1), dtype=np.float32),
            np.zeros((frames, 1), dtype=np.float32),
            np.zeros((frames, 1), dtype=np.float32),
            np.zeros((frames, 1), dtype=np.float32),
            np.zeros((frames, 1), dtype=np.float32),
        ]
    )
    fake_sd.InputStream.side_effect = lambda **kwargs: stream

    recorder = SoundDeviceRecorder(sample_rate=24_000, channels=1)
    buffer = await recorder.record_until_silence(
        max_duration_seconds=2.0,
        start_timeout_seconds=1.0,
        silence_seconds=0.3,
        min_speech_seconds=0.1,
        start_speech_seconds=0.1,
        energy_threshold=0.01,
        chunk_ms=50,
        preroll_ms=0,
    )

    # 0.10 s speech + 0.10 s silence + one isolated noisy block + 0.20 s
    # silence. The spike must not reset the silence timer, so capture ends
    # after seven blocks rather than running to the 2-second maximum.
    assert buffer.samples.shape == (frames * 9,)


@pytest.mark.asyncio
async def test_endpoint_capture_returns_quiet_input_when_speech_never_starts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_sd = _install_sd(monkeypatch)
    frames = 1200
    stream = _FakeInputStream(
        [
            np.zeros((frames, 1), dtype=np.float32),
            np.zeros((frames, 1), dtype=np.float32),
        ]
    )
    fake_sd.InputStream.side_effect = lambda **kwargs: stream

    recorder = SoundDeviceRecorder(sample_rate=24000, channels=1)
    buffer = await recorder.record_until_silence(
        max_duration_seconds=1.0,
        start_timeout_seconds=0.1,
        silence_seconds=0.1,
        min_speech_seconds=0.05,
        energy_threshold=0.01,
        chunk_ms=50,
        preroll_ms=150,
    )

    assert buffer.samples.shape == (frames * 2,)
    assert np.all(buffer.samples == 0)


@pytest.mark.asyncio
async def test_aec_capture_keeps_physical_microphone_as_raw_diagnostic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_sd = _install_sd(monkeypatch)
    frames = 1_200
    stream = _FakeInputStream([np.full((frames, 1), 0.05, dtype=np.float32)])
    fake_sd.InputStream.side_effect = lambda **kwargs: stream

    class _Aec:
        frame_samples = 240

        def process(self, microphone: bytes, reference: bytes) -> bytes:
            del reference
            return bytes(len(microphone))

    recorder = SoundDeviceRecorder(
        sample_rate=24_000,
        channels=1,
        aec_processor=_Aec(),
        aec_reference_provider=lambda: bytes(960),
    )
    processed = await recorder.record_until_silence(
        max_duration_seconds=0.05,
        start_timeout_seconds=0.05,
        silence_seconds=0.05,
        min_speech_seconds=0.05,
        energy_threshold=0.01,
        chunk_ms=50,
        preroll_ms=0,
    )

    assert processed.samples.mean() == pytest.approx(0.0)
    assert recorder.last_raw_buffer is not None
    assert recorder.last_raw_buffer.samples.mean() == pytest.approx(0.05)


# ---------------------------------------------------------------- shape handling


@pytest.mark.asyncio
async def test_mono_frames_1_column_layout_is_flattened(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_sd = _install_sd(monkeypatch)
    fake_sd.rec.return_value = np.arange(8000, dtype=np.float32).reshape(8000, 1)
    recorder = SoundDeviceRecorder(sample_rate=24000, channels=1)
    buf = await recorder.record(0.5)
    assert buf.channels == 1
    assert buf.samples.ndim == 1
    assert buf.samples.shape == (8000,)
    assert buf.samples.dtype == np.float32


@pytest.mark.asyncio
async def test_mono_one_dim_layout_is_accepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_sd = _install_sd(monkeypatch)
    fake_sd.rec.return_value = np.arange(4000, dtype=np.float32)  # shape (4000,)
    recorder = SoundDeviceRecorder(sample_rate=24000, channels=1)
    buf = await recorder.record(0.5)
    assert buf.samples.ndim == 1
    assert buf.samples.shape == (4000,)
    assert buf.duration_seconds == pytest.approx(4000 / 24000)


@pytest.mark.asyncio
async def test_stereo_frames_channels_layout_is_transposed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_sd = _install_sd(monkeypatch)
    frames = 1000
    left = np.arange(frames, dtype=np.float32) / float(frames)
    right = left + 0.5
    fake_sd.rec.return_value = np.stack([left, right], axis=1)  # (frames, 2)

    recorder = SoundDeviceRecorder(sample_rate=24000, channels=2)
    buf = await recorder.record(0.5)

    assert buf.channels == 2
    assert buf.samples.shape == (2, frames)
    assert buf.samples.dtype == np.float32
    # Channels-first: row 0 == left, row 1 == right.
    np.testing.assert_array_equal(buf.samples[0], left)
    np.testing.assert_array_equal(buf.samples[1], right)
    assert buf.duration_seconds == pytest.approx(frames / 24000)


@pytest.mark.asyncio
async def test_recorder_rejects_channel_count_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_sd = _install_sd(monkeypatch)
    # Configured for 2 channels but the array carries 3.
    fake_sd.rec.return_value = np.zeros((100, 3), dtype=np.float32)
    recorder = SoundDeviceRecorder(sample_rate=24000, channels=2)
    with pytest.raises(VoiceRecordingError):
        await recorder.record(0.5)


@pytest.mark.asyncio
async def test_recorder_rejects_one_dim_when_multichannel_expected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_sd = _install_sd(monkeypatch)
    fake_sd.rec.return_value = np.zeros(100, dtype=np.float32)
    recorder = SoundDeviceRecorder(sample_rate=24000, channels=2)
    with pytest.raises(VoiceRecordingError):
        await recorder.record(0.5)


@pytest.mark.asyncio
async def test_recorder_rejects_three_dim_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_sd = _install_sd(monkeypatch)
    fake_sd.rec.return_value = np.zeros((100, 2, 1), dtype=np.float32)
    recorder = SoundDeviceRecorder(sample_rate=24000, channels=1)
    with pytest.raises(VoiceRecordingError):
        await recorder.record(0.5)


# -------------------------------------------------------------- integer PCM


@pytest.mark.asyncio
async def test_int16_pcm_boundary_stays_in_minus_one_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Symmetric scaling: -32768 maps to exactly -1.0, +32767 maps
    strictly inside [-1.0, 1.0], and 0 stays 0.
    """
    fake_sd = _install_sd(monkeypatch)
    raw = np.array([[-32768], [0], [32767]], dtype=np.int16)
    fake_sd.rec.return_value = raw

    recorder = SoundDeviceRecorder(sample_rate=24000, channels=1)
    buf = await recorder.record(0.5)

    flat = buf.samples.reshape(-1)
    assert buf.samples.dtype == np.float32
    # All values inside the closed interval [-1.0, 1.0].
    assert flat.min() >= -1.0
    assert flat.max() <= 1.0
    # Boundaries: min == -1.0 exactly; max strictly < 1.0 and close to
    # 32767 / 32768.
    assert flat.min() == pytest.approx(-1.0, abs=0.0)
    assert flat[1] == pytest.approx(0.0, abs=0.0)
    # float32 precision: 32767/32768 ≈ 0.99996948 fits cleanly.
    assert flat.max() < 1.0
    assert flat.max() == pytest.approx(32767 / 32768, abs=1e-5)


@pytest.mark.asyncio
async def test_int32_pcm_boundary_stays_in_minus_one_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_sd = _install_sd(monkeypatch)
    raw = np.array([[-2_147_483_648], [0], [2_147_483_647]], dtype=np.int32)
    fake_sd.rec.return_value = raw

    recorder = SoundDeviceRecorder(sample_rate=24000, channels=1)
    buf = await recorder.record(0.5)

    flat = buf.samples.reshape(-1)
    assert buf.samples.dtype == np.float32
    assert flat.min() >= -1.0
    assert flat.max() <= 1.0
    assert flat.min() == pytest.approx(-1.0, abs=0.0)
    assert flat[1] == pytest.approx(0.0, abs=0.0)
    # float32 cannot represent 2147483647/214748483648 with sub-ULP
    # precision — the ratio rounds to 1.0. The invariant we can still
    # guarantee strictly is that min == -1.0 exactly.
    assert flat.max() <= 1.0


@pytest.mark.asyncio
async def test_uint8_pcm_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unsigned PCM is intentionally not supported in this phase:
    dividing by ``info.max`` would map the silence midpoint (128 for
    uint8) to 0.5 instead of 0.0 and corrupt downstream VAD.
    """
    fake_sd = _install_sd(monkeypatch)
    fake_sd.rec.return_value = np.array([[0], [128], [255]], dtype=np.uint8)

    recorder = SoundDeviceRecorder(sample_rate=24000, channels=1)
    with pytest.raises(VoiceRecordingError):
        await recorder.record(0.5)


@pytest.mark.asyncio
async def test_uint16_pcm_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_sd = _install_sd(monkeypatch)
    fake_sd.rec.return_value = np.array([[0], [32768], [65535]], dtype=np.uint16)

    recorder = SoundDeviceRecorder(sample_rate=24000, channels=1)
    with pytest.raises(VoiceRecordingError):
        await recorder.record(0.5)


# --------------------------------------------------------------- NaN / Inf


@pytest.mark.asyncio
async def test_recorder_rejects_nan_or_inf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_sd = _install_sd(monkeypatch)
    raw = np.array([[0.0], [float("nan")], [1.0]], dtype=np.float32)
    fake_sd.rec.return_value = raw
    recorder = SoundDeviceRecorder(sample_rate=24000, channels=1)
    with pytest.raises(VoiceRecordingError):
        await recorder.record(0.5)


# --------------------------------------------------------- frame-count logging


@pytest.mark.asyncio
async def test_frame_count_logged_correctly_for_mono_and_stereo(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    # Stereo — channels-first -> frame count is shape[1].
    fake_sd = _install_sd(monkeypatch)
    fake_sd.rec.return_value = np.zeros((1000, 2), dtype=np.float32)
    recorder = SoundDeviceRecorder(sample_rate=24000, channels=2)
    with caplog.at_level(logging.DEBUG, logger="app.voice.recorder"):
        buf = await recorder.record(0.5)
    assert buf.channels == 2
    assert any("1000 frames @ 24000 Hz" in r.message for r in caplog.records)
    caplog.clear()

    # Mono — frame count is shape[0].
    fake_sd.rec.return_value = np.zeros((500, 1), dtype=np.float32)
    recorder_mono = SoundDeviceRecorder(sample_rate=24000, channels=1)
    with caplog.at_level(logging.DEBUG, logger="app.voice.recorder"):
        buf_mono = await recorder_mono.record(0.5)
    assert buf_mono.channels == 1
    assert any("500 frames @ 24000 Hz" in r.message for r in caplog.records)
