"""Tests for WAV playback preserving the file's sample rate."""

from __future__ import annotations

import sys
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app.voice.audio_player import VoiceAudioPlayer
from app.voice.errors import VoiceRecordingError


def test_play_wav_passes_wav_sample_rate_to_sounddevice(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    wav = tmp_path / "reply.wav"
    wav.write_bytes(b"wav")
    data = [0.0, 0.1, -0.1]
    soundfile = MagicMock()
    soundfile.read.return_value = (data, 44100)
    sounddevice = MagicMock()
    monkeypatch.setitem(sys.modules, "soundfile", soundfile)
    monkeypatch.setitem(sys.modules, "sounddevice", sounddevice)

    VoiceAudioPlayer().play_wav(wav)

    soundfile.read.assert_called_once_with(
        str(wav), always_2d=False, dtype="float32"
    )
    sounddevice.play.assert_called_once_with(data, samplerate=44100)
    sounddevice.wait.assert_called_once_with()


def test_play_wav_rejects_missing_sample_rate(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    wav = tmp_path / "reply.wav"
    wav.write_bytes(b"wav")
    soundfile = MagicMock()
    soundfile.read.return_value = ([], 0)
    monkeypatch.setitem(sys.modules, "soundfile", soundfile)
    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace())

    with pytest.raises(VoiceRecordingError, match="采样率无效"):
        VoiceAudioPlayer().play_wav(wav)


def test_play_pcm_stream_writes_signed_pcm_at_configured_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _OutputStream:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs
            self.writes: list[object] = []

        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            return None

        def write(self, samples) -> None:
            self.writes.append(samples)

    stream = _OutputStream()

    def _open_stream(**kwargs):
        stream.kwargs = kwargs
        return stream

    sounddevice = SimpleNamespace(OutputStream=_open_stream)
    monkeypatch.setitem(sys.modules, "sounddevice", sounddevice)

    VoiceAudioPlayer().play_pcm_stream(
        [b"\x00\x00\x01\x00", b"\xff\xff"], sample_rate=32000
    )

    assert stream.kwargs == {"samplerate": 32000, "channels": 1, "dtype": "int16"}
    assert [samples.shape for samples in stream.writes] == [(2, 1), (1, 1)]


def test_play_pcm_stream_validates_system_default_output_when_supported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _OutputStream:
        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            return None

        def write(self, _samples) -> None:
            return None

    check_output_settings = MagicMock()
    sounddevice = SimpleNamespace(
        OutputStream=lambda **_kwargs: _OutputStream(),
        check_output_settings=check_output_settings,
        query_devices=lambda **_kwargs: {
            "name": "System Default",
            "default_samplerate": 48000,
        },
    )
    monkeypatch.setitem(sys.modules, "sounddevice", sounddevice)

    VoiceAudioPlayer().play_pcm_stream([b"\x00\x00"], sample_rate=32000)

    check_output_settings.assert_called_once_with(
        device=None, samplerate=32000, channels=1, dtype="int16"
    )


def test_play_pcm_stream_reports_unsupported_default_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _unsupported(**_kwargs) -> None:
        raise ValueError("unsupported samplerate")

    sounddevice = SimpleNamespace(
        OutputStream=MagicMock(), check_output_settings=_unsupported
    )
    monkeypatch.setitem(sys.modules, "sounddevice", sounddevice)

    with pytest.raises(VoiceRecordingError, match="系统默认输出设备不支持"):
        VoiceAudioPlayer().play_pcm_stream([b"\x00\x00"], sample_rate=32000)


def test_play_pcm_stream_rejects_invalid_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "sounddevice", MagicMock())

    with pytest.raises(VoiceRecordingError, match="分片无效"):
        VoiceAudioPlayer().play_pcm_stream([b""], sample_rate=32000)


def test_play_pcm_stream_joins_an_int16_sample_across_chunk_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _OutputStream:
        def __init__(self, **kwargs) -> None:
            self.writes: list[object] = []

        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            return None

        def write(self, samples) -> None:
            self.writes.append(samples.copy())

    stream = _OutputStream()
    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(OutputStream=lambda **_: stream))

    VoiceAudioPlayer().play_pcm_stream([b"\x34", b"\x12\x78", b"\x56"], sample_rate=32000)

    assert [samples.flatten().tolist() for samples in stream.writes] == [[0x1234], [0x5678]]


def test_play_pcm_stream_rejects_an_incomplete_final_sample(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "sounddevice", MagicMock())

    with pytest.raises(VoiceRecordingError, match="末尾缺少"):
        VoiceAudioPlayer().play_pcm_stream([b"\x00"], sample_rate=32000)


def test_play_pcm_stream_checks_cancellation_at_10ms_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _OutputStream:
        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            return None

        def write(self, _samples) -> None:
            cancelled.set()

    cancelled = Event()
    references: list[bytes] = []
    monkeypatch.setitem(
        sys.modules,
        "sounddevice",
        SimpleNamespace(OutputStream=lambda **_: _OutputStream()),
    )

    completed = VoiceAudioPlayer().play_pcm_stream(
        [b"\x00\x00" * 960],
        sample_rate=32000,
        cancel_event=cancelled,
        on_output=references.append,
    )

    assert completed is False
    assert references == [b"\x00\x00" * 320]
