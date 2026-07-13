"""Tests for WAV playback preserving the file's sample rate."""

from __future__ import annotations

import sys
from pathlib import Path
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
