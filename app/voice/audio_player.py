"""Lightweight WAV-file player for the TTS reply.

The music playback is owned by ``MpvPlayer`` (see
``app/music/player.py``) which is integrated through the
``MusicService``. The TTS reply, by contrast, is a short single-shot
WAV that we want to play through the local audio backend
**independently** of the music service so we can keep ducking the
music volume around the TTS playback window.

We deliberately use ``sounddevice`` + ``soundfile`` directly here
rather than extending ``MpvPlayer``: the TTS WAV is short-lived
(typically < 5 seconds) and shares the system audio device with
MPV. Spawning another MPV process for such a short clip would add
startup latency and complicate shutdown ordering.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Protocol, runtime_checkable

from app.voice.errors import VoiceRecordingError

logger = logging.getLogger(__name__)


class VoiceAudioPlayer:
    """Synchronous WAV player used by the TTS reply step.

    ``play_wav`` blocks until the clip is fully consumed. The voice
    CLI relies on this blocking behaviour to enforce a clean
    ducking window: the music volume is lowered, the TTS clip is
    played, and only then is the original volume restored.
    """

    def play_wav(self, path: Path) -> None:
        path = Path(path)
        if not path.exists():
            raise VoiceRecordingError(f"TTS wav 不存在: {path}")

        try:
            import soundfile as sf  # type: ignore
        except Exception as exc:  # noqa: BLE001
            raise VoiceRecordingError(
                f"soundfile 不可用: {exc!r}"
            ) from exc
        try:
            import sounddevice as sd  # type: ignore
        except Exception as exc:  # noqa: BLE001
            raise VoiceRecordingError(
                f"sounddevice 不可用: {exc!r}"
            ) from exc

        try:
            # The WAV header carries the model's true sample rate. Do not
            # discard it: sounddevice otherwise opens the stream at the
            # output device's default rate and changes speech pitch/speed
            # (especially on Bluetooth devices).
            data, sample_rate = sf.read(
                str(path), always_2d=False, dtype="float32"
            )
        except Exception as exc:  # noqa: BLE001
            raise VoiceRecordingError(
                f"读取 TTS wav 失败: {exc!r}"
            ) from exc

        if not sample_rate or int(sample_rate) <= 0:
            raise VoiceRecordingError(
                f"TTS wav 采样率无效: {sample_rate!r}"
            )

        try:
            sd.play(data, samplerate=int(sample_rate))
            sd.wait()
        except Exception as exc:  # noqa: BLE001
            raise VoiceRecordingError(
                f"播放 TTS wav 失败: {exc!r}"
            ) from exc


class FakeVoiceAudioPlayer:
    """In-memory stand-in for tests.

    Records every clip it was asked to play and the order in which
    ducking / unducking callbacks were issued (the ducking calls are
    applied externally by the voice CLI and observed separately).
    """

    def __init__(self) -> None:
        self.played: list[Path] = []
        self.exceptions: list[Exception] = []

    def play_wav(self, path: Path) -> None:
        if self.exceptions:
            raise self.exceptions.pop(0)
        self.played.append(Path(path))


@runtime_checkable
class _AudioPlayerLike(Protocol):
    def play_wav(self, path: Path) -> None: ...  # pragma: no cover
