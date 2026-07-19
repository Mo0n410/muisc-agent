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
from collections.abc import Callable, Iterable
from pathlib import Path
from threading import Event
from typing import Protocol, runtime_checkable

from app.voice.errors import VoiceRecordingError

logger = logging.getLogger(__name__)


def _device_field(device: object, name: str) -> object | None:
    """Read a sounddevice device field from dict-like or mapping objects."""
    if isinstance(device, dict):
        return device.get(name)
    get = getattr(device, "get", None)
    if callable(get):
        try:
            return get(name)
        except Exception:  # noqa: BLE001 - diagnostics must stay non-fatal
            return None
    return getattr(device, name, None)


class VoiceAudioPlayer:
    """Synchronous WAV player used by the TTS reply step.

    ``play_wav`` blocks until the clip is fully consumed. The voice
    CLI relies on this blocking behaviour to enforce a clean
    ducking window: the music volume is lowered, the TTS clip is
    played, and only then is the original volume restored.
    """

    @staticmethod
    def _validate_default_output(
        sd: object, *, sample_rate: int, channels: int, dtype: str
    ) -> None:
        """Validate and log the current *system-default* output device.

        Passing ``device=None`` intentionally leaves device selection to the
        OS.  It is important that this code never captures a speaker or
        Bluetooth device identifier: users can still change their system
        output device while the assistant is running.
        """
        device = None
        query_devices = getattr(sd, "query_devices", None)
        if callable(query_devices):
            try:
                device = query_devices(kind="output")
            except Exception as exc:  # noqa: BLE001
                logger.warning("无法读取系统默认 TTS 输出设备: %r", exc)

        logger.info(
            "TTS output: system-default name=%r default_rate=%r requested_rate=%d "
            "channels=%d dtype=%s",
            _device_field(device, "name") if device is not None else None,
            _device_field(device, "default_samplerate") if device is not None else None,
            sample_rate,
            channels,
            dtype,
        )

        check_output_settings = getattr(sd, "check_output_settings", None)
        if not callable(check_output_settings):
            return
        try:
            check_output_settings(
                device=None,
                samplerate=sample_rate,
                channels=channels,
                dtype=dtype,
            )
        except Exception as exc:  # noqa: BLE001
            raise VoiceRecordingError(
                "系统默认输出设备不支持 TTS 音频参数"
                f"（{sample_rate}Hz, {channels} 声道, {dtype}）：{exc!r}"
            ) from exc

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
            self._validate_default_output(
                sd, sample_rate=int(sample_rate), channels=1, dtype="float32"
            )
            logger.info(
                "TTS WAV playback: samples=%d sample_rate=%d", len(data), sample_rate
            )
            sd.play(data, samplerate=int(sample_rate))
            sd.wait()
        except VoiceRecordingError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise VoiceRecordingError(
                f"播放 TTS wav 失败: {exc!r}"
            ) from exc

    def play_pcm_stream(
        self,
        chunks: Iterable[bytes],
        *,
        sample_rate: int,
        cancel_event: Event | None = None,
        on_output: Callable[[bytes], None] | None = None,
    ) -> bool:
        """Play signed-16-bit mono PCM as it arrives from streaming TTS.

        The first chunk is already available before this method is called, so
        opening the device and writing that chunk does not wait for the rest
        of the provider response. Keeping the provider iterator in this
        method applies natural backpressure and avoids collecting an entire
        reply in memory.
        """
        if int(sample_rate) <= 0:
            raise VoiceRecordingError(f"TTS PCM 采样率无效: {sample_rate!r}")
        try:
            import numpy as np  # type: ignore
            import sounddevice as sd  # type: ignore
        except Exception as exc:  # noqa: BLE001
            raise VoiceRecordingError(f"PCM 流播放依赖不可用: {exc!r}") from exc

        wrote_audio = False
        total_samples = 0
        peak = 0
        remainder = b""
        try:
            self._validate_default_output(
                sd, sample_rate=int(sample_rate), channels=1, dtype="int16"
            )
            with sd.OutputStream(
                samplerate=int(sample_rate), channels=1, dtype="int16"
            ) as output:
                frame_samples = max(1, int(sample_rate) // 100)
                for chunk in chunks:
                    if cancel_event is not None and cancel_event.is_set():
                        return False
                    if not isinstance(chunk, bytes) or not chunk:
                        raise VoiceRecordingError("TTS PCM 分片无效")
                    pcm = remainder + chunk
                    # A provider event boundary is not guaranteed to align
                    # with an int16 sample. Keep one trailing byte for the
                    # next event instead of corrupting or rejecting speech.
                    if len(pcm) % 2:
                        remainder = pcm[-1:]
                        pcm = pcm[:-1]
                    else:
                        remainder = b""
                    if not pcm:
                        continue
                    samples = np.frombuffer(pcm, dtype="<i2")
                    if not samples.size:
                        continue
                    for start in range(0, samples.size, frame_samples):
                        if cancel_event is not None and cancel_event.is_set():
                            return False
                        frame = samples[start : start + frame_samples]
                        output.write(frame.reshape(-1, 1))
                        if on_output is not None:
                            try:
                                on_output(frame.astype("<i2", copy=False).tobytes())
                            except Exception as exc:  # noqa: BLE001
                                raise VoiceRecordingError(
                                    f"TTS 输出参考回调失败: {exc}"
                                ) from exc
                        wrote_audio = True
                        total_samples += frame.size
                        peak = max(peak, int(np.abs(frame.astype("int32")).max()))
        except VoiceRecordingError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise VoiceRecordingError(f"播放 TTS PCM 流失败: {exc!r}") from exc
        if remainder:
            raise VoiceRecordingError("TTS PCM 流末尾缺少完整采样")
        if not wrote_audio:
            raise VoiceRecordingError("TTS PCM 流为空")
        logger.info(
            "TTS PCM playback completed: samples=%d duration=%.3fs sample_rate=%d peak=%d",
            total_samples,
            total_samples / int(sample_rate),
            sample_rate,
            peak,
        )
        return True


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

    def play_pcm_stream(self, chunks: Iterable[bytes], *, sample_rate: int, **_kwargs) -> bool:
        self.played.append(Path(f"pcm-{sample_rate}"))
        # Exercise the iterator so provider-side errors are observable in
        # tests, matching the production player behaviour.
        for _chunk in chunks:
            pass
        return True


@runtime_checkable
class _AudioPlayerLike(Protocol):
    def play_wav(self, path: Path) -> None: ...  # pragma: no cover

    def play_pcm_stream(
        self,
        chunks: Iterable[bytes],
        *,
        sample_rate: int,
        cancel_event: Event | None = None,
        on_output: Callable[[bytes], None] | None = None,
    ) -> bool: ...  # pragma: no cover
