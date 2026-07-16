"""Tests for MPV PCM frame transport; no MPV or sound device required."""

from __future__ import annotations

import sys
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace

import numpy as np

from app.voice.audio_coordinator import (
    AudioFrameMixer,
    MpvPcmFifo,
    StereoPCMFrames,
    TtsFrameAdapter,
    VoiceAudioCoordinator,
    mix_stereo_frames,
)


def test_frame_queue_returns_silence_when_mpv_has_not_written_audio() -> None:
    frames = StereoPCMFrames(sample_rate=48000)
    assert frames.take() == bytes(1920)


def test_frame_queue_takes_one_aligned_block_and_pads_once() -> None:
    frames = StereoPCMFrames(sample_rate=48000)
    first = b"a" * frames.frame_bytes
    second = b"b" * frames.frame_bytes
    frames.put(first)
    frames.put(second)

    assert frames.take_block(5) == first + second + bytes(frames.frame_bytes * 3)


def test_music_frame_queue_applies_backpressure_instead_of_dropping_audio() -> None:
    frames = StereoPCMFrames(sample_rate=48000, max_buffer_seconds=0.01)
    first = b"a" * frames.frame_bytes
    second = b"b" * frames.frame_bytes
    frames.put(first)
    finished = Event()

    def producer() -> None:
        frames.put(second)
        finished.set()

    thread = Thread(target=producer)
    thread.start()
    assert not finished.wait(0.02)
    assert frames.take() == first
    assert finished.wait(0.2)
    assert frames.take() == second
    thread.join()


def test_fifo_splits_arbitrary_mpv_chunks_into_exact_frames(tmp_path: Path) -> None:
    frames = StereoPCMFrames(sample_rate=48000)
    observed: list[bytes] = []
    fifo = MpvPcmFifo(tmp_path, frames=frames, on_frame=observed.append)
    first = b"a" * 1920
    second = b"b" * 1920

    remainder = fifo._publish_complete_frames(first[:700])
    remainder = fifo._publish_complete_frames(remainder + first[700:] + second + b"tail")

    assert remainder == b"tail"
    assert observed == [first, second]
    assert frames.take() == first
    assert frames.take() == second


def test_fifo_owns_and_removes_its_private_path(tmp_path: Path) -> None:
    frames = StereoPCMFrames()
    fifo = MpvPcmFifo(tmp_path, frames=frames)
    fifo.start()
    assert fifo.path.exists()
    fifo.close()
    assert not fifo.path.exists()


def test_tts_adapter_turns_one_32khz_mono_frame_into_48khz_stereo_frame() -> None:
    adapter = TtsFrameAdapter(input_sample_rate=32000)
    frames = adapter.feed(b"\x34\x12" * 320) + adapter.flush()

    assert len(frames) == 1
    assert len(frames[0]) == 1920
    assert frames[0][:8] == b"\x34\x12\x34\x12\x34\x12\x34\x12"


def test_tts_adapter_flushes_and_resets_partial_final_frame() -> None:
    adapter = TtsFrameAdapter(input_sample_rate=32000)
    assert adapter.feed(b"\x01\x00" * 10) == []
    assert len(adapter.flush()) == 1
    adapter.feed(b"\x02\x00" * 10)
    adapter.reset()
    assert adapter.flush() == []


def test_tts_adapter_keeps_resampling_continuous_across_arbitrary_chunks() -> None:
    input_rate = 32000
    output_rate = 48000
    source = np.rint(
        np.sin(2 * np.pi * 997 * np.arange(3200) / input_rate) * 12000
    ).astype("<i2")
    pcm = source.tobytes()
    adapter = TtsFrameAdapter(
        input_sample_rate=input_rate,
        output_sample_rate=output_rate,
    )
    frames: list[bytes] = []
    offset = 0
    for chunk_bytes in (317, 1001, 62, 2049, 777, 4194):
        frames.extend(adapter.feed(pcm[offset : offset + chunk_bytes]))
        offset += chunk_bytes
    frames.extend(adapter.feed(pcm[offset:]))
    frames.extend(adapter.flush())

    rendered = np.frombuffer(b"".join(frames), dtype="<i2").reshape(-1, 2)[:, 0]
    expected_samples = round(source.size * output_rate / input_rate)
    expected = np.interp(
        np.arange(expected_samples) * input_rate / output_rate,
        np.arange(source.size),
        source.astype(np.float64),
    )

    assert rendered.size == expected_samples
    assert np.max(np.abs(rendered.astype(np.float64) - expected)) <= 1


def test_mixer_saturates_and_keeps_channels_independent() -> None:
    music = (30000).to_bytes(2, "little", signed=True) * 960
    tts = (10000).to_bytes(2, "little", signed=True) * 960
    mixed = mix_stereo_frames(music, tts)

    assert mixed == (32767).to_bytes(2, "little", signed=True) * 960


def test_authoritative_mixer_uses_same_frame_for_output_and_aec_reference() -> None:
    mixer = AudioFrameMixer()
    music = (1000).to_bytes(2, "little", signed=True) * 960
    tts = (2000).to_bytes(2, "little", signed=True) * 960
    mixer.music.put(music)
    mixer.tts.put(tts)

    rendered = mixer.render_next()

    assert rendered == (3000).to_bytes(2, "little", signed=True) * 960
    assert mixer.reference.take() == rendered


def test_output_frame_drops_queued_tts_immediately_after_cancellation(tmp_path: Path) -> None:
    coordinator = VoiceAudioCoordinator(tmp_path, tts_sample_rate=32000)
    coordinator.mixer.tts.put(b"t" * 1920)
    cancelled = Event()
    cancelled.set()
    coordinator._tts_cancel_event = cancelled

    assert coordinator.render_output_frame() == bytes(1920)
    assert len(coordinator.mixer.tts) == 0


def test_music_waits_for_100ms_prebuffer_and_rebuffers_after_underrun(
    tmp_path: Path,
) -> None:
    coordinator = VoiceAudioCoordinator(tmp_path, tts_sample_rate=32000)
    music = (1000).to_bytes(2, "little", signed=True) * 960
    for _ in range(9):
        coordinator.mixer.music.put(music)

    assert coordinator.render_output_frame() == bytes(1920)
    assert len(coordinator.mixer.music) == 9

    coordinator.mixer.music.put(music)
    for _ in range(10):
        assert coordinator.render_output_frame() == music
    assert coordinator.render_output_frame() == bytes(1920)

    coordinator.mixer.music.put(music)
    assert coordinator.render_output_frame() == bytes(1920)
    assert len(coordinator.mixer.music) == 1


def test_output_callback_renders_five_aec_frames_even_after_xrun(
    tmp_path: Path,
    monkeypatch,
) -> None:
    streams = []

    class FakeRawOutputStream:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs
            streams.append(self)

        def start(self) -> None:
            return None

        def stop(self) -> None:
            return None

        def close(self) -> None:
            return None

    fake_sounddevice = SimpleNamespace(
        check_output_settings=lambda **_kwargs: None,
        RawOutputStream=FakeRawOutputStream,
    )
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sounddevice)
    coordinator = VoiceAudioCoordinator(tmp_path, tts_sample_rate=32000)
    monkeypatch.setattr(coordinator.music_fifo, "start", lambda: None)
    coordinator.start()

    stream = streams[0]
    assert stream.kwargs["blocksize"] == 2400
    outdata = bytearray(b"x" * 9600)
    stream.kwargs["callback"](outdata, 2400, None, object())

    assert outdata == bytes(9600)
    assert len(coordinator.mixer.reference) == 5
    assert coordinator._output_xruns == 1
    coordinator.close()
