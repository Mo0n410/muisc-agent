"""PCM transport primitives shared by MPV, the mixer, and WebRTC AEC.

It owns the bounded FIFO, frame ordering contracts, and the single PortAudio
output stream so CoreAudio output and the AEC reverse stream use identical
mixed frames.
"""

from __future__ import annotations

import os
import select
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path

import numpy as np


class StereoPCMFrames:
    """Thread-safe bounded queue of exact int16 stereo 10 ms PCM frames."""

    def __init__(self, *, sample_rate: int = 48000, max_buffer_seconds: float = 2.0) -> None:
        if sample_rate <= 0 or sample_rate % 100:
            raise ValueError("sample_rate must be a positive multiple of 100")
        if max_buffer_seconds <= 0:
            raise ValueError("max_buffer_seconds must be > 0")
        self.sample_rate = int(sample_rate)
        self.frame_bytes = self.sample_rate // 100 * 2 * 2
        self._max_frames = max(1, round(max_buffer_seconds * 100))
        self._frames: deque[bytes] = deque()
        self._condition = threading.Condition()

    def put(
        self,
        frame: bytes,
        *,
        stop_event: threading.Event | None = None,
        drop_oldest: bool = False,
    ) -> bool:
        if not isinstance(frame, bytes) or len(frame) != self.frame_bytes:
            raise ValueError(f"expected one {self.frame_bytes}-byte stereo PCM frame")
        with self._condition:
            if drop_oldest and len(self._frames) >= self._max_frames:
                self._frames.popleft()
            while len(self._frames) >= self._max_frames:
                if stop_event is not None and stop_event.is_set():
                    return False
                self._condition.wait(timeout=0.05)
            self._frames.append(frame)
            self._condition.notify_all()
        return True

    def take(self) -> bytes:
        """Return the oldest frame, or deterministic silence on an underrun."""
        return self.take_block(1)

    def take_block(self, frame_count: int) -> bytes:
        """Take several frames under one lock, padding an underrun with silence."""
        if frame_count <= 0:
            raise ValueError("frame_count must be > 0")
        with self._condition:
            available = min(frame_count, len(self._frames))
            frames = [self._frames.popleft() for _ in range(available)]
            self._condition.notify_all()
        if available < frame_count:
            frames.append(bytes(self.frame_bytes * (frame_count - available)))
        return b"".join(frames)

    def put_block(self, pcm: bytes, *, drop_oldest: bool = False) -> None:
        """Publish aligned frames under one lock; used by the audio callback."""
        if not isinstance(pcm, bytes) or not pcm or len(pcm) % self.frame_bytes:
            raise ValueError("PCM block must contain complete stereo frames")
        frames = [
            pcm[offset : offset + self.frame_bytes]
            for offset in range(0, len(pcm), self.frame_bytes)
        ]
        with self._condition:
            if len(frames) > self._max_frames:
                frames = frames[-self._max_frames :]
            if not drop_oldest and len(self._frames) + len(frames) > self._max_frames:
                raise ValueError("PCM block exceeds available queue capacity")
            while drop_oldest and len(self._frames) + len(frames) > self._max_frames:
                self._frames.popleft()
            self._frames.extend(frames)
            self._condition.notify_all()

    def clear(self) -> None:
        with self._condition:
            self._frames.clear()
            self._condition.notify_all()

    def __len__(self) -> int:
        with self._condition:
            return len(self._frames)


class MpvPcmFifo:
    """Read MPV's raw 48 kHz stereo PCM sink into exact mixer frames."""

    def __init__(
        self,
        directory: Path,
        *,
        frames: StereoPCMFrames,
        on_frame: Callable[[bytes], None] | None = None,
    ) -> None:
        self._directory = Path(directory)
        self._frames = frames
        self._on_frame = on_frame
        self._path = self._directory / f"music-agent-{os.getpid()}-{id(self):x}.pcm"
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._created = False

    @property
    def path(self) -> Path:
        return self._path

    def start(self) -> None:
        if self._thread is not None:
            return
        self._directory.mkdir(parents=True, exist_ok=True)
        os.mkfifo(self._path, 0o600)
        self._created = True
        self._thread = threading.Thread(target=self._run, name="music-pcm-fifo", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        self._frames.clear()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=1.0)
        self._thread = None
        if self._created:
            try:
                self._path.unlink()
            except FileNotFoundError:
                pass
            self._created = False

    def _run(self) -> None:
        remainder = b""
        while not self._stop.is_set():
            try:
                descriptor = os.open(self._path, os.O_RDONLY | os.O_NONBLOCK)
            except FileNotFoundError:
                return
            try:
                while not self._stop.is_set():
                    ready, _, _ = select.select([descriptor], [], [], 0.1)
                    if not ready:
                        continue
                    chunk = os.read(descriptor, self._frames.frame_bytes * 2)
                    if not chunk:
                        break
                    remainder = self._publish_complete_frames(remainder + chunk)
            finally:
                os.close(descriptor)

    def _publish_complete_frames(self, pcm: bytes) -> bytes:
        frame_bytes = self._frames.frame_bytes
        complete = len(pcm) // frame_bytes * frame_bytes
        for offset in range(0, complete, frame_bytes):
            frame = pcm[offset : offset + frame_bytes]
            if not self._frames.put(frame, stop_event=self._stop):
                return pcm[offset:]
            if self._on_frame is not None:
                self._on_frame(frame)
        return pcm[complete:]


class TtsFrameAdapter:
    """Convert MiniMax mono int16 PCM into 10 ms stereo mixer frames."""

    def __init__(self, *, input_sample_rate: int, output_sample_rate: int = 48000) -> None:
        if input_sample_rate <= 0 or input_sample_rate % 100:
            raise ValueError("input_sample_rate must be a positive multiple of 100")
        if output_sample_rate <= 0 or output_sample_rate % 100:
            raise ValueError("output_sample_rate must be a positive multiple of 100")
        self._input_rate = int(input_sample_rate)
        self._output_rate = int(output_sample_rate)
        self._output_frame_samples = self._output_rate // 100
        self._byte_remainder = b""
        self._source = np.empty(0, dtype=np.float64)
        self._source_position = 0.0
        self._pending = np.empty(0, dtype="<i2")
        self._input_samples_total = 0
        self._output_samples_total = 0

    @property
    def input_sample_rate(self) -> int:
        return self._input_rate

    def feed(self, pcm: bytes) -> list[bytes]:
        if not isinstance(pcm, bytes):
            raise ValueError("TTS PCM must be bytes")
        data = self._byte_remainder + pcm
        complete = len(data) // 2 * 2
        self._byte_remainder = data[complete:]
        if not complete:
            return []
        samples = np.frombuffer(data[:complete], dtype="<i2")
        self._input_samples_total += samples.size
        if self._input_rate == self._output_rate:
            self._append_output(samples)
        else:
            self._source = np.concatenate((self._source, samples.astype(np.float64)))
            self._append_output(self._resample_available())
        return self._take_frames()

    def flush(self) -> list[bytes]:
        if self._byte_remainder:
            raise ValueError("TTS PCM stream ended with an incomplete int16 sample")
        target = round(self._input_samples_total * self._output_rate / self._input_rate)
        missing = max(0, target - self._output_samples_total)
        if missing:
            tail = int(round(self._source[-1])) if self._source.size else 0
            self._append_output(np.full(missing, tail, dtype="<i2"))
        self._source = np.empty(0, dtype=np.float64)
        self._source_position = 0.0
        frames = self._take_frames()
        if self._pending.size:
            padded = np.pad(
                self._pending,
                (0, self._output_frame_samples - self._pending.size),
            ).astype("<i2")
            self._pending = np.empty(0, dtype="<i2")
            frames.append(self._stereo_frame(padded))
        return frames

    def reset(self) -> None:
        self._byte_remainder = b""
        self._source = np.empty(0, dtype=np.float64)
        self._source_position = 0.0
        self._pending = np.empty(0, dtype="<i2")
        self._input_samples_total = 0
        self._output_samples_total = 0

    def _resample_available(self) -> np.ndarray:
        if self._source.size < 2:
            return np.empty(0, dtype="<i2")
        step = self._input_rate / self._output_rate
        positions = np.arange(
            self._source_position,
            self._source.size - 1,
            step,
            dtype=np.float64,
        )
        if not positions.size:
            return np.empty(0, dtype="<i2")
        values = np.interp(positions, np.arange(self._source.size), self._source)
        next_position = self._source_position + positions.size * step
        consumed = int(next_position)
        self._source = self._source[consumed:]
        self._source_position = next_position - consumed
        return np.clip(np.rint(values), -32768, 32767).astype("<i2")

    def _append_output(self, samples: np.ndarray) -> None:
        if not samples.size:
            return
        converted = np.asarray(samples, dtype="<i2")
        self._pending = np.concatenate((self._pending, converted))
        self._output_samples_total += converted.size

    def _take_frames(self) -> list[bytes]:
        frames: list[bytes] = []
        while self._pending.size >= self._output_frame_samples:
            mono = self._pending[: self._output_frame_samples]
            self._pending = self._pending[self._output_frame_samples :]
            frames.append(self._stereo_frame(mono))
        return frames

    @staticmethod
    def _stereo_frame(mono: np.ndarray) -> bytes:
        return np.repeat(mono.reshape(-1, 1), 2, axis=1).astype(
            "<i2", copy=False
        ).tobytes()


class AudioFrameMixer:
    """One authoritative render path for speaker output and AEC reference."""

    def __init__(self, *, sample_rate: int = 48000) -> None:
        self.music = StereoPCMFrames(sample_rate=sample_rate, max_buffer_seconds=0.1)
        self.tts = StereoPCMFrames(sample_rate=sample_rate)
        self.reference = StereoPCMFrames(sample_rate=sample_rate)

    def render_next(
        self,
        *,
        include_music: bool = True,
        include_tts: bool = True,
    ) -> bytes:
        return self.render_block(
            1,
            include_music=include_music,
            include_tts=include_tts,
        )

    def render_block(
        self,
        frame_count: int,
        *,
        include_music: bool = True,
        include_tts: bool = True,
    ) -> bytes:
        if frame_count <= 0:
            raise ValueError("frame_count must be > 0")
        block_bytes = self.music.frame_bytes * frame_count
        music = self.music.take_block(frame_count) if include_music else bytes(block_bytes)
        tts = self.tts.take_block(frame_count) if include_tts else bytes(block_bytes)
        mixed = mix_stereo_frames(music, tts)
        self.reference.put_block(mixed, drop_oldest=True)
        return mixed

    def take_aec_reference(self) -> bytes:
        return self.reference.take()


class VoiceAudioCoordinator:
    """Own the one speaker stream used by music, TTS, and AEC reference."""

    def __init__(
        self,
        directory: Path,
        *,
        tts_sample_rate: int,
        sample_rate: int = 48000,
        output_device: int | str | None = None,
        on_output_level: Callable[[float], None] | None = None,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self._output_device = output_device
        self.mixer = AudioFrameMixer(sample_rate=self.sample_rate)
        self._tts_adapter = TtsFrameAdapter(
            input_sample_rate=tts_sample_rate, output_sample_rate=self.sample_rate
        )
        self.music_fifo = MpvPcmFifo(directory, frames=self.mixer.music)
        self._stream = None
        self._tts_cancel_event: threading.Event | None = None
        self._music_render_enabled = False
        self._tts_render_enabled = False
        self._output_xruns = 0
        self._on_output_level = on_output_level

    def start(self) -> None:
        if self._stream is not None:
            return
        try:
            import sounddevice as sd
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError("sounddevice is required for coordinated audio output") from exc
        try:
            sd.check_output_settings(
                device=self._output_device,
                samplerate=self.sample_rate,
                channels=2,
                dtype="int16",
            )
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"default output does not support {self.sample_rate}Hz stereo int16: {exc}"
            ) from exc
        self.music_fifo.start()
        frame_samples = self.sample_rate // 100
        output_frames = frame_samples * 5

        def callback(outdata, frames, _time, status) -> None:
            # PortAudio status describes an xrun that has already happened.
            # Silencing the next complete block creates another hard 50 ms
            # discontinuity, which is much more audible than the original
            # underrun. Always render the current block normally.
            if status:
                self._output_xruns += 1
            if frames != output_frames:
                outdata[:] = bytes(frames * 2 * 2)
                return
            outdata[:] = self.render_output_block(5)

        self._stream = sd.RawOutputStream(
            samplerate=self.sample_rate,
            device=self._output_device,
            channels=2,
            dtype="int16",
            blocksize=output_frames,
            callback=callback,
        )
        self._stream.start()

    def render_output_frame(self) -> bytes:
        """Return one speaker frame, applying local TTS cancellation first."""
        return self.render_output_block(1)

    def render_output_block(self, frame_count: int) -> bytes:
        """Render an aligned block with one queue lock and one NumPy mix."""
        if frame_count <= 0:
            raise ValueError("frame_count must be > 0")
        music_frames = len(self.mixer.music)
        if not self._music_render_enabled and music_frames >= 10:
            self._music_render_enabled = True
        elif self._music_render_enabled and music_frames == 0:
            self._music_render_enabled = False
        if self._tts_cancel_event is not None and self._tts_cancel_event.is_set():
            self.mixer.tts.clear()
            self._tts_render_enabled = False
        mixed = self.mixer.render_block(
            frame_count,
            include_music=self._music_render_enabled,
            include_tts=self._tts_render_enabled,
        )
        if self._on_output_level is not None and mixed:
            try:
                samples = np.frombuffer(mixed, dtype="<i2").astype(np.float32)
                level = float(np.sqrt(np.mean(samples * samples)) / 32768.0)
                self._on_output_level(level)
            except Exception:
                # A display-only meter must never interrupt speaker output.
                pass
        return mixed

    def submit_tts_pcm(self, pcm: bytes) -> None:
        for frame in self._tts_adapter.feed(pcm):
            self.mixer.tts.put(frame)

    def take_aec_reference(self) -> bytes:
        return self.mixer.take_aec_reference()

    def clear_aec_reference(self) -> None:
        self.mixer.reference.clear()

    def play_pcm_stream(
        self,
        chunks,
        *,
        sample_rate: int,
        cancel_event: threading.Event | None = None,
        **_kwargs,
    ) -> bool:
        if int(sample_rate) != self._tts_adapter.input_sample_rate:
            raise ValueError("coordinator TTS sample rate does not match MiniMax PCM")
        self._tts_adapter.reset()
        self.mixer.tts.clear()
        self._tts_render_enabled = False

        def submit_with_backpressure(chunk: bytes) -> bool:
            for frame in self._tts_adapter.feed(chunk):
                if cancel_event is not None and cancel_event.is_set():
                    return False
                while len(self.mixer.tts) >= 150:
                    if cancel_event is not None and cancel_event.is_set():
                        return False
                    time.sleep(0.005)
                self.mixer.tts.put(frame)
                if len(self.mixer.tts) >= 10:
                    self._tts_render_enabled = True
            return True

        self._tts_cancel_event = cancel_event
        try:
            for chunk in chunks:
                if cancel_event is not None and cancel_event.is_set():
                    self.mixer.tts.clear()
                    self._tts_adapter.reset()
                    self._tts_render_enabled = False
                    return False
                if not submit_with_backpressure(chunk):
                    self.mixer.tts.clear()
                    self._tts_adapter.reset()
                    self._tts_render_enabled = False
                    return False
        except Exception:
            if cancel_event is not None and cancel_event.is_set():
                self.mixer.tts.clear()
                self._tts_adapter.reset()
                self._tts_render_enabled = False
                return False
            raise
        for frame in self._tts_adapter.flush():
            self.mixer.tts.put(frame)
        self._tts_render_enabled = bool(len(self.mixer.tts))
        # The output callback consumes exactly 100 frames/sec. This keeps the
        # existing voice CLI's completion semantics without a second player.
        while len(self.mixer.tts):
            if cancel_event is not None and cancel_event.is_set():
                self.mixer.tts.clear()
                self._tts_adapter.reset()
                self._tts_render_enabled = False
                return False
            time.sleep(0.005)
        self._tts_render_enabled = False
        self._tts_cancel_event = None
        return True

    def close(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            stream.stop()
            stream.close()
        self.music_fifo.close()


def mix_stereo_frames(music: bytes, tts: bytes) -> bytes:
    """Saturating mix of aligned 10 ms stereo int16 PCM frames."""
    if not isinstance(music, bytes) or not isinstance(tts, bytes) or len(music) != len(tts):
        raise ValueError("music and TTS frames must be equally sized PCM bytes")
    if len(music) % 4:
        raise ValueError("stereo int16 PCM frame length must be divisible by four")
    music_samples = np.frombuffer(music, dtype="<i2").astype(np.int32)
    tts_samples = np.frombuffer(tts, dtype="<i2").astype(np.int32)
    return np.clip(music_samples + tts_samples, -32768, 32767).astype("<i2").tobytes()
