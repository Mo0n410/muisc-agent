"""Tests for app.voice.pipeline — adapters are fakes; no real mic / models."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.voice import NoSpeechDetected
from app.voice.models import AudioBuffer, SpeechSegment, TranscriptionResult
from app.voice.pipeline import VoicePipeline


class _FakeRecorder:
    def __init__(self, buffer: AudioBuffer) -> None:
        self._buffer = buffer
        self.calls: list[float] = []

    async def record(self, duration_seconds: float) -> AudioBuffer:
        self.calls.append(duration_seconds)
        return self._buffer


class _EndpointedFakeRecorder(_FakeRecorder):
    def __init__(self, buffer: AudioBuffer) -> None:
        super().__init__(buffer)
        self.endpoint_calls: list[dict[str, float | int | None]] = []
        self.last_endpoint_speech_detected = True

    async def record_until_silence(self, **kwargs) -> AudioBuffer:
        self.endpoint_calls.append(kwargs)
        return self._buffer


class _FakeVAD:
    def __init__(self, segments: list[SpeechSegment]) -> None:
        self._segments = segments
        self.paths: list[Path] = []

    def detect(self, wav_path: Path) -> list[SpeechSegment]:
        self.paths.append(wav_path)
        return list(self._segments)


class _WarmableFakeVAD(_FakeVAD):
    def __init__(self, segments: list[SpeechSegment], events: list[str]) -> None:
        super().__init__(segments)
        self._events = events

    def warm_up(self) -> None:
        self._events.append("vad")


class _FakeASR:
    def __init__(
        self,
        result: TranscriptionResult | None = None,
        *,
        inspect: callable = None,
        raise_exc: Exception | None = None,
    ) -> None:
        self._result = result
        self._inspect = inspect
        self._raise = raise_exc
        self.paths: list[Path] = []

    def transcribe(self, wav_path: Path) -> TranscriptionResult:
        self.paths.append(wav_path)
        if self._inspect is not None:
            self._inspect(wav_path)
        if self._raise is not None:
            raise self._raise
        assert self._result is not None
        return self._result


class _WarmableFakeASR(_FakeASR):
    def __init__(self, events: list[str]) -> None:
        super().__init__(
            TranscriptionResult.from_raw("你好", text="你好", inference_seconds=0.0)
        )
        self._events = events

    def warm_up(self) -> None:
        self._events.append("asr")


def _build_pipeline(
    vad_segments: list[SpeechSegment],
    asr: _FakeASR | None = None,
    *,
    padding_ms: int = 200,
    buffer: AudioBuffer | None = None,
    recordings_directory: Path | None = None,
) -> tuple[VoicePipeline, _FakeRecorder, _FakeVAD, _FakeASR]:
    if buffer is None:
        buffer = AudioBuffer(
            samples=np.ones(16000, dtype=np.float32),
            sample_rate=16000,
            channels=1,
        )
    recorder = _FakeRecorder(buffer)
    vad = _FakeVAD(vad_segments)
    if asr is None:
        asr = _FakeASR(TranscriptionResult.from_raw("你好", text="你好", inference_seconds=0.1))
    pipeline = VoicePipeline(
        recorder=recorder,  # type: ignore[arg-type]
        vad=vad,  # type: ignore[arg-type]
        recognizer=asr,  # type: ignore[arg-type]
        capture_sample_rate=buffer.sample_rate,
        asr_sample_rate=buffer.sample_rate,
        vad_padding_ms=padding_ms,
        recordings_directory=recordings_directory,
    )
    return pipeline, recorder, vad, asr


@pytest.mark.asyncio
async def test_pipeline_no_speech_raises_no_speech_detected() -> None:
    pipeline, _, _, _ = _build_pipeline(vad_segments=[])
    with pytest.raises(NoSpeechDetected):
        await pipeline.capture_and_transcribe(1.0)


@pytest.mark.asyncio
async def test_pipeline_warm_up_loads_vad_then_asr_without_recording() -> None:
    buffer = AudioBuffer(
        samples=np.ones(16000, dtype=np.float32), sample_rate=16000, channels=1
    )
    events: list[str] = []
    recorder = _FakeRecorder(buffer)
    pipeline = VoicePipeline(
        recorder=recorder,  # type: ignore[arg-type]
        vad=_WarmableFakeVAD([], events),  # type: ignore[arg-type]
        recognizer=_WarmableFakeASR(events),  # type: ignore[arg-type]
        capture_sample_rate=16000,
        asr_sample_rate=16000,
    )

    await pipeline.warm_up()

    assert events == ["vad", "asr"]
    assert recorder.calls == []


@pytest.mark.asyncio
async def test_pipeline_archives_raw_capture_before_vad_rejects_it(tmp_path: Path) -> None:
    """A user can inspect the actual mic audio even when VAD finds no speech."""
    import soundfile as sf  # type: ignore[import-not-found]

    buffer = AudioBuffer(
        samples=np.linspace(-0.5, 0.5, 8000, dtype=np.float32),
        sample_rate=16000,
        channels=1,
    )
    pipeline, _, _, _ = _build_pipeline(
        vad_segments=[],
        buffer=buffer,
        recordings_directory=tmp_path / "recordings",
    )

    with pytest.raises(NoSpeechDetected):
        await pipeline.capture_and_transcribe(1.0)

    recording = pipeline.last_recording_path
    assert recording is not None
    assert recording.parent == (tmp_path / "recordings").resolve()
    assert recording.name.startswith("input-")
    assert recording.suffix == ".wav"
    info = sf.info(str(recording))
    assert info.samplerate == 16000
    assert info.frames == 8000


@pytest.mark.asyncio
async def test_pipeline_skips_unconfirmed_silence_archive_for_continuous_mode(
    tmp_path: Path,
) -> None:
    """A continuous-mode start timeout must not fill the recording directory."""
    pipeline, recorder, vad, asr = _build_pipeline(
        vad_segments=[], recordings_directory=tmp_path / "recordings"
    )
    endpointed = _EndpointedFakeRecorder(recorder._buffer)
    endpointed.last_endpoint_speech_detected = False
    pipeline._recorder = endpointed  # type: ignore[assignment]

    with pytest.raises(NoSpeechDetected, match="端点未确认近讲语音"):
        await pipeline.capture_and_transcribe(
            1.0,
            archive_silence=False,
            require_endpoint_speech=True,
        )

    assert pipeline.last_endpoint_speech_detected is False
    assert pipeline.last_recording_path is None
    assert not (tmp_path / "recordings").exists()
    assert vad.paths == []
    assert asr.paths == []


@pytest.mark.asyncio
async def test_pipeline_archives_rejected_continuous_capture_only_when_debug_enabled(
    tmp_path: Path,
) -> None:
    """Rejected continuous candidates can be retained solely for calibration."""
    import soundfile as sf  # type: ignore[import-not-found]

    raw_buffer = AudioBuffer(
        samples=np.full(16_000, 0.03, dtype=np.float32),
        sample_rate=16_000,
        channels=1,
    )
    processed_buffer = AudioBuffer(
        samples=np.full(16_000, 0.02, dtype=np.float32),
        sample_rate=16_000,
        channels=1,
    )
    pipeline, recorder, vad, asr = _build_pipeline(
        vad_segments=[],
        buffer=processed_buffer,
        recordings_directory=tmp_path / "recordings",
    )
    endpointed = _EndpointedFakeRecorder(processed_buffer)
    endpointed.last_endpoint_speech_detected = False
    endpointed.last_raw_buffer = raw_buffer
    pipeline._recorder = endpointed  # type: ignore[assignment]

    with pytest.raises(NoSpeechDetected, match="端点未确认近讲语音"):
        await pipeline.capture_and_transcribe(
            1.0,
            archive_silence=True,
            require_endpoint_speech=True,
        )

    recording = pipeline.last_recording_path
    assert recording is not None
    assert recording.name.startswith("input-")
    assert sf.info(str(recording)).frames == 16_000
    archived = sorted((tmp_path / "recordings").glob("*.wav"))
    assert [path.name.split("-", 1)[0] for path in archived] == ["input", "processed"]
    assert vad.paths == []
    assert asr.paths == []


@pytest.mark.asyncio
async def test_pipeline_does_not_archive_when_disabled(tmp_path: Path) -> None:
    pipeline, _, _, _ = _build_pipeline(
        vad_segments=[SpeechSegment(start_ms=200, end_ms=800)],
        recordings_directory=None,
    )

    await pipeline.capture_and_transcribe(1.0)

    assert pipeline.last_recording_path is None
    assert list(tmp_path.iterdir()) == []


@pytest.mark.asyncio
async def test_pipeline_padding_extends_clip() -> None:
    segments = [SpeechSegment(start_ms=200, end_ms=800)]
    pipeline, _, vad, asr = _build_pipeline(vad_segments=segments)

    result = await pipeline.capture_and_transcribe(1.0)
    assert result.text == "你好"
    assert vad.paths and asr.paths
    assert vad.paths[0] != asr.paths[0]
    assert pipeline.last_timing.capture_seconds >= 0.0
    assert pipeline.last_timing.recognition_seconds >= 0.0


@pytest.mark.asyncio
async def test_pipeline_uses_endpointed_capture_when_recorder_supports_it() -> None:
    pipeline, recorder, _, _ = _build_pipeline(
        vad_segments=[SpeechSegment(start_ms=200, end_ms=800)]
    )
    endpointed = _EndpointedFakeRecorder(recorder._buffer)
    pipeline._recorder = endpointed  # type: ignore[assignment]

    await pipeline.capture_and_transcribe(3.0)

    assert recorder.calls == []
    assert endpointed.endpoint_calls == [
        {
            "max_duration_seconds": 3.0,
            "start_timeout_seconds": 3.0,
            "silence_seconds": 1.0,
            "min_speech_seconds": 0.25,
            "start_speech_seconds": 0.15,
            "energy_threshold": 0.012,
            "noise_multiplier": None,
            "chunk_ms": 50,
            "preroll_ms": 400,
        }
    ]


@pytest.mark.asyncio
async def test_pipeline_allows_continuous_min_speech_override() -> None:
    pipeline, recorder, _, _ = _build_pipeline(
        vad_segments=[SpeechSegment(start_ms=200, end_ms=800)]
    )
    endpointed = _EndpointedFakeRecorder(recorder._buffer)
    pipeline._recorder = endpointed  # type: ignore[assignment]

    await pipeline.capture_and_transcribe(3.0, endpoint_min_speech_seconds=0.15)

    assert endpointed.endpoint_calls[0]["min_speech_seconds"] == 0.15


# ------------------------------------------------- clip precision (real soundfile)


@pytest.mark.asyncio
async def test_pipeline_speech_wav_duration_matches_padding(
    tmp_path: Path,
) -> None:
    """1 s @ 16 kHz audio, segment 200–800 ms, padding 200 ms.
    Expected: speech.wav ≈ 1.0 s (clipped from 0 ms to 1000 ms).

    The soundfile probe runs inside the ASR call (before the
    TemporaryDirectory is closed) so the file still exists on disk.
    """
    import soundfile as sf  # type: ignore[import-not-found]

    captured: dict[str, object] = {}

    def _inspect(path: Path) -> None:
        info = sf.info(str(path))
        data, sr = sf.read(str(path), dtype="float32")
        captured["info"] = info
        captured["data_len"] = len(data)
        captured["sr"] = sr

    buffer = AudioBuffer(
        samples=np.ones(16000, dtype=np.float32),
        sample_rate=16000,
        channels=1,
    )
    asr = _FakeASR(
        TranscriptionResult.from_raw("ok", text="ok", inference_seconds=0.0),
        inspect=_inspect,
    )
    pipeline, _, _, _ = _build_pipeline(
        vad_segments=[SpeechSegment(start_ms=200, end_ms=800)],
        asr=asr,
        padding_ms=200,
        buffer=buffer,
    )
    await pipeline.capture_and_transcribe(1.0)

    info = captured["info"]
    sr = captured["sr"]
    data_len = captured["data_len"]
    assert info.samplerate == 16000
    assert info.channels == 1
    # 0 ms → 1000 ms = 1.0 s = 16000 frames.
    assert abs(info.duration - 1.0) < 1e-3
    assert data_len == 16000
    assert sr == 16000


@pytest.mark.asyncio
async def test_pipeline_speech_wav_duration_with_smaller_padding(
    tmp_path: Path,
) -> None:
    """1 s @ 16 kHz, segment 300–700 ms, padding 100 ms.
    Expected: speech.wav ≈ 0.6 s = 9600 frames; allow ±1 frame.
    """
    import soundfile as sf  # type: ignore[import-not-found]

    captured: dict[str, object] = {}

    def _inspect(path: Path) -> None:
        data, sr = sf.read(str(path), dtype="float32")
        captured["data_len"] = len(data)
        captured["sr"] = sr

    buffer = AudioBuffer(
        samples=np.ones(16000, dtype=np.float32),
        sample_rate=16000,
        channels=1,
    )
    asr = _FakeASR(
        TranscriptionResult.from_raw("ok", text="ok", inference_seconds=0.0),
        inspect=_inspect,
    )
    pipeline, _, _, _ = _build_pipeline(
        vad_segments=[SpeechSegment(start_ms=300, end_ms=700)],
        asr=asr,
        padding_ms=100,
        buffer=buffer,
    )
    await pipeline.capture_and_transcribe(1.0)

    sr = captured["sr"]
    data_len = captured["data_len"]
    # 200 ms → 800 ms = 0.6 s = 9600 frames @ 16 kHz. Allow ±1 frame.
    expected_frames = int(0.6 * sr)
    assert abs(data_len - expected_frames) <= 1, f"len(data)={data_len} expected≈{expected_frames}"
    assert sr == 16000


@pytest.mark.asyncio
async def test_pipeline_rejects_out_of_bounds_segment() -> None:
    """If the VAD segment starts past the end of the audio, raise
    NoSpeechDetected instead of constructing an empty AudioBuffer.
    """
    buffer = AudioBuffer(
        samples=np.ones(16000, dtype=np.float32),
        sample_rate=16000,
        channels=1,
    )
    # 1 second @ 16 kHz → total_ms ≈ 1000; segment starts at 9999.
    pipeline, _, _, _ = _build_pipeline(
        vad_segments=[SpeechSegment(start_ms=9999, end_ms=10000)],
        buffer=buffer,
    )
    with pytest.raises(NoSpeechDetected):
        await pipeline.capture_and_transcribe(1.0)


@pytest.mark.asyncio
async def test_pipeline_rejects_non_positive_segment_end() -> None:
    """A segment whose end_ms is non-positive (defensive case where the
    VAD adapter returned garbage) must be treated as no speech, not
    produce an empty AudioBuffer.
    """
    # Build a malicious segment that bypasses ``SpeechSegment``'s normal
    # invariants via ``object.__setattr__`` — we want to exercise the
    # pipeline's defensive guard, not the data class.
    raw_seg = SpeechSegment.__new__(SpeechSegment)
    object.__setattr__(raw_seg, "start_ms", -5)
    object.__setattr__(raw_seg, "end_ms", 0)

    pipeline, _, _, _ = _build_pipeline(vad_segments=[raw_seg])
    with pytest.raises(NoSpeechDetected):
        await pipeline.capture_and_transcribe(1.0)


# ----------------------------------------------------- TemporaryDirectory cleanup


@pytest.mark.asyncio
async def test_temporary_directory_removed_after_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Path] = {}

    real_td = __import__("tempfile").TemporaryDirectory

    def _spy_td(*args, **kwargs):
        result = real_td(*args, **kwargs)
        captured["path"] = Path(result.name)
        return result

    monkeypatch.setattr("app.voice.pipeline.tempfile.TemporaryDirectory", _spy_td)
    pipeline, _, _, _ = _build_pipeline(vad_segments=[SpeechSegment(start_ms=200, end_ms=800)])
    await pipeline.capture_and_transcribe(1.0)
    assert captured["path"].exists() is False, (
        "TemporaryDirectory was not cleaned up after a successful run"
    )


@pytest.mark.asyncio
async def test_temporary_directory_removed_after_no_speech(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Path] = {}

    real_td = __import__("tempfile").TemporaryDirectory

    def _spy_td(*args, **kwargs):
        result = real_td(*args, **kwargs)
        captured["path"] = Path(result.name)
        return result

    monkeypatch.setattr("app.voice.pipeline.tempfile.TemporaryDirectory", _spy_td)
    pipeline, _, _, _ = _build_pipeline(vad_segments=[])
    with pytest.raises(NoSpeechDetected):
        await pipeline.capture_and_transcribe(1.0)
    assert captured["path"].exists() is False, (
        "TemporaryDirectory was not cleaned up after NoSpeechDetected"
    )


@pytest.mark.asyncio
async def test_temporary_directory_removed_after_asr_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Path] = {}

    real_td = __import__("tempfile").TemporaryDirectory

    def _spy_td(*args, **kwargs):
        result = real_td(*args, **kwargs)
        captured["path"] = Path(result.name)
        return result

    monkeypatch.setattr("app.voice.pipeline.tempfile.TemporaryDirectory", _spy_td)
    from app.voice.errors import VoiceASRFailure

    asr = _FakeASR(raise_exc=VoiceASRFailure("asr down"))
    pipeline, _, _, _ = _build_pipeline(
        vad_segments=[SpeechSegment(start_ms=200, end_ms=800)],
        asr=asr,
    )
    with pytest.raises(VoiceASRFailure):
        await pipeline.capture_and_transcribe(1.0)
    assert captured["path"].exists() is False, (
        "TemporaryDirectory was not cleaned up after VoiceASRFailure"
    )


# --------------------------------------------------------- asyncio.to_thread


@pytest.mark.asyncio
async def test_vad_and_asr_run_in_worker_threads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """VAD.detect and ASR.transcribe are synchronous and CPU-bound;
    both must be offloaded to a worker thread so the asyncio event loop
    is never blocked.
    """
    import asyncio as _asyncio

    calls: list[tuple[str, tuple]] = []

    real_to_thread = _asyncio.to_thread

    async def _spy_to_thread(func, *args, **kwargs):
        calls.append((func.__qualname__, args))
        return await real_to_thread(func, *args, **kwargs)

    monkeypatch.setattr("app.voice.pipeline.asyncio.to_thread", _spy_to_thread)

    pipeline, _, _, _ = _build_pipeline(
        vad_segments=[SpeechSegment(start_ms=200, end_ms=800)],
        asr=_FakeASR(TranscriptionResult.from_raw("ok", text="ok", inference_seconds=0.0)),
    )
    await pipeline.capture_and_transcribe(1.0)

    qualnames = [name for name, _ in calls]
    # VAD.detect must run in a thread, not inline on the event loop.
    assert "_FakeVAD.detect" in qualnames
    # ASR.transcribe must also run in a thread.
    assert "_FakeASR.transcribe" in qualnames


@pytest.mark.asyncio
async def test_vad_runs_before_asr(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sequencing matters: ASR must read the speech.wav that VAD helped
    create, so VAD always runs first.
    """
    order: list[str] = []

    class _RecordingVAD(_FakeVAD):
        def detect(self, wav_path: Path) -> list[SpeechSegment]:
            order.append("vad")
            return super().detect(wav_path)

    class _RecordingASR(_FakeASR):
        def __init__(self) -> None:
            super().__init__(TranscriptionResult.from_raw("ok", text="ok", inference_seconds=0.0))

        def transcribe(self, wav_path: Path) -> TranscriptionResult:
            order.append("asr")
            return super().transcribe(wav_path)

    pipeline, _, _, _ = _build_pipeline(
        vad_segments=[SpeechSegment(start_ms=200, end_ms=800)],
        asr=_RecordingASR(),
    )
    pipeline._vad = _RecordingVAD(  # type: ignore[assignment]
        [SpeechSegment(start_ms=200, end_ms=800)]
    )
    await pipeline.capture_and_transcribe(1.0)
    assert order == ["vad", "asr"]


@pytest.mark.asyncio
async def test_asr_sees_speech_wav_while_thread_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """While ASR is running on the worker thread, the TemporaryDirectory
    that owns speech.wav must still be live. We confirm this by having
    the fake ASR check the file's existence from inside the thread.
    """

    seen: dict[str, bool] = {}

    class _PeekASR(_FakeASR):
        def __init__(self) -> None:
            super().__init__(TranscriptionResult.from_raw("ok", text="ok", inference_seconds=0.0))

        def transcribe(self, wav_path: Path) -> TranscriptionResult:
            seen["exists_in_thread"] = wav_path.exists()
            return super().transcribe(wav_path)

    pipeline, _, _, _ = _build_pipeline(
        vad_segments=[SpeechSegment(start_ms=200, end_ms=800)],
        asr=_PeekASR(),
    )
    await pipeline.capture_and_transcribe(1.0)
    assert seen["exists_in_thread"] is True


@pytest.mark.asyncio
async def test_asr_thread_exception_still_cleans_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An exception raised on the ASR worker thread must propagate out
    of ``capture_and_transcribe`` AND trigger TemporaryDirectory
    cleanup.
    """
    captured: dict[str, Path] = {}

    real_td = __import__("tempfile").TemporaryDirectory

    def _spy_td(*args, **kwargs):
        result = real_td(*args, **kwargs)
        captured["path"] = Path(result.name)
        return result

    monkeypatch.setattr("app.voice.pipeline.tempfile.TemporaryDirectory", _spy_td)

    from app.voice.errors import VoiceASRFailure

    asr = _FakeASR(raise_exc=VoiceASRFailure("asr thread boom"))
    pipeline, _, _, _ = _build_pipeline(
        vad_segments=[SpeechSegment(start_ms=200, end_ms=800)],
        asr=asr,
    )
    with pytest.raises(VoiceASRFailure):
        await pipeline.capture_and_transcribe(1.0)
    assert captured["path"].exists() is False
