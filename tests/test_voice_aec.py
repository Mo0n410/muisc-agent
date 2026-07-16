"""Tests for the narrow WebRTC AEC adapter without native audio hardware."""

from __future__ import annotations

import pytest

from app.voice.aec import WebRTCAecProcessor
from app.voice.errors import VoiceAECFailure


class _FakeProcessor:
    def __init__(self, *_args) -> None:
        self.calls: list[tuple[str, object]] = []

    def set_stream_format(self, *args) -> None:
        self.calls.append(("stream", args))

    def set_reverse_stream_format(self, *args) -> None:
        self.calls.append(("reverse-format", args))

    def set_stream_delay(self, delay: int) -> None:
        self.calls.append(("delay", delay))

    def process_reverse_stream(self, frame: bytes) -> bytes:
        self.calls.append(("reverse", frame))
        return frame

    def process_stream(self, frame: bytes) -> bytes:
        self.calls.append(("forward", frame))
        return frame


def test_aec_processes_exactly_one_aligned_10ms_frame() -> None:
    created: list[_FakeProcessor] = []

    def factory(*args):
        processor = _FakeProcessor(*args)
        created.append(processor)
        return processor

    aec = WebRTCAecProcessor(
        sample_rate=48000,
        microphone_channels=1,
        reference_channels=2,
        delay_ms=73,
        processor_factory=factory,
    )

    microphone = b"m" * 960
    reference = b"r" * 1920
    assert aec.process(microphone, reference) == microphone
    assert created[0].calls == [
        ("stream", (48000, 1)),
        ("reverse-format", (48000, 2)),
        ("delay", 73),
        ("reverse", reference),
        ("forward", microphone),
    ]


@pytest.mark.parametrize("sample_rate", [24000, 44100])
def test_aec_rejects_rates_not_supported_by_webrtc(sample_rate: int) -> None:
    with pytest.raises(ValueError, match="only supports"):
        WebRTCAecProcessor(sample_rate=sample_rate, processor_factory=_FakeProcessor)


def test_aec_rejects_partial_reference_frame() -> None:
    aec = WebRTCAecProcessor(sample_rate=16000, processor_factory=_FakeProcessor)
    with pytest.raises(VoiceAECFailure, match="扬声器参考"):
        aec.process(b"m" * 320, b"r" * 639)


def test_aec_reset_recreates_adaptive_processor() -> None:
    created: list[_FakeProcessor] = []

    def factory(*args):
        processor = _FakeProcessor(*args)
        created.append(processor)
        return processor

    aec = WebRTCAecProcessor(sample_rate=16000, processor_factory=factory)
    aec.reset()
    assert len(created) == 2
