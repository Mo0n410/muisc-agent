"""Tests for app.voice.models — no FunASR / sounddevice / torch needed."""

from __future__ import annotations

import numpy as np
import pytest

from app.voice.models import (
    AudioBuffer,
    SpeechSegment,
    TranscriptionResult,
    to_mono,
)


def test_audio_buffer_validates_sample_rate() -> None:
    with pytest.raises(ValueError):
        AudioBuffer(samples=np.zeros(4, dtype=np.float32), sample_rate=0, channels=1)


def test_audio_buffer_validates_channels() -> None:
    with pytest.raises(ValueError):
        AudioBuffer(samples=np.zeros(4, dtype=np.float32), sample_rate=16000, channels=0)


def test_audio_buffer_rejects_empty() -> None:
    with pytest.raises(ValueError):
        AudioBuffer(samples=np.zeros((0,), dtype=np.float32), sample_rate=16000, channels=1)


def test_audio_buffer_duration() -> None:
    samples = np.zeros(24000, dtype=np.float32)  # 1 second @ 24 kHz
    buf = AudioBuffer(samples=samples, sample_rate=24000, channels=1)
    assert buf.duration_seconds == pytest.approx(1.0)


def test_audio_buffer_mono_is_one_dimensional() -> None:
    samples = np.arange(100, dtype=np.float32)
    buf = AudioBuffer(samples=samples, sample_rate=16000, channels=1)
    assert buf.samples.ndim == 1
    assert buf.samples.dtype == np.float32


def test_audio_buffer_casts_to_float32() -> None:
    samples = np.array([0.1, 0.2, 0.3], dtype=np.float64)
    buf = AudioBuffer(samples=samples, sample_rate=16000, channels=1)
    assert buf.samples.dtype == np.float32


def test_audio_buffer_multichannel_is_two_dimensional() -> None:
    samples = np.zeros((2, 480), dtype=np.float32)
    buf = AudioBuffer(samples=samples, sample_rate=24000, channels=2)
    assert buf.samples.shape == (2, 480)


def test_to_mono_averages_channels() -> None:
    left = np.ones(100, dtype=np.float32) * 0.2
    right = np.ones(100, dtype=np.float32) * 0.4
    stereo = np.stack([left, right])
    buf = AudioBuffer(samples=stereo, sample_rate=16000, channels=2)
    mono = to_mono(buf)
    assert mono.channels == 1
    assert np.allclose(mono.samples, 0.3, atol=1e-6)


def test_to_mono_passes_through_mono() -> None:
    samples = np.ones(50, dtype=np.float32) * 0.5
    buf = AudioBuffer(samples=samples, sample_rate=16000, channels=1)
    assert to_mono(buf) is buf


def test_speech_segment_validates_order() -> None:
    with pytest.raises(ValueError):
        SpeechSegment(start_ms=100, end_ms=100)
    with pytest.raises(ValueError):
        SpeechSegment(start_ms=200, end_ms=100)


def test_speech_segment_rejects_negative() -> None:
    with pytest.raises(ValueError):
        SpeechSegment(start_ms=-1, end_ms=10)


def test_transcription_result_from_raw_strips_whitespace() -> None:
    result = TranscriptionResult.from_raw("  你好  ", text="\t你好\n", inference_seconds=0.5)
    assert result.text == "你好"
    assert result.raw_text == "  你好  "
    assert result.inference_seconds == 0.5


def test_transcription_result_defaults_for_unknown_tags() -> None:
    result = TranscriptionResult.from_raw("plain text only", inference_seconds=0.1)
    assert result.text == "plain text only"
    assert result.language is None
    assert result.emotion is None
    assert result.event is None


def test_sensevoice_full_four_tags() -> None:
    raw = "<|zh|><|NEUTRAL|><|Speech|><|withitn|>播放周杰伦的晴天。"
    result = TranscriptionResult.from_raw(raw, text="播放周杰伦的晴天。")
    assert result.language == "zh"
    assert result.emotion == "NEUTRAL"
    assert result.event == "Speech"
    assert "播放周杰伦的晴天" in result.text
    # ``withitn`` is the post-processing flag and must NOT leak into event.
    assert result.event != "withitn"


def test_sensevoice_language_only() -> None:
    raw = "<|zh|>播放周杰伦的晴天。"
    result = TranscriptionResult.from_raw(raw, text="播放周杰伦的晴天。")
    assert result.language == "zh"
    assert result.emotion is None
    assert result.event is None


def test_sensevoice_no_tags_at_all() -> None:
    raw = "播放周杰伦的晴天。"
    result = TranscriptionResult.from_raw(raw, text="播放周杰伦的晴天。")
    assert result.language is None
    assert result.emotion is None
    assert result.event is None


def test_sensevoice_short_tags_are_safe() -> None:
    """Fewer than 4 tags must not raise; missing slots stay None."""
    for raw in (
        "<|zh|>",
        "<|zh|><|NEUTRAL|>",
        "<|zh|><|NEUTRAL|><|Speech|>",
        "garbage <|a|> garbage <|b|> garbage",
        "<||>",  # empty tag body
        "<|withitn|>",  # only the flag, no transcript
        "",
    ):
        result = TranscriptionResult.from_raw(raw, text="")
        # No exception; slots may be None or filled depending on the input.
        assert isinstance(result.language, type(None) | str)
        assert isinstance(result.emotion, type(None) | str)
        assert isinstance(result.event, type(None) | str)
        # ``withitn`` must never end up in event.
        assert result.event != "withitn"


def test_sensevoice_withitn_in_event_slot_is_dropped() -> None:
    """If the model emits only ``<|withitn|>`` in the event slot, the
    event field must be ``None`` (not "withitn")."""
    raw = "<|en|><|HAPPY|><|withitn|>hello"
    result = TranscriptionResult.from_raw(raw, text="hello")
    assert result.language == "en"
    assert result.emotion == "HAPPY"
    assert result.event is None


def test_sensevoice_transcript_text_uses_clean_input() -> None:
    """``text`` must reflect the post-processed string the caller
    passed in, not the raw tagged form.
    """
    raw = "<|zh|><|NEUTRAL|><|Speech|><|withitn|>播放周杰伦的晴天。"
    result = TranscriptionResult.from_raw(raw, text="播放周杰伦的晴天。")
    assert result.text == "播放周杰伦的晴天。"
    assert "<|" not in result.text
