"""Tests for low-latency capture preprocessing."""

from __future__ import annotations

import numpy as np
import pytest

from app.voice.preprocessor import AdaptiveAudioPreprocessor


def _tone(*, sample_rate: int, hz: float, seconds: float, amplitude: float) -> np.ndarray:
    frames = int(sample_rate * seconds)
    timeline = np.arange(frames, dtype=np.float32) / sample_rate
    return amplitude * np.sin(2 * np.pi * hz * timeline).astype(np.float32)


def test_highpass_reduces_low_frequency_rumble() -> None:
    processor = AdaptiveAudioPreprocessor(
        sample_rate=24_000,
        highpass_hz=100,
        noise_suppression=False,
        automatic_gain_control=False,
    )
    rumble = _tone(sample_rate=24_000, hz=25, seconds=0.5, amplitude=0.1)
    processed = processor.process(rumble)

    # Ignore the filter warm-up. A 25 Hz signal is well below the configured
    # cutoff and should be substantially attenuated.
    assert AdaptiveAudioPreprocessor.rms(processed[2_400:]) < (
        AdaptiveAudioPreprocessor.rms(rumble[2_400:]) * 0.3
    )


def test_noise_gate_does_not_amplify_learned_quiet_background() -> None:
    processor = AdaptiveAudioPreprocessor(
        sample_rate=24_000,
        highpass_hz=0,
        noise_suppression=True,
        automatic_gain_control=True,
    )
    quiet_background = np.full(1_200, 0.02, dtype=np.float32)
    first = processor.process(quiet_background, apply_agc=False)
    processor.observe_background(AdaptiveAudioPreprocessor.rms(first))
    second = processor.process(quiet_background, apply_agc=False)

    # AGC must not turn a 0.02 RMS room signal into a speech-like 0.08 signal;
    # after learning the floor, the gate also attenuates it.
    assert AdaptiveAudioPreprocessor.rms(second) < 0.02
    assert processor.speech_threshold(0.012) >= 0.012


def test_agc_boosts_plausible_voice_but_is_bounded() -> None:
    processor = AdaptiveAudioPreprocessor(
        sample_rate=24_000,
        highpass_hz=0,
        noise_suppression=False,
        automatic_gain_control=True,
        agc_target_rms=0.08,
    )
    voice = _tone(sample_rate=24_000, hz=300, seconds=0.05, amplitude=0.07)
    processed = processor.process(voice)

    assert AdaptiveAudioPreprocessor.rms(processed) > AdaptiveAudioPreprocessor.rms(voice)
    assert np.max(np.abs(processed)) <= 1.0


def test_agc_is_not_applied_before_endpoint_confirms_speech() -> None:
    processor = AdaptiveAudioPreprocessor(
        sample_rate=24_000,
        highpass_hz=0,
        noise_suppression=False,
        automatic_gain_control=True,
    )
    voice = _tone(sample_rate=24_000, hz=300, seconds=0.05, amplitude=0.07)

    pre_confirmation = processor.process(voice, apply_agc=False)
    post_confirmation = processor.process(voice, apply_agc=True)

    assert AdaptiveAudioPreprocessor.rms(pre_confirmation) == pytest.approx(
        AdaptiveAudioPreprocessor.rms(voice)
    )
    assert AdaptiveAudioPreprocessor.rms(post_confirmation) > (
        AdaptiveAudioPreprocessor.rms(pre_confirmation)
    )


@pytest.mark.parametrize("sample_rate", [0, -1])
def test_preprocessor_rejects_invalid_sample_rate(sample_rate: int) -> None:
    with pytest.raises(ValueError, match="sample_rate"):
        AdaptiveAudioPreprocessor(sample_rate=sample_rate)
