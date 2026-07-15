"""Low-latency microphone preprocessing for endpointing and ASR.

The processor is deliberately stateful: high-pass filtering, the estimated
background noise floor and gain control must survive PortAudio block boundaries.
It is a local fallback for platforms where a maintained WebRTC Audio Processing
binding is unavailable.  It is not presented as speaker separation: nearby,
clear human speech can still pass the gate.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np


class AudioPreprocessor(Protocol):
    """Stateful preprocessor used on capture blocks."""

    def reset(self) -> None:
        """Reset state for a new push-to-talk turn."""

    def process(self, block: np.ndarray, *, apply_agc: bool = True) -> np.ndarray:
        """Return an equally shaped float32 processed capture block."""

    def endpoint_rms(self) -> float:
        """Return the RMS after noise suppression and before AGC."""

    def observe_background(self, rms: float) -> None:
        """Update the background-noise estimate using a non-speech block."""

    def speech_threshold(
        self, absolute_threshold: float, *, noise_multiplier: float | None = None
    ) -> float:
        """Return the current endpoint threshold for a processed RMS value."""


class AdaptiveAudioPreprocessor:
    """High-pass, conservative noise gate and bounded automatic gain control.

    This module specifically avoids blindly normalising every capture block:
    doing so would amplify background conversation and make VAD false positives
    worse.  AGC is only applied to audio already above the configured absolute
    speech floor; low-level background is attenuated instead.
    """

    def __init__(
        self,
        *,
        sample_rate: int,
        highpass_hz: float = 100.0,
        noise_multiplier: float = 3.0,
        noise_suppression: bool = True,
        automatic_gain_control: bool = True,
        agc_target_rms: float = 0.08,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be > 0")
        if highpass_hz < 0 or highpass_hz >= sample_rate / 2:
            raise ValueError("highpass_hz must be >= 0 and below Nyquist")
        if noise_multiplier < 1:
            raise ValueError("noise_multiplier must be >= 1")
        if not 0 < agc_target_rms <= 1:
            raise ValueError("agc_target_rms must be in (0, 1]")
        self._sample_rate = int(sample_rate)
        self._highpass_hz = float(highpass_hz)
        self._noise_multiplier = float(noise_multiplier)
        self._noise_suppression = bool(noise_suppression)
        self._automatic_gain_control = bool(automatic_gain_control)
        self._agc_target_rms = float(agc_target_rms)
        self.reset()

    def reset(self) -> None:
        self._previous_input: np.ndarray | None = None
        self._previous_output: np.ndarray | None = None
        self._noise_floor: float | None = None
        self._endpoint_rms = 0.0

    @staticmethod
    def rms(block: np.ndarray) -> float:
        array = np.asarray(block, dtype=np.float32)
        if not array.size:
            return 0.0
        return float(np.sqrt(np.mean(np.square(array, dtype=np.float64))))

    def observe_background(self, rms: float) -> None:
        """Learn only from blocks the endpoint gate classified as non-speech."""
        value = max(0.0, float(rms))
        if self._noise_floor is None:
            self._noise_floor = value
            return
        # The slow rise prevents a single cough or click from making the next
        # turn impossible to start; a faster fall adapts after noise stops.
        alpha = 0.08 if value > self._noise_floor else 0.24
        self._noise_floor += alpha * (value - self._noise_floor)

    def speech_threshold(
        self, absolute_threshold: float, *, noise_multiplier: float | None = None
    ) -> float:
        multiplier = self._noise_multiplier if noise_multiplier is None else noise_multiplier
        if multiplier < 1:
            raise ValueError("noise_multiplier must be >= 1")
        threshold = float(absolute_threshold)
        if self._noise_floor is not None:
            threshold = max(threshold, self._noise_floor * multiplier)
        return min(threshold, 1.0)

    def endpoint_rms(self) -> float:
        """Return the latest endpoint metric without AGC gain applied.

        Endpointing must not be affected by output gain: AGC is useful for
        VAD/ASR input, but using its amplified samples for the stop gate can
        make low-level room noise look like continued speech.
        """
        return self._endpoint_rms

    def process(self, block: np.ndarray, *, apply_agc: bool = True) -> np.ndarray:
        array = np.asarray(block, dtype=np.float32)
        if array.ndim not in (1, 2):
            raise ValueError(f"audio block must be 1-D or 2-D, got {array.ndim}-D")
        if not array.size:
            return np.ascontiguousarray(array, dtype=np.float32)
        channels_last = array.reshape(-1, 1) if array.ndim == 1 else array
        if self._previous_input is None or self._previous_input.size != channels_last.shape[1]:
            self._previous_input = np.zeros(channels_last.shape[1], dtype=np.float32)
            self._previous_output = np.zeros(channels_last.shape[1], dtype=np.float32)

        if self._highpass_hz > 0:
            # One-pole high-pass filter: inexpensive enough for 10–50 ms
            # real-time blocks and effective for rumble, handling noise and
            # low-frequency Bluetooth/room noise.
            alpha = self._sample_rate / (
                self._sample_rate + 2.0 * np.pi * self._highpass_hz
            )
            output = np.empty_like(channels_last)
            previous_input = self._previous_input.copy()
            previous_output = self._previous_output.copy()
            for index, sample in enumerate(channels_last):
                current = alpha * (previous_output + sample - previous_input)
                output[index] = current
                previous_input = sample
                previous_output = current
            self._previous_input = previous_input
            self._previous_output = previous_output
        else:
            output = channels_last.copy()

        current_rms = self.rms(output)
        noise_floor = self._noise_floor
        if self._noise_suppression and noise_floor is not None and noise_floor > 0:
            # Soften rather than hard-cut quiet blocks to avoid audible clicks
            # and preserve weak consonants immediately around an utterance.
            gate_floor = noise_floor * 1.35
            if current_rms < gate_floor:
                output *= max(0.08, current_rms / gate_floor)
                current_rms = self.rms(output)

        self._endpoint_rms = current_rms

        # Do not raise quiet noise. The deliberately conservative 0.04 floor
        # means AGC only boosts a plausible near-mic voice, never low-level
        # room noise before the endpoint detector has confirmed speech.
        if apply_agc and self._automatic_gain_control and current_rms >= 0.04:
            gain = float(np.clip(self._agc_target_rms / current_rms, 0.5, 3.0))
            output *= gain

        result = output.reshape(-1) if array.ndim == 1 else output
        return np.ascontiguousarray(np.clip(result, -1.0, 1.0), dtype=np.float32)
