"""Data classes for the voice pipeline.

The pipeline exchanges :class:`AudioBuffer` between recorder and
resampler, :class:`SpeechSegment` from VAD, and
:class:`TranscriptionResult` from ASR. Everything is validated at
construction time so downstream code can assume the invariants.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class AudioBuffer:
    """A mono / multichannel float32 PCM buffer.

    Invariants enforced in ``__post_init__``:
      * ``samples`` is a contiguous ``numpy.ndarray`` of dtype ``float32``;
      * when ``channels == 1`` the array is 1-D;
      * when ``channels > 1`` the array is 2-D ``(channels, samples)``;
      * ``sample_rate > 0`` and ``channels >= 1``;
      * ``samples`` is non-empty (at least one frame).
    """

    samples: np.ndarray
    sample_rate: int
    channels: int

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError(f"sample_rate must be > 0, got {self.sample_rate}")
        if self.channels < 1:
            raise ValueError(f"channels must be >= 1, got {self.channels}")
        arr = np.asarray(self.samples)
        if arr.size == 0:
            raise ValueError("AudioBuffer samples must not be empty")
        if arr.dtype != np.float32:
            arr = arr.astype(np.float32, copy=False)
        if self.channels == 1:
            if arr.ndim != 1:
                arr = arr.reshape(-1)
        else:
            if arr.ndim == 1:
                # A single channel squeezed to 1-D — promote so downstream
                # code can rely on the documented shape.
                arr = arr.reshape(self.channels, -1)
            elif arr.ndim != 2 or arr.shape[0] != self.channels:
                raise ValueError(
                    f"audio shape {arr.shape} does not match channels={self.channels}"
                )
        if not arr.flags["C_CONTIGUOUS"]:
            arr = np.ascontiguousarray(arr)
        # ``object.__setattr__`` to bypass the frozen dataclass.
        object.__setattr__(self, "samples", arr)

    @property
    def duration_seconds(self) -> float:
        if self.channels == 1:
            n = self.samples.shape[0]
        else:
            n = self.samples.shape[1]
        return n / float(self.sample_rate)


@dataclass(frozen=True)
class SpeechSegment:
    """A speech region detected by VAD, in milliseconds."""

    start_ms: int
    end_ms: int

    def __post_init__(self) -> None:
        if not isinstance(self.start_ms, int) or not isinstance(self.end_ms, int):
            raise ValueError("start_ms / end_ms must be int")
        if self.end_ms <= self.start_ms:
            raise ValueError(
                f"end_ms ({self.end_ms}) must be > start_ms ({self.start_ms})"
            )
        if self.start_ms < 0:
            raise ValueError(f"start_ms must be >= 0, got {self.start_ms}")


@dataclass(frozen=True)
class TranscriptionResult:
    """The result of an ASR pass on a single speech clip.

    ``raw_text`` is what the model returned (may contain SenseVoice
    tags such as ``<|zh|>`` / ``<|HAPPY|>``); ``text`` is the cleaned
    plain text after post-processing. Tag parsing is intentionally
    conservative — when in doubt the extra fields stay ``None``.
    """

    text: str
    raw_text: str
    language: str | None = None
    emotion: str | None = None
    event: str | None = None
    inference_seconds: float = 0.0

# Tag parsing — SenseVoice emits <|...|> tokens in a fixed order
    # BEFORE the actual transcript text:
    #     <|lang|><|emotion|><|event|><|withitn|>transcript
    # ``withitn`` is a post-processing flag, not an event — we record it
    # implicitly by ignoring any "withitn" token we see. Unknown tokens
    # in unexpected positions are tolerated: they are simply dropped.
    _SENSEVOICE_TAG_PATTERN = re.compile(r"<\|([^|>]+)\|>")

    @classmethod
    def _parse_tags(cls, raw: str) -> tuple[str | None, str | None, str | None]:
        """Parse ``<|lang|><|emotion|><|event|><|withitn|>...``.

        Returns ``(language, emotion, event)``. Missing or malformed
        positions return ``None``.
        """
        tags = cls._SENSEVOICE_TAG_PATTERN.findall(raw)
        # Pad so index access is always safe even when the model
        # returned a truncated header.
        padded = (tags + [None, None, None, None])[:4]

        language = padded[0] or None
        emotion = padded[1] or None
        # Tag index 3 is the "withitn" flag (or another internal flag).
        # Tag index 2 is the actual event token. We use slot 2 only when
        # it's a recognisable event and not the withitn flag.
        event_token = padded[2] or None
        if event_token and event_token.lower() == "withitn":
            event_token = None
        return language, emotion, event_token

    @classmethod
    def from_raw(
        cls,
        raw_text: str,
        *,
        text: str | None = None,
        inference_seconds: float = 0.0,
    ) -> TranscriptionResult:
        clean = (text if text is not None else raw_text).strip()
        language, emotion, event = cls._parse_tags(raw_text)
        return cls(
            text=clean,
            raw_text=raw_text,
            language=language,
            emotion=emotion,
            event=event,
            inference_seconds=inference_seconds,
        )


def to_mono(buffer: AudioBuffer) -> AudioBuffer:
    """Return a mono copy of ``buffer``.

    Averages channels when the input is multi-channel. The pipeline
    always operates on mono PCM.
    """
    if buffer.channels == 1:
        return buffer
    # Channels-first 2-D array.
    mono = buffer.samples.mean(axis=0).astype(np.float32, copy=False)
    return AudioBuffer(samples=mono, sample_rate=buffer.sample_rate, channels=1)


def _ensure_mono_1d(buffer: AudioBuffer) -> np.ndarray:
    """Return a contiguous 1-D float32 ndarray (mono)."""
    if buffer.channels == 1:
        return buffer.samples.reshape(-1)
    return buffer.samples.mean(axis=0).astype(np.float32, copy=False)


__all__ = [
    "AudioBuffer",
    "SpeechSegment",
    "TranscriptionResult",
    "to_mono",
    "_ensure_mono_1d",
]


def __getattr__(name: str) -> Any:  # pragma: no cover - re-export shim
    if name == "np":
        import numpy as _np  # local import for type-checkers
        return _np
    raise AttributeError(name)
