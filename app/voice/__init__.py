"""Phase 2 voice pipeline.

Importing this package MUST succeed even when the optional ``voice``
dependencies (``numpy`` / ``sounddevice`` / ``soundfile`` / ``scipy`` /
``torch`` / ``torchaudio`` / ``funasr`` / ``modelscope``) are not
installed. The data classes in :mod:`app.voice.models` depend on
``numpy`` at construction time, so they are *not* imported here at
module load — we expose them through a PEP 562 ``__getattr__`` hook
that defers the import until the user actually references the name.

Anything that genuinely requires the heavy deps (the recorder, the
FunASR-backed VAD / ASR, the scipy resampler) lives in its own
sub-module and is imported lazily inside the public methods.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from app.voice.errors import (
    NoSpeechDetected,
    VoiceAECFailure,
    VoiceASRFailure,
    VoiceDependencyError,
    VoiceDeviceError,
    VoiceError,
    VoiceRecordingError,
    VoiceVADFailure,
)

# Models that are lazily re-exported. The set is fixed so that any
# unknown attribute request still raises ``AttributeError`` rather than
# silently importing ``app.voice.models``.
_LAZY_MODELS = frozenset({"AudioBuffer", "SpeechSegment", "TranscriptionResult"})

if TYPE_CHECKING:  # pragma: no cover - import only for type checkers
    from app.voice.models import AudioBuffer, SpeechSegment, TranscriptionResult

__all__ = [
    "AudioBuffer",
    "NoSpeechDetected",
    "SpeechSegment",
    "TranscriptionResult",
    "VoiceASRFailure",
    "VoiceAECFailure",
    "VoiceDependencyError",
    "VoiceDeviceError",
    "VoiceError",
    "VoiceRecordingError",
    "VoiceVADFailure",
]


def __getattr__(name: str) -> Any:
    """PEP 562 lazy attribute resolution.

    * ``AudioBuffer`` / ``SpeechSegment`` / ``TranscriptionResult`` are
      re-exported from :mod:`app.voice.models` on first access (which
      requires ``numpy``).
    * Sub-module names (``pipeline`` / ``recorder`` / ``resampler`` /
      ``vad`` / ``asr``) are imported on demand so that callers and
      test monkeypatching can reach the submodule the same way they
      would after ``from app.voice import recorder``.
    * Any other unknown attribute raises ``AttributeError`` so that
      typos do not silently import numpy.
    """
    # Sub-modules: import and return.
    if name in {"pipeline", "recorder", "resampler", "vad", "asr"}:
        import importlib as _importlib

        full = f"app.voice.{name}"
        module = _importlib.import_module(full)
        globals()[name] = module
        return module

    if name in _LAZY_MODELS:
        from app.voice import models as _models  # local import — only on access

        value = globals().get(name)
        if value is None:
            value = getattr(_models, name)
            globals()[name] = value
        return value

    raise AttributeError(f"module 'app.voice' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(__all__) | set(globals().keys()))
