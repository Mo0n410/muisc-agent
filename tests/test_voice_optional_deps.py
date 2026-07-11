"""Tests for app.voice — guarantees the package can be imported even
when the optional ``voice`` dependencies are not installed.

These tests use importlib + sys.modules manipulation to simulate a
phase-1 environment where ``numpy`` / ``sounddevice`` / ``funasr``
/ etc. are not present. They DO NOT remove the real numpy from
sys.modules — instead they verify the *attribute access* path stays
free of those imports.
"""

from __future__ import annotations

import importlib
import sys

import pytest


def test_app_voice_imports_without_touching_models() -> None:
    """Importing the app.voice package must succeed in any environment.

    The package's public data classes (AudioBuffer etc.) live behind a
    PEP 562 ``__getattr__`` so that ``import app.voice`` does not pull
    in numpy / scipy / sounddevice / funasr at module load.
    """
    # Make sure we have a fresh import of the package so __init__ runs.
    sys.modules.pop("app.voice", None)
    sys.modules.pop("app.voice.models", None)

    app_voice = importlib.import_module("app.voice")

    # The package itself is loaded.
    assert app_voice.__name__ == "app.voice"

    # The error hierarchy is available without touching models.py.
    assert app_voice.VoiceError.__name__ == "VoiceError"
    assert app_voice.VoiceDependencyError.__name__ == "VoiceDependencyError"
    assert app_voice.NoSpeechDetected.__name__ == "NoSpeechDetected"

    # ``__all__`` advertises the public surface.
    for name in (
        "AudioBuffer",
        "SpeechSegment",
        "TranscriptionResult",
        "VoiceError",
        "NoSpeechDetected",
    ):
        assert name in app_voice.__all__


def test_unknown_attribute_raises_attribute_error() -> None:
    """A typo in a consumer must NOT silently import numpy."""
    app_voice = importlib.import_module("app.voice")
    with pytest.raises(AttributeError):
        _ = app_voice.NotARealName


def test_models_lazy_load_only_on_attribute_access() -> None:
    """app.voice.models must NOT be loaded as a side effect of importing
    the package — only when one of AudioBuffer / SpeechSegment /
    TranscriptionResult is actually referenced.
    """
    sys.modules.pop("app.voice", None)
    sys.modules.pop("app.voice.models", None)

    assert "app.voice.models" not in sys.modules

    importlib.import_module("app.voice")

    # Still not loaded: import of the package alone doesn't reach models.
    assert "app.voice.models" not in sys.modules

    # Accessing the data classes triggers the import.
    _ = importlib.import_module("app.voice").AudioBuffer
    assert "app.voice.models" in sys.modules

    # Clean up so subsequent tests in this file start from a clean
    # cache (and don't see a stale AudioBuffer cached on the package
    # by a previous run of this test).
    for name in ("AudioBuffer", "SpeechSegment", "TranscriptionResult"):
        sys.modules["app.voice"].__dict__.pop(name, None)
    sys.modules.pop("app.voice.models", None)


def test_audio_buffer_accessible_through_voice_namespace() -> None:
    """Phase 2 environment check: ``from app.voice import AudioBuffer``
    resolves to the real class even though it was never imported at
    package load time.
    """
    from app.voice import AudioBuffer, SpeechSegment, TranscriptionResult

    assert AudioBuffer.__name__ == "AudioBuffer"
    assert SpeechSegment.__name__ == "SpeechSegment"
    assert TranscriptionResult.__name__ == "TranscriptionResult"


def test_voice_module_does_not_load_models_when_errors_only() -> None:
    """A consumer that only uses the error hierarchy never imports models."""
    sys.modules.pop("app.voice", None)
    sys.modules.pop("app.voice.models", None)

    app_voice = importlib.import_module("app.voice")
    _ = app_voice.VoiceASRFailure
    _ = app_voice.NoSpeechDetected

    assert "app.voice.models" not in sys.modules


def test_fake_no_numpy_phase1_simulation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulate the phase-1 environment where numpy is unavailable.

    We swap the real ``app.voice.models`` module for a fake one that
    raises ModuleNotFoundError when ``AudioBuffer`` is touched. The
    package itself must still import cleanly.
    """

    class _FakeModels:
        @staticmethod
        def __getattr__(name: str):  # noqa: D401 - test stub
            raise ModuleNotFoundError(
                f"No module named 'numpy' (fake simulation for {name})"
            )

    # Drop cached copies so the upcoming monkeypatch swap is visible
    # to the freshly-imported ``app.voice`` module.
    sys.modules.pop("app.voice", None)
    fake_models = _FakeModels()
    monkeypatch.setitem(sys.modules, "app.voice.models", fake_models)

    app_voice = importlib.import_module("app.voice")
    # Errors are available immediately.
    assert app_voice.VoiceError is not None

    # Accessing the model should propagate the simulated ImportError.
    with pytest.raises(ModuleNotFoundError):
        _ = app_voice.AudioBuffer
