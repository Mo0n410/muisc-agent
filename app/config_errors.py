from __future__ import annotations


class ConfigurationError(RuntimeError):
    """Raised when a configuration value is unknown or unsupported.

    We refuse to silently fall back to a fake/mock implementation: the user
    must explicitly opt in by setting ``LLM_PROVIDER=fake`` /
    ``MUSIC_PROVIDER=mock``.
    """
