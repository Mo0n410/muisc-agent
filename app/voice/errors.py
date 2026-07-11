"""Voice pipeline error hierarchy.

These exceptions are raised by the lower-level adapters (recorder,
resampler, VAD, ASR) and translated by ``app.voice_cli`` into a
user-friendly Chinese message. They MUST NOT print directly.
"""


class VoiceError(Exception):
    """Base class for all voice pipeline failures."""


class VoiceDependencyError(VoiceError):
    """A required optional dependency (sounddevice / scipy / funasr / …)
    is missing on this Python environment."""


class VoiceDeviceError(VoiceError):
    """Microphone device is missing, busy, or its configuration is
    rejected by PortAudio."""


class VoiceRecordingError(VoiceError):
    """The recorder produced zero frames, the wrong number of frames,
    or otherwise unusable audio."""


class VoiceVADFailure(VoiceError):
    """FunASR FSMN-VAD could not run on the provided WAV file."""


class VoiceASRFailure(VoiceError):
    """FunASR SenseVoiceSmall could not transcribe the speech clip."""


class NoSpeechDetected(VoiceError):
    """VAD found no speech in the captured audio. The CLI uses this to
    exit with a non-error status code (no transcript to report)."""
