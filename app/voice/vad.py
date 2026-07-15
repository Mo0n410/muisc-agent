"""FunASR FSMN-VAD adapter.

The detector is loaded lazily on the first ``detect()`` call and then
cached on the instance. The FunASR SDK import is deferred so the
package can be imported without the optional ``voice`` extra.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Protocol

from app.voice.errors import VoiceDependencyError, VoiceVADFailure
from app.voice.models import SpeechSegment

logger = logging.getLogger(__name__)


class VoiceActivityDetector(Protocol):
    """Abstract VAD."""

    def detect(self, wav_path: Path) -> list[SpeechSegment]: ...


def _import_funasr_auto_model() -> Any:
    try:
        from funasr import AutoModel  # type: ignore[import-not-found]
    except Exception as exc:  # noqa: BLE001
        raise VoiceDependencyError(
            "缺少可选依赖 funasr，请执行 pip install -e '.[dev,voice]'"
        ) from exc
    return AutoModel


class FunASRVAD:
    """FunASR FSMN-VAD wrapper.

    The first ``detect()`` call instantiates ``AutoModel(model="fsmn-vad",
    device="cpu", disable_update=True)`` and caches it for subsequent
    calls. The AutoModel is constructed without ``trust_remote_code``
    so a malicious model card cannot run arbitrary code on the host.
    """

    def __init__(
        self,
        *,
        model_name: str = "fsmn-vad",
        device: str = "cpu",
        disable_update: bool = True,
    ) -> None:
        self._model_name = model_name
        self._device = device
        self._disable_update = disable_update
        self._model: Any | None = None

    def _load(self) -> Any:
        if self._model is not None:
            return self._model
        AutoModel = _import_funasr_auto_model()
        logger.info("loading FunASR VAD model: %s (device=%s)", self._model_name, self._device)
        try:
            self._model = AutoModel(
                model=self._model_name,
                device=self._device,
                disable_update=self._disable_update,
            )
        except Exception as exc:  # noqa: BLE001
            raise VoiceVADFailure(f"加载 VAD 模型失败: {exc}") from exc
        return self._model

    def warm_up(self) -> None:
        """Load the model before the first microphone turn."""
        self._load()

    def detect(self, wav_path: Path) -> list[SpeechSegment]:
        if wav_path is None:
            raise ValueError("wav_path is required")
        model = self._load()
        try:
            result = model.generate(input=str(wav_path), cache={})
        except Exception as exc:  # noqa: BLE001
            raise VoiceVADFailure(f"VAD 推理失败: {exc}") from exc
        return _parse_vad_result(result)


def _coerce_vad_timestamp(value: Any) -> int | None:
    """Return a finite integer timestamp in milliseconds.

    Accepts Python ``int``, NumPy integer scalars, and finite float
    values that are exactly integral (``10.0`` OK, ``10.5`` rejected).
    Rejects NaN, ±Inf, booleans, strings, ``None``, complex, and any
    other shape. We never call ``int(value)`` on user input because
    that silently truncates ``10.9`` to ``10``.
    """
    # ``bool`` is a subclass of int in Python; exclude it explicitly
    # so True/False can't slip through as "timestamps".
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        # Reject non-integral floats.
        if not value.is_integer():
            return None
        return int(value)
    # NumPy integer scalars (np.int32 / np.int64 / …).
    try:
        import numpy as _np  # local import — module is already loaded
        # by the time we get here, but the guard keeps the helper
        # importable for unit tests that don't depend on numpy.
        if isinstance(value, _np.integer):
            return int(value)
    except ImportError:  # pragma: no cover - numpy always present here
        pass
    return None


def _parse_vad_result(result: Any) -> list[SpeechSegment]:
    """Convert the FunASR VAD JSON-like output to ``SpeechSegment``.

    Each row is validated as a strict integer timestamp pair. Invalid
    rows (non-numeric, fractional, NaN/Inf, bool, str, None, …) are
    silently dropped. After validation the remaining segments are
    sorted ascending by ``start_ms`` so callers can rely on
    ``segments[0].start_ms`` / ``segments[-1].end_ms``.
    """
    if not result:
        return []
    try:
        first = result[0]
    except (TypeError, IndexError):
        return []
    if not isinstance(first, dict):
        return []
    payload = first.get("value") if "value" in first else first
    if not isinstance(payload, list):
        return []

    segments: list[SpeechSegment] = []
    for item in payload:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        start_ms = _coerce_vad_timestamp(item[0])
        end_ms = _coerce_vad_timestamp(item[1])
        if start_ms is None or end_ms is None:
            continue
        # ``SpeechSegment`` enforces start >= 0 and end > start;
        # ``ValueError`` falls through the same silent-drop path.
        try:
            seg = SpeechSegment(start_ms=start_ms, end_ms=end_ms)
        except ValueError:
            continue
        segments.append(seg)

    segments.sort(key=lambda s: (s.start_ms, s.end_ms))
    return segments
