"""FunASR SenseVoiceSmall adapter.

Loads the model lazily on the first ``transcribe()`` call. The
auto-loaded model is shared across calls on the same instance. We use
``trust_remote_code=False`` and pass ``use_itn=True`` /
``batch_size_s=60`` so the output is plain text rather than the tagged
SenseVoice representation.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Protocol

from app.voice.errors import VoiceASRFailure, VoiceDependencyError
from app.voice.models import TranscriptionResult

logger = logging.getLogger(__name__)


class SpeechRecognizer(Protocol):
    """Abstract ASR."""

    def transcribe(self, wav_path: Path) -> TranscriptionResult: ...


def _import_funasr() -> tuple[Any, Any]:
    try:
        import funasr  # type: ignore[import-not-found]
        from funasr.utils.postprocess_utils import (  # type: ignore[import-not-found]
            rich_transcription_postprocess,
        )
    except Exception as exc:  # noqa: BLE001
        raise VoiceDependencyError(
            "缺少可选依赖 funasr，请执行 pip install -e '.[dev,voice]'"
        ) from exc
    return funasr.AutoModel, rich_transcription_postprocess


class SenseVoiceRecognizer:
    """FunASR SenseVoiceSmall wrapper."""

    def __init__(
        self,
        *,
        model_name: str = "iic/SenseVoiceSmall",
        device: str = "cpu",
        language: str = "zh",
        disable_update: bool = True,
    ) -> None:
        self._model_name = model_name
        self._device = device
        self._language = language
        self._disable_update = disable_update
        self._model: Any | None = None

    def _load(self) -> Any:
        if self._model is not None:
            return self._model
        AutoModel, _ = _import_funasr()
        logger.info(
            "loading FunASR SenseVoice model: %s (device=%s, lang=%s)",
            self._model_name, self._device, self._language,
        )
        try:
            self._model = AutoModel(
                model=self._model_name,
                trust_remote_code=False,
                device=self._device,
                disable_update=self._disable_update,
            )
        except Exception as exc:  # noqa: BLE001
            raise VoiceASRFailure(f"加载 ASR 模型失败: {exc}") from exc
        return self._model

    def warm_up(self) -> None:
        """Load the model before the first microphone turn."""
        self._load()

    def transcribe(self, wav_path: Path) -> TranscriptionResult:
        if wav_path is None:
            raise ValueError("wav_path is required")
        AutoModel, rich_transcription_postprocess = _import_funasr()
        model = self._load()
        started = time.perf_counter()
        try:
            raw_result = model.generate(
                input=str(wav_path),
                cache={},
                language=self._language,
                use_itn=True,
                batch_size_s=60,
            )
        except Exception as exc:  # noqa: BLE001
            raise VoiceASRFailure(f"ASR 推理失败: {exc}") from exc
        inference_seconds = time.perf_counter() - started

        raw_text = _extract_raw_text(raw_result)
        if not raw_text or not raw_text.strip():
            raise VoiceASRFailure("ASR 返回了空结果")

        # Post-processing failures are explicit VoiceASRFailure. We do
        # NOT fall back to ``raw_text`` (which still contains SenseVoice
        # tags like ``<|zh|>``) — that would leak model-internal tags
        # to the user as plain text.
        try:
            cleaned = rich_transcription_postprocess(raw_text)
        except Exception as exc:  # noqa: BLE001
            raise VoiceASRFailure(
                f"ASR 后处理失败: {exc}"
            ) from exc
        if not cleaned or not cleaned.strip():
            raise VoiceASRFailure("ASR 后处理结果为空")

        return TranscriptionResult.from_raw(
            raw_text=raw_text,
            text=cleaned.strip(),
            inference_seconds=float(inference_seconds),
        )


def _extract_raw_text(result: Any) -> str:
    """Pull a single string out of FunASR's *known* return shapes.

    Only these shapes are accepted (everything else returns ""):

      * ``str`` (already the transcript);
      * ``{"text": <str>}`` (single-segment dict);
      * ``[<str>]`` (single-element string list);
      * ``[{"text": <str>}]`` (single-segment dict inside a list);
      * ``[[<str>]]`` (nested list wrapping a string).

    Unknown dicts (``{"error": ...}``), numeric lists, arbitrary
    objects, etc. are dropped. We never fall back to ``str(result)``,
    which would happily render a wrong object as text and pretend it
    was a successful transcription.
    """
    if isinstance(result, str):
        return result
    if isinstance(result, dict):
        text = result.get("text")
        return text if isinstance(text, str) else ""
    if isinstance(result, (list, tuple)):
        if not result:
            return ""
        first = result[0]
        if isinstance(first, str):
            return first
        if isinstance(first, dict):
            text = first.get("text")
            return text if isinstance(text, str) else ""
        if isinstance(first, (list, tuple)) and first:
            inner = first[0]
            return inner if isinstance(inner, str) else ""
        return ""
    return ""
