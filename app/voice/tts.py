"""TTS adapter (sherpa-onnx MeloTTS 44.1 kHz).

The adapter is **lazy-loaded** — the heavyweight
``sherpa_onnx.OfflineTts`` is only constructed on the first call to
:meth:`synthesize`, so the rest of the project can be imported (and
unit-tested) without the TTS dependency being pulled in.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from app.voice.errors import VoiceRecordingError, VoiceTTSFailure

logger = logging.getLogger(__name__)


@runtime_checkable
class SpeechSynthesizer(Protocol):
    """Abstract TTS interface used by the voice CLI."""

    def synthesize(self, text: str, output_path: Path) -> float:
        """Synthesize ``text`` into the wav file at ``output_path``.

        Returns the wall-clock time spent on inference (in seconds).
        Raises :class:`VoiceTTSFailure` on any model / I/O failure.
        """
        ...


class SherpaOnnxTTSSynthesizer:
    """sherpa-onnx VITS-MeloTTS adapter (44.1 kHz).

    The model directory passed in via ``model_name`` must contain
    ``model.onnx``, ``tokens.txt``, ``lexicon.txt`` and the rule FSTs
    (``phone.fst``, ``date.fst``, ``number.fst``).
    """

    def __init__(
        self,
        *,
        model_name: str,
        speaker_id: int = 0,
        speed: float = 1.0,
        max_num_sentences: int = 1,
        model_cache_root: str | None = None,
    ) -> None:
        self._model_name = model_name
        self._speaker_id = int(speaker_id)
        self._speed = float(speed)
        self._max_num_sentences = int(max_num_sentences)
        self._model_cache_root = (
            model_cache_root
            or str(Path.home() / "Library/Caches/music-agent/models")
        )
        self._tts: Any | None = None
        self._sherpa_onnx: Any | None = None
        self._sample_rate: int = 0

    @property
    def sample_rate(self) -> int:
        return int(self._sample_rate or 0)

    def _resolve_model_dir(self) -> Path:
        p = Path(self._model_name)
        if p.is_absolute() and p.is_dir():
            return p
        candidate = Path(self._model_cache_root) / self._model_name
        if candidate.is_dir():
            return candidate
        return p

    def _load(self) -> Any:
        if self._tts is not None:
            return self._tts
        try:
            import sherpa_onnx  # type: ignore
        except Exception as exc:  # noqa: BLE001
            raise VoiceTTSFailure(
                f"未找到 sherpa-onnx 依赖 ({exc!r})，请执行 "
                "``pip install sherpa-onnx``"
            ) from exc

        model_dir = self._resolve_model_dir()
        model_path = model_dir / "model.onnx"
        tokens_path = model_dir / "tokens.txt"
        lexicon_path = model_dir / "lexicon.txt"

        if not model_path.exists():
            raise VoiceTTSFailure(f"找不到 TTS 模型: {model_path}")
        if not tokens_path.exists():
            raise VoiceTTSFailure(f"找不到 TTS tokens: {tokens_path}")

        # Build the list of rule FSTs.  MeloTTS uses its lexicon and the
        # bundled cppjieba dictionary; ``data_dir`` is specifically for
        # espeak-ng data and must stay empty here.  Passing the model root
        # as ``data_dir`` silently makes sherpa ignore lexicon/tokens,
        # producing garbled or unintelligible speech.
        fsts: list[str] = []
        for name in ("phone.fst", "date.fst", "number.fst", "new_heteronym.fst"):
            p = model_dir / name
            if p.exists():
                fsts.append(str(p))

        dict_dir = model_dir / "dict"
        logger.info(
            "loading sherpa-onnx VITS-MeloTTS model_dir=%s fsts=%d dict=%s",
            model_dir, len(fsts), dict_dir if dict_dir.is_dir() else "<none>",
        )
        try:
            # Keep the mutable construction style for compatibility with
            # sherpa-onnx 1.13.x, whose pybind bindings require the base
            # OfflineTtsModelConfig as the first OfflineTtsConfig argument.
            mc = sherpa_onnx.OfflineTtsModelConfig()
            mc.vits.model = str(model_path)
            mc.vits.tokens = str(tokens_path)
            # Do not set this to model_dir: non-empty data_dir means
            # espeak-ng mode and causes lexicon/tokens to be ignored.
            mc.vits.data_dir = ""
            if lexicon_path.exists():
                mc.vits.lexicon = str(lexicon_path)
            # Newer sherpa-onnx builds expose dict_dir for MeloTTS's
            # bundled cppjieba data. Older builds do not, so retain a
            # lexicon-only fallback for them.
            if dict_dir.is_dir():
                try:
                    mc.vits.dict_dir = str(dict_dir)
                except (AttributeError, TypeError):
                    logger.debug("sherpa-onnx build has no vits.dict_dir")
            mc.vits.validate()

            cfg = sherpa_onnx.OfflineTtsConfig(
                mc,
                rule_fsts=",".join(fsts),
                max_num_sentences=self._max_num_sentences,
                silence_scale=0.2,
            )
            validate = getattr(cfg, "validate", None)
            if callable(validate) and validate() is False:
                raise VoiceTTSFailure("sherpa-onnx TTS 配置校验失败")
            self._tts = sherpa_onnx.OfflineTts(cfg)
            self._sherpa_onnx = sherpa_onnx
        except Exception as exc:  # noqa: BLE001
            raise VoiceTTSFailure(
                f"加载 sherpa-onnx TTS 模型失败: {exc!r}"
            ) from exc

        try:
            self._sample_rate = int(self._tts.sample_rate)
        except Exception:  # noqa: BLE001
            self._sample_rate = 44100
        return self._tts


    def _generate(self, tts: Any, text: str) -> Any:
        """Generate audio using the current sherpa-onnx Python API.

        Recent releases take a ``GenerationConfig`` object, while older
        releases accepted ``sid`` and ``speed`` keyword arguments. Keep a
        small compatibility fallback so an environment upgrade does not
        turn a valid model into a runtime failure.
        """
        module = self._sherpa_onnx
        config_factory = getattr(module, "GenerationConfig", None)
        if config_factory is not None:
            config = config_factory()
            config.sid = self._speaker_id
            config.speed = self._speed
            config.silence_scale = 0.2
            try:
                return tts.generate(text, config)
            except TypeError:
                logger.debug("falling back to legacy sherpa-onnx generate API")
        return tts.generate(
            text=text,
            sid=self._speaker_id,
            speed=self._speed,
        )

    def synthesize(self, text: str, output_path: Path) -> float:
        text = (text or "").strip()
        if not text:
            raise VoiceTTSFailure("TTS 输入文本为空")
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        tts = self._load()
        start = time.perf_counter()
        try:
            audio = self._generate(tts, text)
        except Exception as exc:  # noqa: BLE001
            raise VoiceTTSFailure(f"TTS 推理失败: {exc!r}") from exc
        inference_seconds = time.perf_counter() - start

        samples = _coerce_to_numpy(audio.samples)
        if samples.size == 0:
            raise VoiceTTSFailure("TTS 输出为空")
        if not np.all(np.isfinite(samples)):
            raise VoiceTTSFailure("TTS 输出包含 NaN / Inf")

        try:
            import soundfile as sf  # type: ignore
        except Exception as exc:  # noqa: BLE001
            raise VoiceRecordingError(
                f"soundfile 不可用: {exc!r}"
            ) from exc

        sr = int(getattr(audio, "sample_rate", 0)) or self.sample_rate
        if sr <= 0:
            raise VoiceTTSFailure(
                "TTS 输出没有有效采样率；拒绝使用猜测的默认采样率"
            )
        peak = float(np.max(np.abs(samples)))
        if peak > 1.0:
            raise VoiceTTSFailure(
                f"TTS 输出幅度异常（peak={peak:.3f}），疑似 dtype/量纲错误"
            )
        logger.info(
            "TTS audio sample_rate=%d dtype=%s shape=%s min=%.5f max=%.5f duration=%.3fs",
            sr, samples.dtype, samples.shape, float(np.min(samples)),
            float(np.max(samples)), samples.size / sr,
        )
        try:
            sf.write(
                str(output_path), samples, sr, subtype="PCM_16",
            )
        except Exception as exc:  # noqa: BLE001
            raise VoiceRecordingError(
                f"写入 TTS wav 失败: {exc!r}"
            ) from exc

        return float(inference_seconds)


def _coerce_to_numpy(samples: Any) -> np.ndarray:
    """Normalize sherpa-onnx samples to a 1-D float32 numpy array."""
    if hasattr(samples, "detach") and hasattr(samples, "cpu"):
        arr = samples.detach().cpu().numpy()
    else:
        arr = np.asarray(samples)
    if arr.ndim == 2:
        arr = arr[0]
    if arr.ndim > 1:
        arr = arr.reshape(-1)
    source_dtype = arr.dtype
    if np.issubdtype(source_dtype, np.integer):
        # Some sherpa wrappers expose PCM samples as int16. Convert them
        # to the float32 [-1, 1] convention expected by soundfile instead
        # of writing raw integer magnitudes into a float WAV.
        info = np.iinfo(source_dtype)
        scale = float(max(abs(info.min), info.max))
        arr = arr.astype(np.float32, copy=False) / scale
    elif arr.dtype != np.float32:
        arr = arr.astype(np.float32, copy=False)
    if not arr.flags["C_CONTIGUOUS"]:
        arr = np.ascontiguousarray(arr)
    return arr
