"""Microphone capture adapter.

The recorder is the *only* module that talks to PortAudio. It accepts
the device / sample-rate / channels from configuration, validates them
up-front, and runs the blocking ``sd.rec`` / ``sd.wait`` inside
``asyncio.to_thread`` so the event loop stays free.

The actual ``sounddevice`` import is deferred to ``record()`` so the
rest of the package (and the test suite) can be imported without the
optional ``voice`` dependency installed.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from threading import Event
from typing import Any, Protocol

import numpy as np

from app.voice.errors import (
    NoSpeechDetected,
    VoiceDependencyError,
    VoiceDeviceError,
    VoiceRecordingError,
)
from app.voice.models import AudioBuffer
from app.voice.preprocessor import AdaptiveAudioPreprocessor, AudioPreprocessor

logger = logging.getLogger(__name__)


# A single 50 ms click must not restart the end-of-turn silence timer. This
# does not delay real speech: a user needs only three contiguous 50 ms blocks
# before the recorder considers it a resumed utterance.
ENDPOINT_CONTINUATION_SECONDS = 0.15


class AudioRecorder(Protocol):
    """Abstract microphone recorder."""

    async def record(self, duration_seconds: float) -> AudioBuffer: ...

    async def record_until_silence(
        self,
        *,
        max_duration_seconds: float,
        start_timeout_seconds: float,
        silence_seconds: float,
        min_speech_seconds: float,
        energy_threshold: float,
        start_speech_seconds: float,
        noise_multiplier: float | None,
        chunk_ms: int,
        preroll_ms: int,
        on_speech_start: Callable[[], None] | None = None,
        on_level: Callable[[float], None] | None = None,
        stop_event: Event | None = None,
    ) -> AudioBuffer: ...


def _import_sounddevice() -> Any:
    try:
        import sounddevice as sd  # type: ignore[import-not-found]
    except Exception as exc:  # noqa: BLE001
        raise VoiceDependencyError(
            "缺少可选依赖 sounddevice，请执行 pip install -e '.[dev,voice]'"
        ) from exc
    return sd


class SoundDeviceRecorder:
    """sounddevice-based mono / multichannel recorder."""

    def __init__(
        self,
        *,
        device: int | str | None = None,
        sample_rate: int = 24000,
        channels: int = 1,
        dtype: str = "float32",
        preprocessor: AudioPreprocessor | None = None,
        noise_suppression: bool = False,
        automatic_gain_control: bool = False,
        highpass_hz: float = 0.0,
        agc_target_rms: float = 0.08,
        noise_multiplier: float = 3.0,
        aec_processor: Any | None = None,
        aec_reference_provider: Callable[[], bytes] | None = None,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be > 0, got {sample_rate}")
        if channels < 1:
            raise ValueError(f"channels must be >= 1, got {channels}")
        self._device = device
        self._sample_rate = int(sample_rate)
        self._channels = int(channels)
        self._dtype = dtype
        self._preprocessor = preprocessor or AdaptiveAudioPreprocessor(
            sample_rate=self._sample_rate,
            noise_suppression=noise_suppression,
            automatic_gain_control=automatic_gain_control,
            highpass_hz=highpass_hz,
            agc_target_rms=agc_target_rms,
            noise_multiplier=noise_multiplier,
        )
        self._last_raw_buffer: AudioBuffer | None = None
        self._last_endpoint_speech_detected = False
        self._aec_processor = aec_processor
        self._aec_reference_provider = aec_reference_provider

    @property
    def last_raw_buffer(self) -> AudioBuffer | None:
        """The raw counterpart of the latest endpointed processed capture."""
        return self._last_raw_buffer

    @property
    def last_endpoint_speech_detected(self) -> bool:
        """Whether the latest endpointed capture confirmed an utterance start."""
        return self._last_endpoint_speech_detected

    async def record(self, duration_seconds: float) -> AudioBuffer:
        if duration_seconds <= 0:
            raise ValueError(f"duration_seconds must be > 0, got {duration_seconds}")
        sd = _import_sounddevice()
        try:
            sd.check_input_settings(
                device=self._device,
                channels=self._channels,
                dtype=self._dtype,
                samplerate=self._sample_rate,
            )
        except Exception as exc:  # noqa: BLE001
            raise VoiceDeviceError(f"麦克风设备不可用或参数不被支持: {exc}") from exc

        def _blocking_capture() -> np.ndarray:
            frames = int(round(duration_seconds * self._sample_rate))
            try:
                data = sd.rec(
                    frames=frames,
                    samplerate=self._sample_rate,
                    channels=self._channels,
                    dtype=self._dtype,
                    device=self._device,
                )
                sd.wait()
            except Exception as exc:  # noqa: BLE001
                raise VoiceDeviceError(f"录音失败: {exc}") from exc
            return data

        try:
            raw = await asyncio.to_thread(_blocking_capture)
        except (NoSpeechDetected, VoiceDeviceError):
            raise
        except Exception as exc:  # noqa: BLE001
            raise VoiceRecordingError(f"录音线程异常: {exc}") from exc

        if raw is None or raw.size == 0:
            raise VoiceRecordingError("录音为空：未捕获到任何帧")

        # ``sounddevice`` always returns ``(frames, channels)``. The
        # downstream :class:`AudioBuffer` convention is mono 1-D and
        # multichannel ``(channels, frames)`` — transpose here.
        arr = np.asarray(raw)
        if arr.ndim == 3 or arr.ndim > 2:
            raise VoiceRecordingError(f"录音数据维度异常: ndim={arr.ndim}")
        if arr.size == 0:
            raise VoiceRecordingError("录音为空：未捕获到任何帧")

        # --- shape validation against the configured channel count ---
        if self._channels == 1:
            if arr.ndim == 1:
                pass  # already (frames,)
            elif arr.ndim == 2 and arr.shape[1] == 1:
                arr = arr.reshape(-1)  # (frames, 1) -> (frames,)
            else:
                raise VoiceRecordingError(f"单声道录音形状异常: shape={arr.shape}")
        else:  # channels > 1
            if arr.ndim != 2 or arr.shape[1] != self._channels:
                raise VoiceRecordingError(
                    f"多声道录音形状异常: shape={arr.shape}, expected last dim == {self._channels}"
                )
            # Transpose (frames, channels) -> (channels, frames).
            arr = arr.T

        # --- dtype handling ---
        # Integer PCM (int16 / int32) must be normalised to
        # [-1.0, 1.0] before being cast to float32 — otherwise the raw
        # integer magnitudes (~+/-32767) would survive and the
        # downstream VAD / ASR would treat them as ultra-hot audio.
        #
        # We divide by ``max(|min|, |max|)`` rather than by ``max``
        # so that the most negative sample maps to exactly -1.0 and
        # the most positive sample stays strictly inside [-1.0, 1.0].
        # For int16 this means a scale of 32768 instead of 32767:
        #   -32768 / 32768 = -1.0 exactly
        #   +32767 / 32768 = +0.9999695  (no overshoot)
        # Using ``info.max`` alone would push -32768/32767 to
        # approximately -1.0000305, violating AudioBuffer's
        # ``[-1.0, 1.0]`` invariant.
        #
        # Unsigned integer PCM is intentionally NOT supported in this
        # phase: dividing by ``info.max`` would map the silence midpoint
        # (i.e. 128 for uint8 / 32768 for uint16) to 0.5 instead of 0.0,
        # which corrupts any downstream silence-aware VAD. We refuse it
        # loudly rather than silently mis-normalise.
        if np.issubdtype(arr.dtype, np.integer):
            if not np.issubdtype(arr.dtype, np.signedinteger):
                raise VoiceRecordingError(f"录音 dtype 不被支持（无符号整数 PCM）: {arr.dtype}")
            info = np.iinfo(arr.dtype)
            scale = float(max(abs(info.min), abs(info.max)))
            arr = arr.astype(np.float32) / scale
        elif np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float32, copy=False)
        else:
            raise VoiceRecordingError(f"录音 dtype 不被支持: {arr.dtype}")

        if not np.all(np.isfinite(arr)):
            raise VoiceRecordingError("录音包含 NaN / Inf，无法继续")

        if not arr.flags["C_CONTIGUOUS"]:
            arr = np.ascontiguousarray(arr)

        # Frame count: mono -> arr.shape[0]; multichannel channels-first
        # -> arr.shape[1].
        frames = arr.shape[1] if arr.ndim == 2 else arr.shape[0]
        logger.debug(
            "recorded %d frames @ %d Hz, channels=%d",
            frames,
            self._sample_rate,
            self._channels,
        )
        return AudioBuffer(
            samples=arr,
            sample_rate=self._sample_rate,
            channels=self._channels,
        )

    async def record_until_silence(
        self,
        *,
        max_duration_seconds: float,
        start_timeout_seconds: float,
        silence_seconds: float,
        min_speech_seconds: float,
        energy_threshold: float,
        start_speech_seconds: float = 0.0,
        noise_multiplier: float | None = None,
        chunk_ms: int,
        preroll_ms: int,
        on_speech_start: Callable[[], None] | None = None,
        on_level: Callable[[float], None] | None = None,
        stop_event: Event | None = None,
    ) -> AudioBuffer:
        """Capture one utterance using lightweight real-time endpointing.

        The full FSMN VAD still validates and trims this recording in
        :class:`VoicePipeline`. This small RMS gate only controls the
        microphone lifetime, so the CLI does not wait for a fixed capture
        window after the speaker has finished.
        """
        if max_duration_seconds <= 0:
            raise ValueError("max_duration_seconds must be > 0")
        if start_timeout_seconds <= 0:
            raise ValueError("start_timeout_seconds must be > 0")
        if silence_seconds <= 0:
            raise ValueError("silence_seconds must be > 0")
        if min_speech_seconds < 0:
            raise ValueError("min_speech_seconds must be >= 0")
        if start_speech_seconds < 0:
            raise ValueError("start_speech_seconds must be >= 0")
        if not 0 < energy_threshold <= 1:
            raise ValueError("energy_threshold must be in (0, 1]")
        if noise_multiplier is not None and noise_multiplier < 1:
            raise ValueError("noise_multiplier must be >= 1")
        if chunk_ms <= 0:
            raise ValueError("chunk_ms must be > 0")
        if preroll_ms < 0:
            raise ValueError("preroll_ms must be >= 0")

        self._last_endpoint_speech_detected = False
        self._last_raw_buffer = None
        reference_owner = getattr(self._aec_reference_provider, "__self__", None)
        clear_reference = getattr(reference_owner, "clear_aec_reference", None)
        if callable(clear_reference):
            clear_reference()
        sd = _import_sounddevice()
        try:
            sd.check_input_settings(
                device=self._device,
                channels=self._channels,
                dtype=self._dtype,
                samplerate=self._sample_rate,
            )
        except Exception as exc:  # noqa: BLE001
            raise VoiceDeviceError(f"麦克风设备不可用或参数不被支持: {exc}") from exc

        chunk_frames = max(1, round(self._sample_rate * chunk_ms / 1000))

        def _blocking_capture() -> np.ndarray:
            processed_chunks: list[np.ndarray] = []
            raw_chunks: list[np.ndarray] = []
            # Keep the actual input observed before endpointing too. Normally
            # only ``chunks`` is returned (speech + pre-roll), but when no
            # speech crosses the RMS threshold this lets the pipeline archive
            # the quiet input for later inspection before VAD rejects it.
            observed_processed_chunks: list[np.ndarray] = []
            observed_raw_chunks: list[np.ndarray] = []
            preroll_processed: list[np.ndarray] = []
            preroll_raw: list[np.ndarray] = []
            candidate_processed: list[np.ndarray] = []
            candidate_raw: list[np.ndarray] = []
            started = False
            elapsed_frames = 0
            speech_frames = 0
            trailing_silence_frames = 0
            continuation_speech_frames = 0
            max_frames = round(max_duration_seconds * self._sample_rate)
            start_timeout_frames = round(start_timeout_seconds * self._sample_rate)
            silence_frames = round(silence_seconds * self._sample_rate)
            min_speech_frames = round(min_speech_seconds * self._sample_rate)
            start_speech_frames = round(start_speech_seconds * self._sample_rate)
            continuation_speech_required_frames = round(
                ENDPOINT_CONTINUATION_SECONDS * self._sample_rate
            )
            candidate_frames = 0
            preroll_frames = round(preroll_ms * self._sample_rate)
            self._preprocessor.reset()

            try:
                with sd.InputStream(
                    samplerate=self._sample_rate,
                    blocksize=chunk_frames,
                    channels=self._channels,
                    dtype=self._dtype,
                    device=self._device,
                ) as stream:
                    while elapsed_frames < max_frames:
                        if stop_event is not None and stop_event.is_set():
                            break
                        frames_to_read = min(chunk_frames, max_frames - elapsed_frames)
                        block, overflowed = stream.read(frames_to_read)
                        if overflowed:
                            logger.warning("microphone input overflow during endpoint capture")
                        block = np.asarray(block)
                        if block.size == 0:
                            continue
                        captured_raw_block = block.copy()
                        endpoint_block = captured_raw_block
                        if self._aec_processor is not None and self._aec_reference_provider is not None:
                            endpoint_block = self._apply_aec(captured_raw_block)
                        # Before an utterance is confirmed, AGC must stay off:
                        # boosting an uncertain block could turn distant speech
                        # or room noise into a false start. Once the continuous
                        # speech gate opens, AGC can stabilise the user's voice.
                        processed_block = self._preprocessor.process(
                            endpoint_block, apply_agc=started
                        )
                        observed_raw_chunks.append(captured_raw_block)
                        observed_processed_chunks.append(processed_block)
                        elapsed_frames += block.shape[0]
                        # Use the metric captured before AGC. The audio sent
                        # to VAD/ASR may be gain-adjusted, but endpointing must
                        # keep low-level tail noise from being amplified into
                        # apparent continuing speech.
                        rms = self._preprocessor.endpoint_rms()
                        if on_level is not None:
                            try:
                                on_level(rms)
                            except Exception as exc:  # noqa: BLE001
                                logger.warning("microphone level callback failed: %s", exc)
                        threshold = self._preprocessor.speech_threshold(
                            energy_threshold, noise_multiplier=noise_multiplier
                        )
                        is_speech = rms >= threshold

                        if not started:
                            if is_speech:
                                candidate_processed.append(processed_block)
                                candidate_raw.append(captured_raw_block)
                                candidate_frames += block.shape[0]
                                if candidate_frames >= start_speech_frames:
                                    started = True
                                    self._last_endpoint_speech_detected = True
                                    if on_speech_start is not None:
                                        try:
                                            on_speech_start()
                                        except Exception as exc:  # noqa: BLE001
                                            logger.warning(
                                                "endpoint speech-start callback failed: %s", exc
                                            )
                                    processed_chunks.extend(preroll_processed)
                                    raw_chunks.extend(preroll_raw)
                                    processed_chunks.extend(candidate_processed)
                                    raw_chunks.extend(candidate_raw)
                                    speech_frames += candidate_frames
                            elif elapsed_frames >= start_timeout_frames:
                                break
                            else:
                                self._preprocessor.observe_background(rms)
                                candidate_processed.clear()
                                candidate_raw.clear()
                                candidate_frames = 0
                                preroll_processed.append(processed_block)
                                preroll_raw.append(captured_raw_block)
                                retained_frames = sum(item.shape[0] for item in preroll_processed)
                                while preroll_processed and retained_frames > preroll_frames:
                                    retained_frames -= preroll_processed.pop(0).shape[0]
                                    preroll_raw.pop(0)
                            continue

                        processed_chunks.append(processed_block)
                        raw_chunks.append(captured_raw_block)
                        if is_speech:
                            speech_frames += block.shape[0]
                            continuation_speech_frames += block.shape[0]
                            if (
                                continuation_speech_frames
                                >= continuation_speech_required_frames
                            ):
                                trailing_silence_frames = 0
                        else:
                            self._preprocessor.observe_background(rms)
                            continuation_speech_frames = 0
                            trailing_silence_frames += block.shape[0]
                            if (
                                speech_frames >= min_speech_frames
                                and trailing_silence_frames >= silence_frames
                            ):
                                break
            except Exception as exc:  # noqa: BLE001
                raise VoiceDeviceError(f"录音失败: {exc}") from exc

            if processed_chunks:
                raw = np.concatenate(raw_chunks, axis=0)
                self._last_raw_buffer = self._audio_buffer_from_raw(raw)
                return np.concatenate(processed_chunks, axis=0)
            if observed_processed_chunks:
                raw = np.concatenate(observed_raw_chunks, axis=0)
                self._last_raw_buffer = self._audio_buffer_from_raw(raw)
                return np.concatenate(observed_processed_chunks, axis=0)
            raise NoSpeechDetected("录音为空：未捕获到任何帧")

        try:
            raw = await asyncio.to_thread(_blocking_capture)
        except (NoSpeechDetected, VoiceDeviceError):
            raise
        except Exception as exc:  # noqa: BLE001
            raise VoiceRecordingError(f"录音线程异常: {exc}") from exc

        return self._audio_buffer_from_raw(raw)

    def _apply_aec(self, block: np.ndarray) -> np.ndarray:
        if self._channels != 1:
            raise VoiceRecordingError("AEC 仅支持单声道麦克风")
        samples = np.asarray(block, dtype=np.float32).reshape(-1)
        frame_samples = self._aec_processor.frame_samples
        if samples.size % frame_samples:
            raise VoiceRecordingError("AEC 输入必须对齐 10ms 帧")
        output: list[np.ndarray] = []
        for offset in range(0, samples.size, frame_samples):
            frame = np.clip(samples[offset : offset + frame_samples], -1, 1)
            microphone = np.rint(frame * 32767).astype("<i2").tobytes()
            cleaned = self._aec_processor.process(microphone, self._aec_reference_provider())
            output.append(np.frombuffer(cleaned, dtype="<i2").astype(np.float32) / 32768)
        return np.concatenate(output).reshape(-1, 1)

    def _audio_buffer_from_raw(self, raw: np.ndarray) -> AudioBuffer:
        """Validate PortAudio data and convert it to an :class:`AudioBuffer."""
        if raw is None or raw.size == 0:
            raise VoiceRecordingError("录音为空：未捕获到任何帧")

        arr = np.asarray(raw)
        if arr.ndim == 3 or arr.ndim > 2:
            raise VoiceRecordingError(f"录音数据维度异常: ndim={arr.ndim}")
        if arr.size == 0:
            raise VoiceRecordingError("录音为空：未捕获到任何帧")
        if self._channels == 1:
            if arr.ndim == 1:
                pass
            elif arr.ndim == 2 and arr.shape[1] == 1:
                arr = arr.reshape(-1)
            else:
                raise VoiceRecordingError(f"单声道录音形状异常: shape={arr.shape}")
        else:
            if arr.ndim != 2 or arr.shape[1] != self._channels:
                raise VoiceRecordingError(
                    f"多声道录音形状异常: shape={arr.shape}, expected last dim == {self._channels}"
                )
            arr = arr.T
        if np.issubdtype(arr.dtype, np.integer):
            if not np.issubdtype(arr.dtype, np.signedinteger):
                raise VoiceRecordingError(f"录音 dtype 不被支持（无符号整数 PCM）: {arr.dtype}")
            info = np.iinfo(arr.dtype)
            scale = float(max(abs(info.min), abs(info.max)))
            arr = arr.astype(np.float32) / scale
        elif np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.float32, copy=False)
        else:
            raise VoiceRecordingError(f"录音 dtype 不被支持: {arr.dtype}")
        if not np.all(np.isfinite(arr)):
            raise VoiceRecordingError("录音包含 NaN / Inf，无法继续")
        if not arr.flags["C_CONTIGUOUS"]:
            arr = np.ascontiguousarray(arr)
        frames = arr.shape[1] if arr.ndim == 2 else arr.shape[0]
        logger.debug(
            "recorded %d frames @ %d Hz, channels=%d",
            frames,
            self._sample_rate,
            self._channels,
        )
        return AudioBuffer(samples=arr, sample_rate=self._sample_rate, channels=self._channels)
