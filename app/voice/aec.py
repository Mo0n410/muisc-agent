"""Small, explicit adapter around the optional WebRTC AEC binding.

The binding only accepts signed-16-bit, fixed 10 ms PCM frames.  Keeping that
contract here prevents a caller from silently feeding a resampled or partial
render frame into the echo canceller and then treating its result as reliable
microphone audio.
"""

from __future__ import annotations

from typing import Any

from app.voice.errors import VoiceAECFailure, VoiceDependencyError

_SUPPORTED_SAMPLE_RATES = frozenset({8000, 16000, 32000, 48000})


class WebRTCAecProcessor:
    """Process aligned microphone and speaker-reference PCM frames."""

    def __init__(
        self,
        *,
        sample_rate: int,
        microphone_channels: int = 1,
        reference_channels: int = 2,
        delay_ms: int = 50,
        processor_factory: Any | None = None,
    ) -> None:
        if sample_rate not in _SUPPORTED_SAMPLE_RATES:
            raise ValueError(
                "WebRTC AEC only supports 8000, 16000, 32000, or 48000 Hz"
            )
        if microphone_channels != 1:
            raise ValueError("WebRTC AEC microphone input must be mono")
        if reference_channels not in {1, 2}:
            raise ValueError("WebRTC AEC reference must have one or two channels")
        if not 0 <= delay_ms <= 500:
            raise ValueError("WebRTC AEC delay_ms must be in [0, 500]")

        if processor_factory is None:
            try:
                from aec_audio_processing import AudioProcessor
            except Exception as exc:  # noqa: BLE001
                raise VoiceDependencyError(
                    "缺少 AEC 依赖，请执行 pip install -e '.[dev,voice]'"
                ) from exc
            processor_factory = AudioProcessor

        self.sample_rate = int(sample_rate)
        self.microphone_channels = int(microphone_channels)
        self.reference_channels = int(reference_channels)
        self.delay_ms = int(delay_ms)
        self._processor_factory = processor_factory
        self._processor = self._new_processor()

    @property
    def frame_samples(self) -> int:
        return self.sample_rate // 100

    @property
    def microphone_frame_bytes(self) -> int:
        return self.frame_samples * self.microphone_channels * 2

    @property
    def reference_frame_bytes(self) -> int:
        return self.frame_samples * self.reference_channels * 2

    def reset(self) -> None:
        """Discard adaptive state after device/routing changes."""
        self._processor = self._new_processor()

    def process(self, microphone: bytes, reference: bytes) -> bytes:
        """Return one AEC/NS/AGC-processed 10 ms microphone frame."""
        self._validate_frame(microphone, self.microphone_frame_bytes, "麦克风")
        self._validate_frame(reference, self.reference_frame_bytes, "扬声器参考")
        try:
            self._processor.process_reverse_stream(reference)
            result = self._processor.process_stream(microphone)
        except Exception as exc:  # noqa: BLE001
            raise VoiceAECFailure(f"AEC 处理失败：{exc}") from exc
        if not isinstance(result, bytes) or len(result) != self.microphone_frame_bytes:
            raise VoiceAECFailure("AEC 返回了无效的麦克风帧")
        return result

    def _new_processor(self) -> Any:
        try:
            processor = self._processor_factory(
                True,  # AEC
                True,  # NS
                2,     # high NS, with WebRTC's documented range 0..3
                True,  # digital AGC
                1,
                False, # local endpointing remains authoritative
            )
            processor.set_stream_format(self.sample_rate, self.microphone_channels)
            processor.set_reverse_stream_format(self.sample_rate, self.reference_channels)
            processor.set_stream_delay(self.delay_ms)
            return processor
        except Exception as exc:  # noqa: BLE001
            raise VoiceAECFailure(f"AEC 初始化失败：{exc}") from exc

    @staticmethod
    def _validate_frame(frame: bytes, expected: int, label: str) -> None:
        if not isinstance(frame, bytes) or len(frame) != expected:
            raise VoiceAECFailure(f"{label}必须是 {expected} 字节的 10ms int16 PCM 帧")
