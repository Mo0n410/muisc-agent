"""MiniMax China streaming text-to-speech adapter."""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Iterator
from typing import Any, Protocol, runtime_checkable

import httpx

from app.voice.errors import VoiceTTSFailure

logger = logging.getLogger(__name__)


@runtime_checkable
class StreamingSpeechSynthesizer(Protocol):
    """Streaming PCM interface used by the voice CLI."""

    is_streaming: bool
    sample_rate: int

    def stream_pcm(self, text: str) -> Iterator[bytes]:
        """Yield mono signed-16-bit little-endian PCM chunks."""
        ...


class MiniMaxStreamingTTSSynthesizer:
    """MiniMax China T2A v2 adapter using low-latency PCM streaming.

    The `/v1/t2a_v2` endpoint streams JSON/SSE events. Audio data is a
    hexadecimal PCM string in ``data.audio`` (or ``audio`` for compatible
    endpoint variants). The adapter intentionally has no local-model fallback.
    """

    is_streaming = True

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        voice_id: str,
        sample_rate: int,
        base_url: str = "https://api.minimaxi.com",
        connect_timeout_seconds: float = 5.0,
        first_audio_timeout_seconds: float = 12.0,
        read_timeout_seconds: float = 20.0,
        client: httpx.Client | None = None,
    ) -> None:
        self._api_key = api_key.strip()
        self._model = model.strip()
        self._voice_id = voice_id.strip()
        self.sample_rate = int(sample_rate)
        self._url = f"{base_url.rstrip('/')}/v1/t2a_v2"
        self._connect_timeout_seconds = float(connect_timeout_seconds)
        self._first_audio_timeout_seconds = float(first_audio_timeout_seconds)
        self._read_timeout_seconds = float(read_timeout_seconds)
        self._client = client
        self._response_lock = threading.Lock()
        self._active_response: httpx.Response | None = None

    def cancel_current_stream(self) -> None:
        """Best-effort cross-thread cancellation for continuous-mode barge-in."""
        with self._response_lock:
            response = self._active_response
        if response is not None:
            response.close()

    def _validate_config(self) -> None:
        if not self._api_key:
            raise VoiceTTSFailure("未配置 MINIMAX_API_KEY")
        if not self._model:
            raise VoiceTTSFailure("未配置 MINIMAX_TTS_MODEL")
        if not self._voice_id:
            raise VoiceTTSFailure("未配置 MINIMAX_TTS_VOICE_ID")
        if self.sample_rate <= 0:
            raise VoiceTTSFailure("MiniMax TTS 采样率无效")

    def _payload(self, text: str) -> dict[str, Any]:
        return {
            "model": self._model,
            "text": text,
            "stream": True,
            "voice_setting": {"voice_id": self._voice_id},
            "audio_setting": {
                "sample_rate": self.sample_rate,
                "format": "pcm",
                "channel": 1,
            },
        }

    @staticmethod
    def _audio_from_event(event: dict[str, Any]) -> bytes | None:
        base_response = event.get("base_resp")
        if isinstance(base_response, dict):
            status_code = base_response.get("status_code")
            if status_code not in (None, 0):
                message = base_response.get("status_msg") or "MiniMax TTS 服务端错误"
                raise VoiceTTSFailure(f"MiniMax TTS 失败（{status_code}）：{message}")

        data = event.get("data")
        encoded = data.get("audio") if isinstance(data, dict) else event.get("audio")
        # MiniMax may emit progress/completion events with an omitted or empty
        # audio field. They carry no samples and must not abort the stream.
        if encoded is None or encoded == "":
            return None
        if not isinstance(encoded, str):
            raise VoiceTTSFailure("MiniMax TTS 返回了无效音频分片")
        try:
            audio = bytes.fromhex(encoded)
        except ValueError as exc:
            raise VoiceTTSFailure(f"MiniMax TTS 音频分片无法解码: {exc}") from exc
        if not audio:
            raise VoiceTTSFailure("MiniMax TTS PCM 分片无效")
        return audio

    @staticmethod
    def _event_status(event: dict[str, Any]) -> int | None:
        """Return MiniMax's stream status when a compatible value is present."""
        data = event.get("data")
        status = data.get("status") if isinstance(data, dict) else None
        if isinstance(status, int):
            return status
        if isinstance(status, str) and status.isdigit():
            return int(status)
        return None

    @staticmethod
    def _json_events(lines: Iterator[str]) -> Iterator[dict[str, Any]]:
        for line in lines:
            line = line.strip()
            if not line or line.startswith(("event:", "id:", "retry:")):
                continue
            if line.startswith("data:"):
                line = line[5:].strip()
            if line == "[DONE]":
                return
            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                raise VoiceTTSFailure("MiniMax TTS 返回了无效流分片") from exc
            if not isinstance(event, dict):
                raise VoiceTTSFailure("MiniMax TTS 返回了无效流事件")
            yield event

    def stream_pcm(self, text: str) -> Iterator[bytes]:
        text = (text or "").strip()
        if not text:
            raise VoiceTTSFailure("TTS 输入文本为空")
        self._validate_config()
        timeout = httpx.Timeout(
            connect=self._connect_timeout_seconds,
            # httpx applies the read timeout while waiting for each response
            # chunk. Keeping it no larger than the first-audio target makes
            # the configured first-audio budget effective instead of merely
            # detecting a late chunk after it finally arrives.
            read=min(self._first_audio_timeout_seconds, self._read_timeout_seconds),
            write=self._connect_timeout_seconds,
            pool=self._connect_timeout_seconds,
        )
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream, application/json",
        }
        client = self._client or httpx.Client(timeout=timeout)
        close_client = self._client is None
        started = time.perf_counter()
        yielded_audio = False
        try:
            with client.stream("POST", self._url, headers=headers, json=self._payload(text)) as response:
                with self._response_lock:
                    self._active_response = response
                if response.status_code >= 400:
                    raise VoiceTTSFailure(f"MiniMax TTS 请求失败（HTTP {response.status_code}）")
                for event in self._json_events(response.iter_lines()):
                    audio = self._audio_from_event(event)
                    if audio is None:
                        continue
                    # MiniMax's terminal status=2 event repeats the complete
                    # PCM assembled from earlier status=1 chunks. Streaming
                    # those chunks already plays the reply, so yielding the
                    # terminal aggregate would make every reply speak twice.
                    # Keep it when it is the only audio event for compatibility
                    # with a non-incremental provider response.
                    if yielded_audio and self._event_status(event) == 2:
                        continue
                    if not yielded_audio:
                        elapsed = time.perf_counter() - started
                        if elapsed > self._first_audio_timeout_seconds:
                            raise VoiceTTSFailure("MiniMax TTS 首个音频分片超时")
                        logger.info("MiniMax TTS first audio received in %.3fs", elapsed)
                        yielded_audio = True
                    yield audio
        except VoiceTTSFailure:
            raise
        except httpx.TimeoutException as exc:
            raise VoiceTTSFailure(f"MiniMax TTS 网络超时: {exc}") from exc
        except httpx.HTTPError as exc:
            raise VoiceTTSFailure(f"MiniMax TTS 网络请求失败: {exc}") from exc
        except Exception as exc:  # noqa: BLE001
            raise VoiceTTSFailure(f"MiniMax TTS 流式请求失败: {exc}") from exc
        finally:
            with self._response_lock:
                self._active_response = None
            if close_client:
                client.close()
        if not yielded_audio:
            raise VoiceTTSFailure("MiniMax TTS 未返回可播放音频")
