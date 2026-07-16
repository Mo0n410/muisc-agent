"""Tests for MiniMax streaming TTS protocol handling."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import httpx
import pytest

from app.voice.errors import VoiceTTSFailure
from app.voice.tts import MiniMaxStreamingTTSSynthesizer


def _synth(transport: httpx.BaseTransport | None = None, **overrides):
    kwargs = {
        "api_key": "secret",
        "model": "speech-2.6-turbo",
        "voice_id": "voice-id",
        "sample_rate": 32000,
        "client": httpx.Client(transport=transport) if transport else None,
    }
    kwargs.update(overrides)
    return MiniMaxStreamingTTSSynthesizer(**kwargs)


def test_cancel_current_stream_closes_active_http_response() -> None:
    response = MagicMock()
    synthesizer = _synth()
    synthesizer._active_response = response

    synthesizer.cancel_current_stream()

    response.close.assert_called_once_with()


def test_stream_pcm_posts_expected_minimax_payload() -> None:
    audio = b"\x00\x00\x01\x00".hex()
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["Authorization"]
        seen["payload"] = json.loads(request.content)
        return httpx.Response(200, text=f'data: {{"data": {{"audio": "{audio}"}}}}\n\n')

    assert list(_synth(httpx.MockTransport(handler)).stream_pcm("你好")) == [b"\x00\x00\x01\x00"]
    assert seen["url"] == "https://api.minimaxi.com/v1/t2a_v2"
    assert seen["auth"] == "Bearer secret"
    assert seen["payload"] == {
        "model": "speech-2.6-turbo",
        "text": "你好",
        "stream": True,
        "voice_setting": {"voice_id": "voice-id"},
        "audio_setting": {"sample_rate": 32000, "format": "pcm", "channel": 1},
    }


def test_stream_pcm_accepts_multiple_sse_audio_events() -> None:
    first = b"\x00\x00".hex()
    second = b"\x01\x00".hex()

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text=(
                'event: message\n'
                f'data: {{"data": {{"audio": "{first}"}}}}\n\n'
                f'data: {{"data": {{"audio": "{second}"}}}}\n\n'
                'data: [DONE]\n\n'
            ),
        )

    assert list(_synth(httpx.MockTransport(handler)).stream_pcm("hello")) == [
        b"\x00\x00",
        b"\x01\x00",
    ]


def test_stream_pcm_skips_terminal_aggregate_after_streamed_audio() -> None:
    first = b"\x00\x00".hex()
    second = b"\x01\x00".hex()
    aggregate = b"\x00\x00\x01\x00".hex()

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text=(
                f'data: {{"data": {{"status": 1, "audio": "{first}"}}}}\n\n'
                f'data: {{"data": {{"status": "1", "audio": "{second}"}}}}\n\n'
                f'data: {{"data": {{"status": 2, "audio": "{aggregate}"}}}}\n\n'
                'data: [DONE]\n\n'
            ),
        )

    assert list(_synth(httpx.MockTransport(handler)).stream_pcm("hello")) == [
        b"\x00\x00",
        b"\x01\x00",
    ]


def test_stream_pcm_keeps_terminal_audio_when_it_is_the_only_audio() -> None:
    audio = b"\x00\x00".hex()

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text=f'data: {{"data": {{"status": 2, "audio": "{audio}"}}}}\n\n',
        )

    assert list(_synth(httpx.MockTransport(handler)).stream_pcm("hello")) == [b"\x00\x00"]


def test_stream_pcm_skips_empty_audio_control_events() -> None:
    audio = b"\x00\x00".hex()

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text=(
                'data: {"data": {"audio": ""}}\n\n'
                f'data: {{"data": {{"audio": "{audio}"}}}}\n\n'
                'data: [DONE]\n\n'
            ),
        )

    assert list(_synth(httpx.MockTransport(handler)).stream_pcm("hello")) == [b"\x00\x00"]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [({"api_key": ""}, "MINIMAX_API_KEY"), ({"voice_id": ""}, "VOICE_ID")],
)
def test_stream_pcm_validates_credentials_before_request(kwargs, message) -> None:
    with pytest.raises(VoiceTTSFailure, match=message):
        next(_synth(**kwargs).stream_pcm("你好"))


def test_stream_pcm_surfaces_service_error_without_audio() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text='data: {"base_resp": {"status_code": 1004, "status_msg": "denied"}}\n\n',
        )

    with pytest.raises(VoiceTTSFailure, match="1004"):
        list(_synth(httpx.MockTransport(handler)).stream_pcm("你好"))


@pytest.mark.parametrize(
    "body",
    ["data: not-json\n\n", 'data: {"data": {"audio": "not-hex"}}\n\n'],
)
def test_stream_pcm_rejects_invalid_response_parts(body) -> None:
    transport = httpx.MockTransport(lambda _: httpx.Response(200, text=body))
    with pytest.raises(VoiceTTSFailure):
        list(_synth(transport).stream_pcm("你好"))


def test_stream_pcm_rejects_empty_stream() -> None:
    transport = httpx.MockTransport(lambda _: httpx.Response(200, text="data: [DONE]\n\n"))
    with pytest.raises(VoiceTTSFailure, match="未返回"):
        list(_synth(transport).stream_pcm("你好"))
