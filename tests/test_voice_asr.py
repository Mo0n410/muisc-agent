"""Tests for app.voice.asr — FunASR is mocked; no real model loaded."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from app.voice.asr import SenseVoiceRecognizer, _extract_raw_text
from app.voice.errors import VoiceASRFailure, VoiceDependencyError

# --------------------------------------------------------- _extract_raw_text


@pytest.mark.parametrize(
    "value,expected",
    [
        ("hello", "hello"),
        ({"text": "你好"}, "你好"),
        (["transcript"], "transcript"),
        ([{"text": "你好"}], "你好"),
        ([["transcript"]], "transcript"),
    ],
)
def test_extract_raw_text_known_shapes(value: object, expected: str) -> None:
    assert _extract_raw_text(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        None,
        [],
        (),
        {"error": "no transcript"},
        {"text": 123},
        {"text": None},
        object(),
        123,
        3.14,
        [123],
        [3.14],
        [{"text": 123}],
        [[123]],
        [{}, {"text": "x"}],   # empty dict in slot 0 must NOT count
    ],
)
def test_extract_raw_text_rejects_unknown_shapes(value: object) -> None:
    """Unknown / malformed shapes must NOT be silently coerced into a
    transcript string.
    """
    assert _extract_raw_text(value) == ""


def test_transcribe_postprocesses(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_funasr = MagicMock()
    instance = MagicMock()
    instance.generate.return_value = ["<|zh|><|HAPPY|>你好世界<|/HAPPY|>"]
    fake_funasr.AutoModel.return_value = instance

    postprocess_fn = MagicMock(return_value="你好世界")
    fake_pp_module = MagicMock(rich_transcription_postprocess=postprocess_fn)
    fake_utils = MagicMock(postprocess_utils=fake_pp_module)
    fake_funasr.utils = fake_utils

    monkeypatch.setitem(sys.modules, "funasr", fake_funasr)
    monkeypatch.setitem(sys.modules, "funasr.utils", fake_utils)
    monkeypatch.setitem(sys.modules, "funasr.utils.postprocess_utils", fake_pp_module)

    recognizer = SenseVoiceRecognizer(model_name="iic/SenseVoiceSmall")
    result = recognizer.transcribe(Path("/tmp/fake.wav"))

    assert result.text == "你好世界"
    assert "你好世界" in result.raw_text
    assert result.inference_seconds >= 0
    postprocess_fn.assert_called_once()
    instance.generate.assert_called_once()


def test_transcribe_empty_result_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_funasr = MagicMock()
    fake_funasr.AutoModel.return_value.generate.return_value = [""]
    fake_pp_module = MagicMock(rich_transcription_postprocess=lambda x: "")
    fake_utils = MagicMock(postprocess_utils=fake_pp_module)
    fake_funasr.utils = fake_utils

    monkeypatch.setitem(sys.modules, "funasr", fake_funasr)
    monkeypatch.setitem(sys.modules, "funasr.utils", fake_utils)
    monkeypatch.setitem(sys.modules, "funasr.utils.postprocess_utils", fake_pp_module)

    recognizer = SenseVoiceRecognizer()
    with pytest.raises(VoiceASRFailure):
        recognizer.transcribe(Path("/tmp/fake.wav"))


def test_transcribe_loads_model_only_once(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_funasr = MagicMock()
    instance = MagicMock()
    instance.generate.return_value = ["plain"]
    fake_funasr.AutoModel.return_value = instance
    fake_pp_module = MagicMock(rich_transcription_postprocess=lambda x: x.strip())
    fake_utils = MagicMock(postprocess_utils=fake_pp_module)
    fake_funasr.utils = fake_utils

    monkeypatch.setitem(sys.modules, "funasr", fake_funasr)
    monkeypatch.setitem(sys.modules, "funasr.utils", fake_utils)
    monkeypatch.setitem(sys.modules, "funasr.utils.postprocess_utils", fake_pp_module)

    recognizer = SenseVoiceRecognizer()
    recognizer.transcribe(Path("/tmp/fake.wav"))
    recognizer.transcribe(Path("/tmp/fake2.wav"))
    assert fake_funasr.AutoModel.call_count == 1
    assert instance.generate.call_count == 2


def test_transcribe_wraps_runtime_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_funasr = MagicMock()
    fake_funasr.AutoModel.return_value.generate.side_effect = RuntimeError("boom")
    fake_pp_module = MagicMock(rich_transcription_postprocess=lambda x: x)
    fake_utils = MagicMock(postprocess_utils=fake_pp_module)
    fake_funasr.utils = fake_utils

    monkeypatch.setitem(sys.modules, "funasr", fake_funasr)
    monkeypatch.setitem(sys.modules, "funasr.utils", fake_utils)
    monkeypatch.setitem(sys.modules, "funasr.utils.postprocess_utils", fake_pp_module)

    recognizer = SenseVoiceRecognizer()
    with pytest.raises(VoiceASRFailure):
        recognizer.transcribe(Path("/tmp/fake.wav"))


def test_transcribe_postprocess_failure_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """If ``rich_transcription_postprocess`` raises, we must surface
    that as ``VoiceASRFailure`` rather than silently returning the
    raw tagged text to the user.
    """
    fake_funasr = MagicMock()
    instance = MagicMock()
    instance.generate.return_value = ["<|zh|><|NEUTRAL|>播放周杰伦的晴天。"]
    fake_funasr.AutoModel.return_value = instance

    postprocess_fn = MagicMock(side_effect=RuntimeError("postprocess boom"))
    fake_pp_module = MagicMock(rich_transcription_postprocess=postprocess_fn)
    fake_utils = MagicMock(postprocess_utils=fake_pp_module)
    fake_funasr.utils = fake_utils

    monkeypatch.setitem(sys.modules, "funasr", fake_funasr)
    monkeypatch.setitem(sys.modules, "funasr.utils", fake_utils)
    monkeypatch.setitem(sys.modules, "funasr.utils.postprocess_utils", fake_pp_module)

    recognizer = SenseVoiceRecognizer()
    with pytest.raises(VoiceASRFailure) as exc_info:
        recognizer.transcribe(Path("/tmp/fake.wav"))
    assert "postprocess boom" in str(exc_info.value)
    # The raw text — with SenseVoice tags — must NOT leak out as
    # the user-visible reply. The exception message must not contain
    # the transcript either.
    assert "<|" not in str(exc_info.value)
    assert "播放周杰伦的晴天" not in str(exc_info.value)


def test_transcribe_requires_funasr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(sys.modules, "funasr", raising=False)
    monkeypatch.delitem(sys.modules, "funasr.utils", raising=False)
    real_import = __import__

    def _blocked(name, *args, **kwargs):
        if name == "funasr" or name.startswith("funasr."):
            raise ImportError("no funasr")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", _blocked)
    recognizer = SenseVoiceRecognizer()
    with pytest.raises(VoiceDependencyError):
        recognizer.transcribe(Path("/tmp/fake.wav"))
