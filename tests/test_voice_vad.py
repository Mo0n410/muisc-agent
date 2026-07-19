"""Tests for app.voice.vad — FunASR is mocked; no real model is loaded."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from app.voice.errors import VoiceDependencyError, VoiceVADFailure
from app.voice.models import SpeechSegment
from app.voice.vad import FunASRVAD, _parse_vad_result


def test_empty_result_returns_empty_list() -> None:
    assert _parse_vad_result([]) == []
    assert _parse_vad_result(None) == []
    assert _parse_vad_result([{}]) == []
    assert _parse_vad_result([{"value": "not a list"}]) == []


def test_parses_typical_funasr_payload() -> None:
    payload = [{"value": [[100, 500], [1200, 2300], [4000, 4100]]}]
    segs = _parse_vad_result(payload)
    assert segs == [
        SpeechSegment(start_ms=100, end_ms=500),
        SpeechSegment(start_ms=1200, end_ms=2300),
        SpeechSegment(start_ms=4000, end_ms=4100),
    ]


def test_skips_invalid_segment_rows() -> None:
    payload = [{"value": [[10, 20], [50, 30], [1, 2], "bad", None, [10.0, 20.0]]}]
    segs = _parse_vad_result(payload)
    # Valid: (10, 20), (1, 2), (10.0, 20.0). Dropped: (50, 30) [end<=start],
    # "bad" [not list], None [not list]. The two 10.0 entries share
    # start=10 so the sort is stable and the result begins at 1.
    assert [s.start_ms for s in segs] == [1, 10, 10]


# -------------------------------------------------------- strict timestamp rules


def test_out_of_order_segments_are_sorted_ascending() -> None:
    payload = [{"value": [[9000, 9500], [100, 500], [3000, 3500], [2000, 2500]]}]
    segs = _parse_vad_result(payload)
    assert [s.start_ms for s in segs] == [100, 2000, 3000, 9000]
    assert [s.end_ms for s in segs] == [500, 2500, 3500, 9500]


def test_numpy_integers_are_accepted() -> None:
    import numpy as np

    payload = [{"value": [[np.int32(100), np.int64(200)], [np.int16(300), np.int32(400)]]}]
    segs = _parse_vad_result(payload)
    assert segs == [
        SpeechSegment(start_ms=100, end_ms=200),
        SpeechSegment(start_ms=300, end_ms=400),
    ]


def test_finite_float_integers_are_accepted() -> None:
    payload = [{"value": [[10.0, 20.0], [0.0, 5.0]]}]
    segs = _parse_vad_result(payload)
    # Result is sorted ascending by start_ms.
    assert segs == [
        SpeechSegment(start_ms=0, end_ms=5),
        SpeechSegment(start_ms=10, end_ms=20),
    ]


@pytest.mark.parametrize(
    "bad_value",
    [10.5, 10.9, -3.7, float("nan"), float("inf"), float("-inf"),
     "100", "10.5", True, False, None],
)
def test_non_integer_timestamps_are_dropped(bad_value: object) -> None:
    payload = [{"value": [[bad_value, 100], [50, bad_value], [100, 200]]}]
    segs = _parse_vad_result(payload)
    # Only the well-formed row survives; it is at its original index in
    # the output so we sort by start_ms to find it.
    assert segs == [SpeechSegment(start_ms=100, end_ms=200)]


def test_non_integer_does_not_silently_truncate() -> None:
    """Specifically guard against the old ``int(value)`` behaviour that
    truncated 10.9 to 10.
    """
    payload = [{"value": [[10.9, 20.0]]}]
    segs = _parse_vad_result(payload)
    assert segs == []


def test_negative_or_inverted_segments_are_dropped() -> None:
    payload = [{"value": [[-10, 20], [50, 30], [100, 200]]}]
    segs = _parse_vad_result(payload)
    assert segs == [SpeechSegment(start_ms=100, end_ms=200)]


# ------------------------------------------------------- load / lifecycle


def test_detect_loads_model_only_once(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_module = MagicMock()
    auto_model_instance = MagicMock()
    auto_model_instance.generate.return_value = [{"value": [[0, 1000]]}]
    fake_module.AutoModel.return_value = auto_model_instance
    monkeypatch.setitem(sys.modules, "funasr", fake_module)

    vad = FunASRVAD(model_name="fsmn-vad", device="cpu")
    wav_path = Path("/tmp/fake.wav")

    first = vad.detect(wav_path)
    second = vad.detect(wav_path)

    assert fake_module.AutoModel.call_count == 1
    assert auto_model_instance.generate.call_count == 2
    assert first == [SpeechSegment(start_ms=0, end_ms=1000)]
    assert second == first


def test_detect_wraps_funasr_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_module = MagicMock()
    fake_module.AutoModel.return_value.generate.side_effect = RuntimeError("boom")
    monkeypatch.setitem(sys.modules, "funasr", fake_module)

    vad = FunASRVAD()
    with pytest.raises(VoiceVADFailure):
        vad.detect(Path("/tmp/fake.wav"))


def test_detect_requires_funasr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(sys.modules, "funasr", raising=False)
    real_import = __import__

    def _blocked(name, *args, **kwargs):
        if name == "funasr" or name.startswith("funasr."):
            raise ImportError("no funasr")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", _blocked)
    vad = FunASRVAD()
    with pytest.raises(VoiceDependencyError):
        vad.detect(Path("/tmp/fake.wav"))
