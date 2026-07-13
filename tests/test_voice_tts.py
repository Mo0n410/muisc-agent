"""Tests for app.voice.tts — SherpaOnnxTTSSynthesizer (sherpa-onnx
MeloTTS 44.1 kHz).

All tests use mocks; no real model is loaded or downloaded.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from app.voice.errors import VoiceTTSFailure
from app.voice.tts import SherpaOnnxTTSSynthesizer, _coerce_to_numpy


class _FakeAudio:
    def __init__(self, samples, sample_rate):
        self.samples = samples
        self.sample_rate = sample_rate


def _make_fake_tts(samples=None, sample_rate=44100) -> MagicMock:
    if samples is None:
        samples = np.ones(4410, dtype=np.float32) * 0.4
    tts = MagicMock()
    tts.sample_rate = sample_rate
    tts.generate.return_value = _FakeAudio(samples, sample_rate)
    return tts


def _patch_sherpa(monkeypatch, fake_tts):
    import sys
    fake_module = MagicMock()
    fake_module.OfflineTts = MagicMock(return_value=fake_tts)
    # OfflineTtsModelConfig with a .vits sub-config
    fake_mc = MagicMock()
    fake_mc.vits = MagicMock()
    fake_module.OfflineTtsModelConfig = MagicMock(return_value=fake_mc)
    fake_module.OfflineTtsConfig = MagicMock()
    monkeypatch.setitem(sys.modules, "sherpa_onnx", fake_module)
    return fake_module, fake_mc


def _write_model_dir(tmp_path: Path) -> Path:
    model_dir = tmp_path / "vits-melo-tts-zh_en"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "tokens.txt").write_text("a\n", encoding="utf-8")
    (model_dir / "model.onnx").write_bytes(b"\x08\x00")  # minimal
    (model_dir / "lexicon.txt").write_text("a a\n", encoding="utf-8")
    return model_dir


# ---------------------------------------------------------------- _coerce


def test_coerce_numpy_1d() -> None:
    arr = _coerce_to_numpy(np.array([0.1, 0.2], dtype=np.float32))
    assert arr.dtype == np.float32
    assert arr.shape == (2,)


def test_coerce_numpy_2d_takes_first_channel() -> None:
    arr = _coerce_to_numpy(
        np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32)
    )
    assert arr.shape == (2,)
    assert arr[0] == pytest.approx(0.1)


def test_coerce_list_of_arrays() -> None:
    arr = _coerce_to_numpy([np.array([0.5, 0.6], dtype=np.float32)])
    assert arr.shape == (2,)


def test_coerce_returns_contiguous_float32() -> None:
    arr = _coerce_to_numpy(np.zeros(8, dtype=np.float32))
    assert arr.flags["C_CONTIGUOUS"]
    assert arr.dtype == np.float32


def test_coerce_normalizes_integer_pcm_samples() -> None:
    arr = _coerce_to_numpy(np.array([-32768, 0, 32767], dtype=np.int16))
    assert arr.dtype == np.float32
    assert arr[0] == pytest.approx(-1.0)
    assert arr[2] == pytest.approx(32767 / 32768)


# ---------------------------------------------------------------- lazy load


def test_model_is_lazy_loaded(tmp_path):
    synth = SherpaOnnxTTSSynthesizer(model_name=str(tmp_path))
    assert synth._tts is None  # noqa: SLF001
    assert synth._sample_rate == 0


def test_melo_config_uses_lexicon_and_dict_dir(
    monkeypatch, tmp_path
):
    fake_tts = _make_fake_tts()
    _fake_module, fake_mc = _patch_sherpa(monkeypatch, fake_tts)
    model_dir = _write_model_dir(tmp_path)
    (model_dir / "dict").mkdir()
    synth = SherpaOnnxTTSSynthesizer(model_name=str(model_dir))

    synth.synthesize("你好", tmp_path / "reply.wav")

    assert fake_mc.vits.data_dir == ""
    assert fake_mc.vits.lexicon == str(model_dir / "lexicon.txt")
    assert fake_mc.vits.dict_dir == str(model_dir / "dict")


def test_model_loaded_once(monkeypatch, tmp_path):
    fake_tts = _make_fake_tts()
    _patch_sherpa(monkeypatch, fake_tts)
    model_dir = _write_model_dir(tmp_path)
    synth = SherpaOnnxTTSSynthesizer(model_name=str(model_dir))
    out = tmp_path / "a.wav"
    synth.synthesize("你好", out)
    synth.synthesize("世界", out)
    assert fake_tts.generate.call_count == 2
    import sys
    fake_module = sys.modules["sherpa_onnx"]
    assert fake_module.OfflineTts.call_count == 1


# ---------------------------------------------------------------- synthesize


def test_synthesize_writes_wav_44k(monkeypatch, tmp_path):
    fake_tts = _make_fake_tts(sample_rate=44100)
    _patch_sherpa(monkeypatch, fake_tts)
    model_dir = _write_model_dir(tmp_path)
    synth = SherpaOnnxTTSSynthesizer(model_name=str(model_dir))
    out = tmp_path / "reply.wav"
    elapsed = synth.synthesize("你好世界", out)
    assert elapsed >= 0.0
    assert synth.sample_rate == 44100
    assert out.exists()
    import wave
    with wave.open(str(out), "rb") as f:
        assert f.getframerate() == 44100
        assert f.getsampwidth() == 2
        assert f.getnchannels() == 1
        assert f.getnframes() > 0


def test_synthesize_empty_text_raises(tmp_path):
    synth = SherpaOnnxTTSSynthesizer(model_name=str(tmp_path))
    with pytest.raises(VoiceTTSFailure):
        synth.synthesize("", tmp_path / "x.wav")


def test_synthesize_model_error_wrapped(monkeypatch, tmp_path):
    fake_tts = _make_fake_tts()
    fake_tts.generate.side_effect = RuntimeError("boom")
    _patch_sherpa(monkeypatch, fake_tts)
    model_dir = _write_model_dir(tmp_path)
    synth = SherpaOnnxTTSSynthesizer(model_name=str(model_dir))
    with pytest.raises(VoiceTTSFailure) as exc:
        synth.synthesize("你好", tmp_path / "x.wav")
    assert "boom" in str(exc.value) or "推理" in str(exc.value)


def test_synthesize_load_failure_wrapped(monkeypatch, tmp_path):
    import sys
    fake_module = MagicMock()
    fake_module.OfflineTts = MagicMock(side_effect=RuntimeError("model not found"))
    fake_mc = MagicMock()
    fake_mc.vits = MagicMock()
    fake_module.OfflineTtsModelConfig = MagicMock(return_value=fake_mc)
    fake_module.OfflineTtsConfig = MagicMock()
    monkeypatch.setitem(sys.modules, "sherpa_onnx", fake_module)
    model_dir = _write_model_dir(tmp_path)
    synth = SherpaOnnxTTSSynthesizer(model_name=str(model_dir))
    with pytest.raises(VoiceTTSFailure) as exc:
        synth.synthesize("你好", tmp_path / "x.wav")
    assert "model not found" in str(exc.value) or "加载" in str(exc.value)


def test_synthesize_nan_inf_raises(monkeypatch, tmp_path):
    bad = np.array([0.0, np.nan, 0.0], dtype=np.float32)
    fake_tts = _make_fake_tts(samples=bad)
    _patch_sherpa(monkeypatch, fake_tts)
    model_dir = _write_model_dir(tmp_path)
    synth = SherpaOnnxTTSSynthesizer(model_name=str(model_dir))
    with pytest.raises(VoiceTTSFailure):
        synth.synthesize("hi", tmp_path / "x.wav")
