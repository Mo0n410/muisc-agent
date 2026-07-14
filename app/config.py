from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = Field(default="development")
    app_host: str = Field(default="127.0.0.1")
    app_port: int = Field(default=8000)

    database_path: str = Field(default="./data/music_assistant.db")

    llm_provider: str = Field(default="gemini")
    gemini_api_key: str = Field(default="")
    gemini_model: str = Field(default="")

    music_provider: str = Field(default="mock")
    music_api_base_url: str = Field(default="http://127.0.0.1:3000")
    music_api_timeout_seconds: float = Field(default=10.0)

    player_backend: str = Field(default="mpv")
    mpv_binary: str = Field(default="mpv")
    mpv_socket_dir: str = Field(default="/tmp")
    default_volume: int = Field(default=60, ge=0, le=100)

    max_context_messages: int = Field(default=12, ge=1)
    max_search_results: int = Field(default=10, ge=1)

    # ---- Phase 2 voice capture / VAD / ASR ---------------------------------
    voice_input_device: int | None = Field(default=None)
    voice_capture_sample_rate: int = Field(default=24000, gt=0)
    voice_asr_sample_rate: int = Field(default=16000, gt=0)
    voice_channels: int = Field(default=1, ge=1)
    # Push-to-talk is currently single-shot (VAD runs after capture), so a
    # shorter default directly reduces the wait before ASR begins. Longer
    # utterances can still opt in through VOICE_RECORD_SECONDS / --duration.
    voice_record_seconds: float = Field(default=2.0, gt=0, le=60)
    voice_vad_model: str = Field(default="fsmn-vad")
    voice_asr_model: str = Field(default="iic/SenseVoiceSmall")
    voice_asr_device: str = Field(default="cpu")
    voice_language: str = Field(default="zh")
    voice_vad_padding_ms: int = Field(default=200, ge=0, le=2000)
    # Phase 2 batch 8: sherpa-onnx MeloTTS 44.1kHz. ``voice_tts_model``
    # is the *directory* under the model cache (the loader combines
    # ``model.onnx``, ``tokens.txt`` and the rule FSTs). speaker_id
    # is the MeloTTS speaker index (0 = mixed zh+en default).
    voice_tts_model: str = Field(default="vits-melo-tts-zh_en")
    voice_tts_speaker_id: int = Field(default=0, ge=0, le=10)
    voice_tts_speed: float = Field(default=1.0, gt=0.0, le=3.0)
    voice_ducking_volume: int = Field(default=20, ge=0, le=100)
    # Pause after VoiceAudioPlayer.play_wav returns so a Bluetooth
    # audio device has time to reset its internal sample-rate /
    # routing state before MPV resumes at the original volume. The
    # delay is taken inside the ``finally`` block so it always
    # executes, even if the TTS or playback step raised.
    voice_bluetooth_restore_delay: float = Field(default=0.3, ge=0.0, le=5.0)

    def database_absolute_path(self) -> Path:
        path = Path(self.database_path)
        if not path.is_absolute():
            path = path.resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        return path


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def reset_settings_cache() -> None:
    global _settings
    _settings = None
