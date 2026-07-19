from __future__ import annotations

from pathlib import Path

from pydantic import Field, field_validator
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
    # PortAudio accepts either a stable device name or a transient device
    # index. Prefer a name in .env because indices may change after reconnects.
    voice_input_device: int | str | None = Field(default=None)
    voice_output_device: int | str | None = Field(default=None)
    voice_capture_sample_rate: int = Field(default=24000, gt=0)
    voice_asr_sample_rate: int = Field(default=16000, gt=0)
    voice_channels: int = Field(default=1, ge=1)
    # Push-to-talk capture uses local endpoint detection: recording begins
    # immediately, waits for speech, and ends after a short trailing silence.
    # This is a safety cap rather than a fixed recording window.
    voice_record_seconds: float = Field(default=12.0, gt=0, le=60)
    # After Enter, wait only briefly for a deliberate near-mic utterance.
    # This avoids collecting a long room-noise lead-in in busy environments.
    voice_endpoint_start_timeout_seconds: float = Field(default=3.0, gt=0, le=60)
    voice_endpoint_silence_seconds: float = Field(default=1.0, gt=0, le=5)
    voice_endpoint_min_speech_seconds: float = Field(default=0.25, ge=0, le=5)
    voice_endpoint_start_speech_seconds: float = Field(default=0.15, gt=0, le=2)
    voice_endpoint_energy_threshold: float = Field(default=0.012, gt=0, le=1)
    voice_endpoint_noise_multiplier: float = Field(default=3.0, ge=1, le=20)
    voice_endpoint_chunk_ms: int = Field(default=50, ge=10, le=500)
    voice_endpoint_preroll_ms: int = Field(default=400, ge=0, le=1000)
    # ``--continuous`` is intentionally stricter than push-to-talk because
    # its microphone is open between turns. These near-field gates reduce
    # false starts from nearby conversations, TV audio, and short handling
    # noise without making ``--assistant`` less responsive.
    voice_continuous_endpoint_start_speech_seconds: float = Field(
        default=0.15, gt=0, le=2
    )
    voice_continuous_endpoint_min_speech_seconds: float = Field(
        default=0.15, ge=0, le=5
    )
    voice_continuous_endpoint_energy_threshold: float = Field(default=0.018, gt=0, le=1)
    voice_continuous_endpoint_noise_multiplier: float = Field(default=3.5, ge=1, le=20)
    voice_continuous_save_rejected_capture: bool = Field(default=False)
    # Barge-in uses WebRTC AEC, which consumes fixed 10 ms PCM frames.  Keep
    # the render and capture sides at a shared supported rate in continuous
    # speaker mode; VAD/ASR still use ``voice_asr_sample_rate`` downstream.
    voice_aec_sample_rate: int = Field(default=48000, gt=0)
    voice_aec_delay_ms: int = Field(default=50, ge=0, le=500)
    # Lightweight local preprocessing runs before endpointing, VAD and ASR.
    # It is intentionally configurable for calibration with saved recordings.
    voice_noise_suppression: bool = Field(default=True)
    voice_automatic_gain_control: bool = Field(default=True)
    voice_highpass_hz: float = Field(default=100.0, ge=0, le=1000)
    voice_agc_target_rms: float = Field(default=0.08, gt=0, le=1)
    voice_start_tone: bool = Field(default=True)
    # Keep each microphone utterance as a WAV for local inspection. This is
    # intentionally separate from temporary VAD/ASR files, which are removed
    # after each turn.
    voice_save_recordings: bool = Field(default=True)
    voice_save_processed_recordings: bool = Field(default=True)
    voice_recordings_dir: str = Field(default="./data/voice-recordings")
    voice_vad_model: str = Field(default="fsmn-vad")
    voice_asr_model: str = Field(default="iic/SenseVoiceSmall")
    voice_asr_device: str = Field(default="cpu")
    voice_language: str = Field(default="zh")
    voice_vad_padding_ms: int = Field(default=200, ge=0, le=2000)
    # MiniMax T2A v2 is the only production TTS backend. The key is kept in
    # ``.env`` and deliberately not required for text-only operation.
    minimax_api_key: str = Field(default="")
    minimax_tts_base_url: str = Field(default="https://api.minimaxi.com")
    minimax_tts_model: str = Field(default="speech-2.6-turbo")
    minimax_tts_voice_id: str = Field(default="")
    minimax_tts_sample_rate: int = Field(default=32000, ge=8000, le=48000)
    minimax_tts_connect_timeout_seconds: float = Field(default=5.0, gt=0, le=60)
    minimax_tts_first_audio_timeout_seconds: float = Field(default=12.0, gt=0, le=60)
    minimax_tts_read_timeout_seconds: float = Field(default=20.0, gt=0, le=120)
    # Maximum characters sent to TTS per reply. The terminal retains the full
    # response; this cap applies only to spoken output.
    voice_tts_max_chars: int = Field(default=200, ge=20, le=300)
    voice_ducking_volume: int = Field(default=20, ge=0, le=100)
    # Pause after streaming TTS playback completes so a Bluetooth audio device
    # has time to reset its routing state before MPV resumes at the original
    # volume. The delay is taken inside ``finally`` so it also executes after
    # a TTS or playback failure.
    voice_bluetooth_restore_delay: float = Field(default=0.3, ge=0.0, le=5.0)

    @field_validator("voice_aec_sample_rate")
    @classmethod
    def validate_voice_aec_sample_rate(cls, value: int) -> int:
        supported = {8000, 16000, 32000, 48000}
        if value not in supported:
            raise ValueError("VOICE_AEC_SAMPLE_RATE 必须是 8000、16000、32000 或 48000")
        return value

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
