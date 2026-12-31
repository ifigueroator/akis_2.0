"""Configuración centralizada y tipada para AKIS 2.0.

Separa secretos mediante SecretStr y valida límites de concurrencia y timeouts
sin acoplar módulos de hardware futuros.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class AkisSettings(BaseSettings):
    """Configuración global de AKIS 2.0 cargada desde entorno / .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Entorno y logging
    akis_env: Literal["development", "staging", "production"] = "development"
    akis_log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    akis_log_json: bool = True

    # Red local del robot
    akis_http_host: str = "127.0.0.1"
    akis_http_port: int = Field(default=8080, ge=1, le=65535)

    # Odonato (cerebro extendido; sin modificar esquema odonato_db)
    odonato_api_url: str = "http://192.168.1.35:3000"
    odonato_ollama_url: str = "http://192.168.1.35:11434"
    odonato_db_dsn: SecretStr = Field(default=SecretStr(""), repr=False)
    akis_api_token: SecretStr = Field(default=SecretStr(""), repr=False)

    # Almacenamiento local
    akis_cache_db_path: Path = Path("data/akis_cache.db")
    akis_models_dir: Path = Path("models")

    # Cámara y percepción visual (Fase 2)
    akis_camera_device: str = "/dev/video20"
    akis_camera_fallback_device: str = "/dev/video11"
    akis_camera_width: int = Field(default=640, ge=160, le=1920)
    akis_camera_height: int = Field(default=480, ge=120, le=1080)
    akis_camera_fps: int = Field(default=10, ge=1, le=30)
    akis_camera_npu_size: int = Field(default=320, ge=160, le=640)
    akis_camera_buffer_maxsize: int = Field(default=2, ge=1, le=8)
    akis_camera_reconnect_delay_s: float = Field(default=2.0, ge=0.2, le=30.0)
    akis_camera_read_timeout_s: float = Field(default=5.0, ge=0.5, le=30.0)

    # Percepción facial NPU y biometría 128D (Fase 3)
    akis_retinaface_model_path: Path = Path("models/RetinaFace_mobile320.rknn")
    akis_face_api_models_dir: Path = Path("models/face_api")
    akis_face_api_modules_dir: Path = Path("face_worker/node_modules")
    akis_face_detection_threshold: float = Field(default=0.65, ge=0.1, le=0.99)
    akis_face_cosine_threshold: float = Field(default=0.85, ge=0.5, le=0.99)
    akis_face_l2_threshold: float = Field(default=0.55, ge=0.1, le=1.5)
    akis_face_min_px: int = Field(default=64, ge=24, le=320)

    # Sincronización biométrica con Odonato y caché local (Fase 4)
    akis_offline_permission_ttl_s: int = Field(default=86400, ge=60, le=604800)
    akis_identity_session_ttl_s: int = Field(default=300, ge=15, le=3600)
    akis_sync_interval_s: float = Field(default=60.0, ge=5.0, le=3600.0)
    akis_outbox_max_retries: int = Field(default=5, ge=1, le=50)

    # Audio y voz local (Fase 5)
    akis_audio_capture_device: str = "plughw:CARD=J10,DEV=0"
    akis_audio_capture_fallback: str = "plughw:CARD=C925e,DEV=0"
    akis_audio_playback_device: str = "plughw:CARD=J10,DEV=0"
    akis_audio_playback_fallback: str = "plughw:CARD=rockchipes8388,DEV=0"
    akis_audio_sample_rate: int = Field(default=16000, ge=8000, le=48000)
    akis_vad_rms_threshold: float = Field(default=450.0, ge=50.0, le=10000.0)
    akis_vad_silence_timeout_s: float = Field(default=0.50, ge=0.2, le=5.0)
    akis_silero_vad_model_path: Path = Path("models/silero_vad.onnx")
    akis_silero_vad_threshold: float = Field(default=0.45, ge=0.1, le=0.95)
    akis_stt_binary: str = "/usr/local/bin/whisper-cli"
    akis_stt_model_path: Path = Path("models/ggml-base.bin")
    akis_stt_rknn_dir: Optional[Path] = Path("/home/radxa/robot/models/whisper_base_rknn")
    akis_stt_python_binary: Optional[str] = None
    akis_tts_binary: str = "piper"
    akis_tts_model_path: Path = Path("models/es_MX-claude-high.onnx")
    akis_wake_word: str = "robot"
    akis_wake_followup_s: float = Field(default=20.0, ge=0.0, le=60.0)

    # IA local y aprovechamiento NPU (Fase 6)
    akis_rkllm_enabled: bool = True
    akis_rkllm_model_path: Path = Path("/home/radxa/robot/models/rkllm/Qwen2.5-1.5B-Instruct.rkllm")
    akis_rkllm_lib_path: Path = Path("/home/radxa/robot/models/rkllm/librkllmrt.so")
    akis_local_ollama_url: str = "http://127.0.0.1:11434"
    akis_local_llm_model: str = "qwen2.5:1.5b"
    akis_local_llm_timeout_s: float = Field(default=35.0, ge=1.0, le=120.0)
    akis_local_ai_max_concurrency: int = Field(default=1, ge=1, le=4)
    akis_thermal_throttle_c: float = Field(default=75.0, ge=50.0, le=95.0)

    # Integración cognitiva con Odonato (Fase 7)
    akis_semantic_embedding_model: str = "qwen3-embedding:4b"
    akis_semantic_embedding_dim: int = Field(default=1536, ge=128, le=4096)
    akis_memory_top_k: int = Field(default=5, ge=1, le=20)
    akis_memory_min_similarity: float = Field(default=0.35, ge=0.0, le=1.0)

    # Conversación híbrida Radxa/Odonato (Fase 8)
    akis_remote_llm_model: str = "gemma3:4b-it-qat"
    akis_remote_llm_timeout_s: float = Field(default=30.0, ge=2.0, le=120.0)
    akis_prefer_odonato_for_reasoning: bool = True
    akis_proactive_default_enabled: bool = False
    akis_proactive_idle_s: float = Field(default=180.0, ge=15.0, le=3600.0)
    akis_proactive_cooldown_s: float = Field(default=900.0, ge=30.0, le=7200.0)
    akis_short_term_turns: int = Field(default=6, ge=2, le=20)
    akis_circuit_breaker_failures: int = Field(default=3, ge=1, le=10)
    akis_circuit_breaker_cooldown_s: float = Field(default=30.0, ge=5.0, le=300.0)

    # Interfaz y pantalla TFT ILI9488 (Fase 10)
    akis_display_width: int = 480
    akis_display_height: int = 320
    akis_display_spi_bus: int = 1
    akis_display_spi_device: int = 0
    akis_display_spi_speed_hz: int = 32000000
    akis_display_gpio_chip: str = "/dev/gpiochip2"
    akis_display_rst_pin: int = 15
    akis_display_dc_pin: int = 31

    # Pantalla táctil SPI XPT2046
    akis_touch_enabled: bool = True
    akis_touch_spi_bus: int = 1
    akis_touch_spi_device: int = 1
    akis_touch_spi_speed_hz: int = 500000
    akis_touch_gpio_chip: str = "/dev/gpiochip2"
    akis_touch_irq_pin: int = 14
    akis_touch_swap_xy: bool = True
    akis_touch_invert_x: bool = True
    akis_touch_invert_y: bool = True

    # Concurrencia, colas acotadas y timeouts
    akis_event_queue_maxsize: int = Field(default=256, ge=16, le=4096)
    akis_default_task_timeout_s: float = Field(default=10.0, gt=0.1, le=120.0)
    akis_remote_timeout_s: float = Field(default=15.0, gt=0.5, le=120.0)
    akis_shutdown_timeout_s: float = Field(default=5.0, gt=0.5, le=60.0)

    # Robótica física: deshabilitada hasta Fase 12 (ESP32-S3 N16R8)
    akis_robotics_enabled: bool = False


@lru_cache(maxsize=1)
def get_settings() -> AkisSettings:
    """Devuelve la instancia cacheada de configuración."""
    return AkisSettings()

