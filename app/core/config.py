from functools import lru_cache
from typing import Literal

from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Environment
    environment: Literal["development", "staging", "production"] = "development"

    # LLM Provider Strategy ("gemini" for $0 free tier, "openai" for scaled production)
    llm_provider: Literal["gemini", "openai"] = "gemini"
    gemini_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None

    primary_gemini_model: str = "gemini-2.5-flash"
    primary_openai_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.2
    enable_llm_fallback: bool = True

    # CPU-Optimized Audio & VAD Settings (i5-8400 friendly)
    audio_sample_rate: int = 16000
    vad_frame_ms: int = 30
    vad_threshold: float = 0.65
    whisper_model_size: str = "tiny.en"
    whisper_compute_type: str = "int8"
    whisper_cpu_threads: int = 4

    # Concurrency & Storage
    max_concurrent_calls: int = 10
    database_url: str = "sqlite:///./voiceops.db"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        frozen=True,
    )

    @model_validator(mode="after")
    def validate_active_provider_keys(self) -> "Settings":
        if self.llm_provider == "gemini" and not self.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is required when LLM_PROVIDER='gemini'")
        if self.llm_provider == "openai" and not self.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER='openai'")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()