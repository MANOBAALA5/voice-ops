from functools import lru_cache

from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from app.core.config import Settings, get_settings


class LLMFactory:
    """Factory that builds a streaming LLM with optional cross-provider failover."""

    @staticmethod
    def _build_gemini(settings: Settings) -> BaseChatModel | None:
        if not settings.gemini_api_key:
            return None
        return ChatGoogleGenerativeAI(
            model=settings.primary_gemini_model,
            google_api_key=settings.gemini_api_key.get_secret_value(),
            temperature=settings.llm_temperature,
            streaming=True,
        )

    @staticmethod
    def _build_openai(settings: Settings) -> BaseChatModel | None:
        if not settings.openai_api_key:
            return None
        return ChatOpenAI(
            model=settings.primary_openai_model,
            api_key=settings.openai_api_key.get_secret_value(),
            temperature=settings.llm_temperature,
            streaming=True,
        )

    @classmethod
    def create(cls, settings: Settings | None = None) -> BaseChatModel:
        cfg = settings or get_settings()
        gemini = cls._build_gemini(cfg)
        openai = cls._build_openai(cfg)

        primary = gemini if cfg.llm_provider == "gemini" else openai
        backup = openai if cfg.llm_provider == "gemini" else gemini

        if primary is None:
            raise RuntimeError(f"Primary LLM provider '{cfg.llm_provider}' failed to initialize.")

        if cfg.enable_llm_fallback and backup is not None:
            return primary.with_fallbacks([backup])
        return primary


@lru_cache
def get_llm() -> BaseChatModel:
    return LLMFactory.create()