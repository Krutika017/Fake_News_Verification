"""Application environment configuration."""

from functools import lru_cache
from pathlib import Path
from typing import List
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env files."""

    model_config = SettingsConfigDict(
        env_file=[str(PROJECT_ROOT / ".env"), str(BACKEND_DIR / ".env")],
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = Field(default="development")
    app_host: str = Field(default="0.0.0.0")
    app_port: int = Field(default=8000)
    cors_origins: str = Field(default="http://localhost:5173,http://127.0.0.1:5173")
    rate_limit_per_minute: int = Field(default=30)

    # LLM configuration
    llm_provider: str = Field(default="openai")  # openai | gemini | groq | openrouter | ollama
    llm_model: str = Field(default="gpt-4o-mini")
    llm_temperature: float = Field(default=0.1)
    openai_api_key: str = Field(default="")
    gemini_api_key: str = Field(default="")
    groq_api_key: str = Field(default="")
    openrouter_api_key: str = Field(default="")
    llm_base_url: str = Field(default="")

    # Search configuration
    search_provider: str = Field(default="duckduckgo")  # duckduckgo | tavily | serpapi | newsapi
    tavily_api_key: str = Field(default="")
    serpapi_api_key: str = Field(default="")
    news_api_key: str = Field(default="")
    max_search_results: int = Field(default=8)

    # Embeddings & Vector store
    embedding_model: str = Field(default="all-MiniLM-L6-v2")
    vector_store: str = Field(default="faiss")  # faiss | chromadb
    chunk_size: int = Field(default=600)
    chunk_overlap: int = Field(default=100)
    top_k_chunks: int = Field(default=8)

    # Database
    database_url: str = Field(default=f"sqlite:///{(BACKEND_DIR / 'truthlens.db').as_posix()}")

    @property
    def cors_origin_list(self) -> List[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    def get_missing_llm_keys(self) -> List[str]:
        provider = self.llm_provider.strip().lower()
        if provider == "openai" and not self.openai_api_key.strip():
            return ["OPENAI_API_KEY"]
        if provider == "gemini" and not self.gemini_api_key.strip():
            return ["GEMINI_API_KEY"]
        if provider == "groq" and not self.groq_api_key.strip():
            return ["GROQ_API_KEY"]
        if provider == "openrouter" and not self.openrouter_api_key.strip():
            return ["OPENROUTER_API_KEY"]
        if provider == "ollama":
            return []
        if provider not in {"openai", "gemini", "groq", "openrouter", "ollama"}:
            return [f"LLM_PROVIDER (unsupported value '{provider}')"]
        return []

    def is_llm_configured(self) -> bool:
        return len(self.get_missing_llm_keys()) == 0

    def get_setup_instructions(self) -> str:
        provider = self.llm_provider.strip().lower()
        key_name = {
            "openai": "OPENAI_API_KEY",
            "gemini": "GEMINI_API_KEY",
            "groq": "GROQ_API_KEY",
            "openrouter": "OPENROUTER_API_KEY",
        }.get(provider, "OPENAI_API_KEY")
        return (
            f"1. Copy .env.example to .env in the TruthLens AI project root.\n"
            f"2. Set LLM_PROVIDER={provider} and provide {key_name}=<your-api-key>.\n"
            f"   (Or switch LLM_PROVIDER=gemini / groq / ollama as preferred.)\n"
            f"3. Restart the FastAPI server so the environment variables reload."
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
