"""
Centralized configuration, loaded from environment variables.
Never hardcode secrets — everything comes from .env (local) or real
environment variables (deployed).
"""
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # App
    app_name: str = "ResuMatch"
    app_env: str = "development"  # development | staging | production
    api_v1_prefix: str = "/v1"

    # Auth
    api_key: str = "dev-only-key-change-me"

    # Database
    database_url: str = "sqlite:///./resumatch.db"

    # Model / ML
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    hf_token: str = ""  # Hugging Face read token, free tier

    # Rate limiting
    rate_limit_per_minute: int = 30


@lru_cache
def get_settings() -> Settings:
    """Cached settings instance — avoids re-reading env on every request."""
    return Settings()