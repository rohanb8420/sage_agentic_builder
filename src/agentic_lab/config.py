"""Configuration helpers for local and deployed runs."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment and optional .env file."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    openai_api_key: str | None = Field(default=None, alias="OPENAI_API_KEY")
    openai_base_url: str = Field(default="https://api.openai.com/v1", alias="OPENAI_BASE_URL")
    openai_model: str = Field(default="gpt-4.1-mini", alias="OPENAI_MODEL")
    trace_dir: Path = Field(default=Path(".agentic_lab/traces"), alias="AGENTIC_LAB_TRACE_DIR")
    doc_dir: Path = Field(default=Path("examples/docs"), alias="AGENTIC_LAB_DOC_DIR")


@lru_cache
def get_settings() -> Settings:
    """Return cached settings for the process."""

    return Settings()
