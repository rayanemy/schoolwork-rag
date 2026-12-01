"""Application configuration."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="RAG_",
        case_sensitive=False,
        extra="ignore",
    )

    env: str = Field(default="development")
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000)
    log_level: str = Field(default="INFO")
    pretty_logs: bool = Field(default=True)
    enable_reset: bool = Field(default=True)

    ollama_base_url: str = Field(default="http://localhost:11434")
    chat_model: str = Field(default="qwen3:8b")
    vision_model: str = Field(default="gemma4:e4b")
    ollama_timeout_seconds: float = Field(default=120.0, gt=0)
    # a cap on answer length, so a model that starts repeating itself stops in seconds
    max_answer_tokens: int = Field(default=800, gt=0)
    # extra tokens the model may spend thinking first, in reasoning mode
    max_reasoning_tokens: int = Field(default=3000, gt=0)

    corpus_dir: Path = Field(default=Path("./data/courses"))
    index_dir: Path = Field(default=Path("./storage/index"))
    embedding_model: str = Field(default="BAAI/bge-m3")
    rerank_model: str = Field(default="BAAI/bge-reranker-v2-m3")
    answer_top_k: int = Field(default=5, gt=0)
    # the study app, once built with npm run build
    app_dir: Path = Field(default=Path("./app/dist"))
    # where to send traces, such as http://localhost:4317 for arize phoenix; empty turns them off
    tracing_endpoint: str = Field(default="")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
