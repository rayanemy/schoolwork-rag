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
    chat_model: str = Field(default="llama3.2")
    embed_model: str = Field(default="nomic-embed-text")
    ollama_timeout_seconds: float = Field(default=120.0, gt=0)
    # a cap on answer length, so a model that starts repeating itself stops in seconds
    max_answer_tokens: int = Field(default=800, gt=0)

    vector_backend: str = Field(default="chroma")
    vector_collection: str = Field(default="schoolwork")
    chroma_persist_dir: Path = Field(default=Path("./storage/chroma"))
    faiss_index_dir: Path = Field(default=Path("./storage/faiss"))

    chunk_size: int = Field(default=1000, gt=0)
    chunk_overlap: int = Field(default=150, ge=0)
    default_top_k: int = Field(default=4, gt=0)
    max_top_k: int = Field(default=8, gt=0)
    grading_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    retry_min_relevant: int = Field(default=2, ge=1)
    max_retries: int = Field(default=1, ge=0)

    corpus_dir: Path = Field(default=Path("./data/courses"))
    index_dir: Path = Field(default=Path("./storage/index"))
    embedding_model: str = Field(default="BAAI/bge-m3")
    rerank_model: str = Field(default="BAAI/bge-reranker-v2-m3")
    vision_model: str = Field(default="gemma4:e4b")
    answer_top_k: int = Field(default=5, gt=0)
    # the study app, once built with npm run build
    app_dir: Path = Field(default=Path("./app/dist"))

    data_dir: Path = Field(default=Path("./data"))
    upload_dir: Path = Field(default=Path("./data/uploads"))
    allow_batch_ingest: bool = Field(default=True)

    def ensure_directories(self) -> None:
        """Create runtime directories when they do not already exist."""
        for directory in (
            self.data_dir,
            self.upload_dir,
            self.chroma_persist_dir,
            self.faiss_index_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    settings = Settings()
    settings.ensure_directories()
    return settings
