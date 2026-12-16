from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_name: str = "Palm Mind AI - RAG Backend"
    environment: Literal["local", "test", "production"] = "local"
    log_level: str = "INFO"
    api_prefix: str = "/api/v1"
    max_upload_mb: int = Field(default=20, ge=1, le=200)

    # Metadata database
    database_url: str = "sqlite+aiosqlite:///./data/app.db"

    # Vector database
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr | None = None
    qdrant_local_path: str | None = None
    qdrant_collection: str = "documents"

    # Redis conversation memory
    redis_url: str = "redis://localhost:6379/0"
    memory_ttl_seconds: int = Field(default=86_400, ge=60)
    memory_max_turns: int = Field(default=12, ge=1, le=100)

    # LLM + embeddings
    openai_api_key: SecretStr | None = None
    openai_base_url: str | None = None
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = Field(default=1536, ge=8, le=8192)
    embedding_batch_size: int = Field(default=64, ge=1, le=2048)

    # Retrieval
    rag_top_k: int = Field(default=5, ge=1, le=50)
    rag_score_threshold: float = Field(default=0.2, ge=-1.0, le=1.0)

    # Ingestion defaults
    default_chunk_size: int = Field(default=800, ge=100, le=8000)
    default_chunk_overlap: int = Field(default=120, ge=0, le=2000)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
