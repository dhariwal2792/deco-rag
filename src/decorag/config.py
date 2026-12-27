"""Configuration settings for DECO-RAG (provider-agnostic with zero-cost local defaults)."""

from __future__ import annotations

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Embeddings
    decorag_embedding_provider: Literal[
        "local_hash", "sentence_transformers", "openai", "gemini"
    ] = "local_hash"
    decorag_embedding_model: str = "text-embedding-3-small"
    decorag_embedding_dim: int = 384

    # LLM
    decorag_llm_provider: Literal[
        "local_extractive", "openai", "anthropic", "gemini", "ollama"
    ] = "local_extractive"
    decorag_llm_model: str = "gpt-4o-mini"

    # API Keys / Endpoints
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    gemini_api_key: str | None = None
    ollama_base_url: str = "http://localhost:11434"

    # Storage
    decorag_storage_backend: Literal["memory", "pgvector"] = "memory"
    database_url: str = "postgresql://decorag:decorag_dev@localhost:5432/decorag"

    # Telemetry (Arize Phoenix / OTLP)
    decorag_enable_telemetry: bool = False
    phoenix_collector_endpoint: str = "http://localhost:6006/v1/traces"

    # Reproducibility
    random_seed: int = 42


def get_settings() -> Settings:
    return Settings()
