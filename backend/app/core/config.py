"""Twelve-factor configuration.

All environment-specific settings are read from environment variables at startup so
the identical source code runs as a local Docker Compose stack or online on a VM plus
managed services with only env-var changes (Requirements 1.6, 1.7).
"""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_DISCLAIMER = (
    "This tool is for educational purposes only and is not a certified medical device. "
    "It does not provide medical advice, diagnosis, or treatment. "
    "Consult a qualified healthcare professional."
)


class Settings(BaseSettings):
    """Application settings loaded from the environment (and an optional .env file)."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- Datastores ---
    database_url: str = "sqlite+pysqlite:///./heart.db"
    redis_url: str = "redis://localhost:6379/0"

    # --- MLflow tracking / registry ---
    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_tracking_username: str | None = None
    mlflow_tracking_password: str | None = None
    model_prod_stage: str = "Production"
    model_cache_ttl_seconds: int = 60

    # --- Security ---
    api_key: str = "dev-local-key-change-me"
    cors_origin: str = "http://localhost:8080"

    # --- Rate limiting ---
    rate_limit_per_key_per_min: int = 60
    rate_limit_per_ip_per_min: int = 30

    # --- Batch limits ---
    batch_max_upload_bytes: int = 5_242_880  # 5 MB
    batch_max_rows: int = 10_000

    # --- Retraining schedule (cron, UTC): default weekly Sunday 03:00 UTC ---
    retrain_cron: str = "0 3 * * 0"

    # --- RAG / knowledge base ---
    kb_backend: str = "chroma"  # "chroma" (local/VM) or "pgvector" (Neon online)
    chroma_path: str = "./data/chroma"
    kb_docs_path: str = "kb"

    # --- NVIDIA NIM (LLM + embeddings) ---
    nim_api_key: str | None = None
    nim_base_url: str = "https://integrate.api.nvidia.com/v1"
    nim_llm_model: str = "meta/llama-3.1-8b-instruct"
    nim_embed_model: str = "nvidia/nv-embedqa-e5-v5"

    # --- Disclaimer ---
    disclaimer_text: str = DEFAULT_DISCLAIMER

    @property
    def is_explain_available(self) -> bool:
        """Explain degrades gracefully when no NIM key is configured (Requirement 16.5)."""
        return bool(self.nim_api_key)


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance (one read of the environment per process)."""
    return Settings()
