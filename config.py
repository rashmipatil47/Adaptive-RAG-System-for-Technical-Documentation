"""
config.py — Central configuration for the Adaptive Learning RAG System.

All settings are loaded from environment variables (or .env file).
Import `settings` from this module everywhere; never read os.environ directly.
"""

from functools import lru_cache
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application-wide settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ------------------------------------------------------------------ #
    # Anthropic
    # ------------------------------------------------------------------ #
    anthropic_api_key: str = Field(..., description="Anthropic API key")

    # ------------------------------------------------------------------ #
    # Cohere
    # ------------------------------------------------------------------ #
    cohere_api_key: str = Field(..., description="Cohere API key for reranking")

    # ------------------------------------------------------------------ #
    # Langfuse
    # ------------------------------------------------------------------ #
    langfuse_public_key: str = Field(default="", description="Langfuse public key")
    langfuse_secret_key: str = Field(default="", description="Langfuse secret key")
    langfuse_host: str = Field(default="https://cloud.langfuse.com")

    # ------------------------------------------------------------------ #
    # PostgreSQL
    # ------------------------------------------------------------------ #
    postgres_user: str = Field(default="raguser")
    postgres_password: str = Field(default="ragpassword")
    postgres_db: str = Field(default="ragdb")
    postgres_host: str = Field(default="localhost")
    postgres_port: int = Field(default=5432)
    database_url: str = Field(
        default="postgresql+asyncpg://raguser:ragpassword@localhost:5432/ragdb"
    )

    # ------------------------------------------------------------------ #
    # Qdrant
    # ------------------------------------------------------------------ #
    qdrant_host: str = Field(default="localhost")
    qdrant_port: int = Field(default=6333)
    qdrant_api_key: Optional[str] = Field(default=None)
    qdrant_collection_name: str = Field(default="rag_documents")

    # ------------------------------------------------------------------ #
    # Redis / Celery
    # ------------------------------------------------------------------ #
    redis_url: str = Field(default="redis://localhost:6379/0")
    celery_broker_url: str = Field(default="redis://localhost:6379/0")
    celery_result_backend: str = Field(default="redis://localhost:6379/1")

    # ------------------------------------------------------------------ #
    # Snowflake (optional)
    # ------------------------------------------------------------------ #
    snowflake_account: Optional[str] = Field(default=None)
    snowflake_user: Optional[str] = Field(default=None)
    snowflake_password: Optional[str] = Field(default=None)
    snowflake_database: str = Field(default="RAG_ANALYTICS")
    snowflake_schema: str = Field(default="PUBLIC")
    snowflake_warehouse: str = Field(default="COMPUTE_WH")
    snowflake_enabled: bool = Field(default=False)

    # ------------------------------------------------------------------ #
    # App
    # ------------------------------------------------------------------ #
    app_env: str = Field(default="development")
    app_host: str = Field(default="0.0.0.0")
    app_port: int = Field(default=8000)
    log_level: str = Field(default="INFO")

    # ------------------------------------------------------------------ #
    # Embedding
    # ------------------------------------------------------------------ #
    embedding_model: str = Field(default="all-MiniLM-L6-v2")
    embedding_dimension: int = Field(default=384)

    # ------------------------------------------------------------------ #
    # LLM
    # ------------------------------------------------------------------ #
    llm_model: str = Field(default="claude-sonnet-4-20250514")
    llm_max_tokens: int = Field(default=4096)
    llm_temperature: float = Field(default=0.1)

    # ------------------------------------------------------------------ #
    # Retrieval
    # ------------------------------------------------------------------ #
    dense_retrieval_k: int = Field(default=20)
    sparse_retrieval_k: int = Field(default=20)
    rerank_top_n: int = Field(default=5)
    hyde_enabled: bool = Field(default=True)

    # Ensemble weights: [dense_weight, sparse_weight] — must sum to 1.0
    ensemble_weights: list[float] = Field(default=[0.6, 0.4])

    # ------------------------------------------------------------------ #
    # Self-Evaluation
    # ------------------------------------------------------------------ #
    faithfulness_threshold: float = Field(default=0.7)
    max_eval_retries: int = Field(default=2)

    # ------------------------------------------------------------------ #
    # Feedback / Reputation
    # ------------------------------------------------------------------ #
    # Cohere score weight vs feedback reputation weight in final rerank score
    cohere_score_weight: float = Field(default=0.7)
    feedback_boost_weight: float = Field(default=0.3)
    # Cosine similarity threshold for "similar past query" lookup
    reputation_similarity_threshold: float = Field(default=0.3)
    # How many days of feedback to consider
    reputation_lookback_days: int = Field(default=30)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached singleton Settings instance."""
    return Settings()


# Convenient module-level alias — import this everywhere
settings: Settings = get_settings()
