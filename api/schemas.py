"""
api/schemas.py — All Pydantic v2 request and response models for the RAG API.
"""

import uuid
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field, HttpUrl, field_validator


# =========================================================================== #
# Query schemas
# =========================================================================== #


class QueryRequest(BaseModel):
    """Request body for POST /query."""

    question: str = Field(
        ...,
        min_length=3,
        max_length=2000,
        description="The question to answer",
        examples=["How do I use async/await in Python?"],
    )
    collection: str = Field(
        default="rag_documents",
        description="Qdrant collection to query against",
    )
    hyde_enabled: bool = Field(
        default=True,
        description="Whether to use HyDE for improved retrieval",
    )
    strategy: str = Field(
        default="hybrid_hyde",
        description="Retrieval strategy: 'dense', 'hybrid', or 'hybrid_hyde'",
    )

    @field_validator("strategy")
    @classmethod
    def validate_strategy(cls, v: str) -> str:
        allowed = {"dense", "hybrid", "hybrid_hyde"}
        if v not in allowed:
            raise ValueError(f"strategy must be one of {allowed}")
        return v


class CitationSchema(BaseModel):
    """Sentence-level citation."""

    sentence: str
    source_url: str
    chunk_id: Optional[str] = None
    page_number: Optional[int] = None
    relevance_score: float = 0.0
    source_index: int


class QueryResponse(BaseModel):
    """Response body for POST /query."""

    query_id: uuid.UUID
    question: str
    answer: str
    confidence_score: float
    faithfulness_score: float
    citations: list[CitationSchema]
    unique_sources: list[dict]
    sources_used: list[dict]
    tokens_used: int
    latency_ms: int
    retrieval_strategy: str
    hyde_enabled: bool
    created_at: Optional[datetime] = None


class StoredQueryResponse(BaseModel):
    """Response body for GET /query/{query_id} — includes full stored record."""

    query_id: uuid.UUID
    question: str
    answer: Optional[str]
    confidence_score: Optional[float]
    faithfulness_score: Optional[float]
    retrieved_sources: Optional[list]
    tokens_used: Optional[int]
    latency_ms: Optional[int]
    retrieval_strategy: Optional[str]
    hyde_enabled: Optional[bool]
    created_at: datetime
    feedback_count: int = 0
    avg_rating: Optional[float] = None


# =========================================================================== #
# Ingest schemas
# =========================================================================== #


class IngestURLRequest(BaseModel):
    """Request body for POST /ingest/url."""

    url: str = Field(..., description="Web page URL to fetch and index")
    force: bool = Field(
        default=False,
        description="Re-ingest even if already indexed",
    )


class IngestGitHubRequest(BaseModel):
    """Request body for POST /ingest/github."""

    repo_url: str = Field(
        ...,
        description="GitHub repository URL (https://github.com/...)",
        examples=["https://github.com/tiangolo/fastapi"],
    )
    force: bool = Field(default=False)


class IngestMarkdownRequest(BaseModel):
    """Request body for POST /ingest/markdown (JSON body, not multipart)."""

    source_url: Optional[str] = Field(
        default=None,
        description="Canonical URL for this document",
    )
    force: bool = Field(default=False)


class IngestResponse(BaseModel):
    """Response body for all ingest endpoints."""

    task_id: str
    job_id: str
    status: str
    message: str
    source: str


class IngestStatusResponse(BaseModel):
    """Response body for GET /ingest/status/{task_id}."""

    task_id: str
    job_id: Optional[str]
    status: str
    source_type: Optional[str]
    source_url: Optional[str]
    chunks_created: Optional[int]
    error_message: Optional[str]
    created_at: Optional[datetime]
    completed_at: Optional[datetime]


# =========================================================================== #
# Feedback schemas
# =========================================================================== #


class FeedbackRequest(BaseModel):
    """Request body for POST /feedback/{query_id}."""

    rating: int = Field(
        ...,
        ge=1,
        le=5,
        description="Rating from 1 (worst) to 5 (best)",
    )
    comment: Optional[str] = Field(
        default=None,
        max_length=1000,
        description="Optional free-text comment",
    )


class FeedbackResponse(BaseModel):
    """Response body for POST /feedback/{query_id}."""

    feedback_id: str
    query_id: str
    rating: int
    reputation_sources_updated: int
    message: str


# =========================================================================== #
# Health schema
# =========================================================================== #


class HealthResponse(BaseModel):
    """Response body for GET /health."""

    status: str
    version: str
    services: dict[str, str]
    collection_info: Optional[dict] = None
