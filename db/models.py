"""
db/models.py — SQLAlchemy async ORM models for the RAG system.

Four tables:
  - queries          : every question asked + the generated answer
  - feedback         : user ratings (1-5) on answers
  - source_reputation: aggregated avg rating per source URL
  - ingestion_jobs   : async ingestion task tracking
"""

import uuid
from datetime import datetime

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, relationship


class Base(DeclarativeBase):
    """Shared declarative base for all models."""
    pass


class Query(Base):
    """Stores every question asked plus the system's answer."""

    __tablename__ = "queries"

    id: uuid.UUID = Column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    question: str = Column(Text, nullable=False)
    answer: str = Column(Text, nullable=True)
    confidence_score: float = Column(Float, nullable=True)
    # JSON array of {chunk_id, source_url, page_number, relevance_score}
    retrieved_sources: dict = Column(JSONB, nullable=True)
    tokens_used: int = Column(Integer, nullable=True)
    latency_ms: int = Column(Integer, nullable=True)
    retrieval_strategy: str = Column(String(50), nullable=True)
    hyde_enabled: bool = Column(Boolean, default=True)
    faithfulness_score: float = Column(Float, nullable=True)
    # query embedding stored as JSON list — used for reputation similarity lookup
    query_embedding: list = Column(JSONB, nullable=True)
    created_at: datetime = Column(DateTime, server_default=func.now(), nullable=False)

    # Relationships
    feedbacks = relationship("Feedback", back_populates="query", lazy="selectin")

    def __repr__(self) -> str:
        return f"<Query id={self.id} question={self.question[:60]!r}>"


class Feedback(Base):
    """User ratings (1–5 stars) on a specific query response."""

    __tablename__ = "feedback"
    __table_args__ = (
        CheckConstraint("rating BETWEEN 1 AND 5", name="rating_range"),
    )

    id: uuid.UUID = Column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    query_id: uuid.UUID = Column(
        UUID(as_uuid=True),
        ForeignKey("queries.id", ondelete="CASCADE"),
        nullable=False,
    )
    rating: int = Column(Integer, nullable=False)
    comment: str = Column(Text, nullable=True)
    created_at: datetime = Column(DateTime, server_default=func.now(), nullable=False)

    # Relationships
    query = relationship("Query", back_populates="feedbacks")

    def __repr__(self) -> str:
        return f"<Feedback query_id={self.query_id} rating={self.rating}>"


class SourceReputation(Base):
    """
    Aggregated feedback score per document source URL.

    Updated by feedback/aggregator.py after each new rating.
    Read by retrieval/reranker.py to boost well-rated sources.
    """

    __tablename__ = "source_reputation"

    source_url: str = Column(Text, primary_key=True)
    avg_rating: float = Column(Float, default=3.0, nullable=False)
    total_ratings: int = Column(Integer, default=0, nullable=False)
    last_updated: datetime = Column(
        DateTime, server_default=func.now(), onupdate=func.now(), nullable=False
    )

    def __repr__(self) -> str:
        return (
            f"<SourceReputation url={self.source_url[:60]!r} "
            f"avg={self.avg_rating:.2f} n={self.total_ratings}>"
        )


class IngestionJob(Base):
    """Tracks the status of each async document ingestion Celery task."""

    __tablename__ = "ingestion_jobs"

    id: uuid.UUID = Column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    task_id: str = Column(String(255), nullable=True, index=True)
    source_type: str = Column(String(50), nullable=True)  # url|pdf|github|markdown
    source_url: str = Column(Text, nullable=True)
    status: str = Column(String(50), default="pending", nullable=False)
    chunks_created: int = Column(Integer, nullable=True)
    error_message: str = Column(Text, nullable=True)
    created_at: datetime = Column(DateTime, server_default=func.now(), nullable=False)
    completed_at: datetime = Column(DateTime, nullable=True)

    def __repr__(self) -> str:
        return f"<IngestionJob task_id={self.task_id} status={self.status}>"
