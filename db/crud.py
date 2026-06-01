"""
db/crud.py — All database CRUD operations for the RAG system.

All functions are async and accept an AsyncSession parameter.
No business logic here — pure data access.
"""

import uuid
from datetime import datetime, timedelta
from typing import Optional

import structlog
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from db.models import Feedback, IngestionJob, Query, SourceReputation

logger = structlog.get_logger(__name__)


# =========================================================================== #
# Query CRUD
# =========================================================================== #


async def create_query(
    db: AsyncSession,
    question: str,
    retrieval_strategy: str = "hybrid",
    hyde_enabled: bool = True,
    query_embedding: Optional[list] = None,
) -> Query:
    """
    Insert a new query record. Answer fields are populated later via update_query.

    Args:
        db: Active async database session.
        question: The raw question text from the user.
        retrieval_strategy: One of 'dense', 'hybrid', 'hybrid_hyde'.
        hyde_enabled: Whether HyDE was used for this query.
        query_embedding: Vector embedding of the query for similarity lookups.

    Returns:
        The newly created Query ORM object.
    """
    query = Query(
        id=uuid.uuid4(),
        question=question,
        retrieval_strategy=retrieval_strategy,
        hyde_enabled=hyde_enabled,
        query_embedding=query_embedding,
    )
    db.add(query)
    await db.flush()
    await db.refresh(query)
    logger.info("query_created", query_id=str(query.id))
    return query


async def update_query(
    db: AsyncSession,
    query_id: uuid.UUID,
    answer: str,
    confidence_score: float,
    retrieved_sources: list,
    tokens_used: int,
    latency_ms: int,
    faithfulness_score: Optional[float] = None,
) -> Optional[Query]:
    """
    Update a query record with the generated answer and metadata.

    Args:
        db: Active async database session.
        query_id: UUID of the query to update.
        answer: The generated answer text.
        confidence_score: Model-reported confidence (0-1).
        retrieved_sources: List of citation dicts used in the answer.
        tokens_used: Total tokens consumed by this query.
        latency_ms: End-to-end latency in milliseconds.
        faithfulness_score: Self-evaluation faithfulness score (0-1).

    Returns:
        Updated Query object or None if not found.
    """
    stmt = (
        update(Query)
        .where(Query.id == query_id)
        .values(
            answer=answer,
            confidence_score=confidence_score,
            retrieved_sources=retrieved_sources,
            tokens_used=tokens_used,
            latency_ms=latency_ms,
            faithfulness_score=faithfulness_score,
        )
        .returning(Query)
    )
    result = await db.execute(stmt)
    row = result.scalar_one_or_none()
    logger.info("query_updated", query_id=str(query_id))
    return row


async def get_query(db: AsyncSession, query_id: uuid.UUID) -> Optional[Query]:
    """
    Fetch a single query by primary key.

    Args:
        db: Active async database session.
        query_id: UUID of the query.

    Returns:
        Query object or None.
    """
    result = await db.execute(select(Query).where(Query.id == query_id))
    return result.scalar_one_or_none()


async def list_queries(
    db: AsyncSession, limit: int = 20, offset: int = 0
) -> list[Query]:
    """
    Return a paginated list of queries, newest first.

    Args:
        db: Active async database session.
        limit: Max records to return.
        offset: Records to skip.

    Returns:
        List of Query objects.
    """
    result = await db.execute(
        select(Query).order_by(Query.created_at.desc()).limit(limit).offset(offset)
    )
    return list(result.scalars().all())


# =========================================================================== #
# Feedback CRUD
# =========================================================================== #


async def create_feedback(
    db: AsyncSession,
    query_id: uuid.UUID,
    rating: int,
    comment: Optional[str] = None,
) -> Feedback:
    """
    Record user feedback for a specific query response.

    Args:
        db: Active async database session.
        query_id: The query being rated.
        rating: Integer 1-5.
        comment: Optional free-text comment.

    Returns:
        The newly created Feedback object.
    """
    feedback = Feedback(
        id=uuid.uuid4(),
        query_id=query_id,
        rating=rating,
        comment=comment,
    )
    db.add(feedback)
    await db.flush()
    await db.refresh(feedback)
    logger.info("feedback_created", query_id=str(query_id), rating=rating)
    return feedback


async def get_feedback_for_query(
    db: AsyncSession, query_id: uuid.UUID
) -> list[Feedback]:
    """
    Return all feedback records for a given query.

    Args:
        db: Active async database session.
        query_id: UUID of the query.

    Returns:
        List of Feedback objects.
    """
    result = await db.execute(
        select(Feedback).where(Feedback.query_id == query_id)
    )
    return list(result.scalars().all())


# =========================================================================== #
# Source Reputation CRUD
# =========================================================================== #


async def upsert_source_reputation(
    db: AsyncSession,
    source_url: str,
    avg_rating: float,
    total_ratings: int,
) -> SourceReputation:
    """
    Insert or update the reputation record for a source URL.

    Args:
        db: Active async database session.
        source_url: The document source URL (primary key).
        avg_rating: Computed average rating (0-5).
        total_ratings: Total number of ratings contributing to avg.

    Returns:
        Upserted SourceReputation object.
    """
    result = await db.execute(
        select(SourceReputation).where(SourceReputation.source_url == source_url)
    )
    reputation = result.scalar_one_or_none()

    if reputation:
        reputation.avg_rating = avg_rating
        reputation.total_ratings = total_ratings
        reputation.last_updated = datetime.utcnow()
    else:
        reputation = SourceReputation(
            source_url=source_url,
            avg_rating=avg_rating,
            total_ratings=total_ratings,
        )
        db.add(reputation)

    await db.flush()
    return reputation


async def get_source_reputation(
    db: AsyncSession, source_url: str
) -> Optional[SourceReputation]:
    """
    Fetch the reputation record for a specific source URL.

    Args:
        db: Active async database session.
        source_url: The source URL to look up.

    Returns:
        SourceReputation object or None.
    """
    result = await db.execute(
        select(SourceReputation).where(SourceReputation.source_url == source_url)
    )
    return result.scalar_one_or_none()


async def get_all_source_reputations(
    db: AsyncSession, lookback_days: int = 30
) -> list[SourceReputation]:
    """
    Return all source reputations updated within the lookback window.

    Args:
        db: Active async database session.
        lookback_days: Only return reputations updated within this many days.

    Returns:
        List of SourceReputation objects.
    """
    cutoff = datetime.utcnow() - timedelta(days=lookback_days)
    result = await db.execute(
        select(SourceReputation).where(SourceReputation.last_updated >= cutoff)
    )
    return list(result.scalars().all())


async def get_source_reputations_by_urls(
    db: AsyncSession, source_urls: list[str]
) -> dict[str, float]:
    """
    Batch fetch reputation scores for a list of source URLs.

    Returns a dict mapping source_url → avg_rating (default 3.0 if not found).

    Args:
        db: Active async database session.
        source_urls: List of URLs to look up.

    Returns:
        Dict of {source_url: avg_rating}.
    """
    if not source_urls:
        return {}

    result = await db.execute(
        select(SourceReputation).where(SourceReputation.source_url.in_(source_urls))
    )
    rows = result.scalars().all()
    scores = {row.source_url: row.avg_rating for row in rows}

    # Default to neutral 3.0 for sources with no history
    for url in source_urls:
        if url not in scores:
            scores[url] = 3.0

    return scores


# =========================================================================== #
# Aggregated reputation query (used by feedback/aggregator.py)
# =========================================================================== #


async def compute_source_reputation_from_feedback(
    db: AsyncSession, lookback_days: int = 30
) -> list[dict]:
    """
    Aggregate feedback ratings grouped by source URL.

    Joins feedback → queries → retrieved_sources JSON to compute per-source
    average ratings over the lookback window.

    Args:
        db: Active async database session.
        lookback_days: How many days of feedback to include.

    Returns:
        List of dicts: [{source_url, avg_rating, total_ratings}]
    """
    cutoff = datetime.utcnow() - timedelta(days=lookback_days)

    # Raw SQL via text() for the JSONB array unnest join
    from sqlalchemy import text

    sql = text(
        """
        SELECT
            src.source_url,
            AVG(f.rating)::FLOAT   AS avg_rating,
            COUNT(f.id)::INTEGER   AS total_ratings
        FROM feedback f
        JOIN queries q ON f.query_id = q.id
        CROSS JOIN LATERAL (
            SELECT elem->>'source_url' AS source_url
            FROM jsonb_array_elements(q.retrieved_sources) AS elem
        ) src
        WHERE f.created_at >= :cutoff
          AND src.source_url IS NOT NULL
        GROUP BY src.source_url
        HAVING COUNT(f.id) > 0
        ORDER BY avg_rating DESC
        """
    )

    result = await db.execute(sql, {"cutoff": cutoff})
    rows = result.fetchall()
    return [
        {
            "source_url": row.source_url,
            "avg_rating": row.avg_rating,
            "total_ratings": row.total_ratings,
        }
        for row in rows
    ]


# =========================================================================== #
# Ingestion Job CRUD
# =========================================================================== #


async def create_ingestion_job(
    db: AsyncSession,
    source_type: str,
    source_url: str,
    task_id: Optional[str] = None,
) -> IngestionJob:
    """
    Create a new ingestion job record.

    Args:
        db: Active async database session.
        source_type: One of 'url', 'pdf', 'github', 'markdown'.
        source_url: The source being ingested.
        task_id: Celery task ID (may be set after task is dispatched).

    Returns:
        Newly created IngestionJob object.
    """
    job = IngestionJob(
        id=uuid.uuid4(),
        source_type=source_type,
        source_url=source_url,
        task_id=task_id,
        status="pending",
    )
    db.add(job)
    await db.flush()
    await db.refresh(job)
    return job


async def update_ingestion_job(
    db: AsyncSession,
    job_id: uuid.UUID,
    status: str,
    task_id: Optional[str] = None,
    chunks_created: Optional[int] = None,
    error_message: Optional[str] = None,
) -> Optional[IngestionJob]:
    """
    Update the status and result of an ingestion job.

    Args:
        db: Active async database session.
        job_id: UUID of the job to update.
        status: New status string ('pending', 'running', 'completed', 'failed').
        task_id: Celery task ID if not already set.
        chunks_created: Number of document chunks stored in Qdrant.
        error_message: Error details if status == 'failed'.

    Returns:
        Updated IngestionJob object or None.
    """
    values: dict = {"status": status}
    if task_id is not None:
        values["task_id"] = task_id
    if chunks_created is not None:
        values["chunks_created"] = chunks_created
    if error_message is not None:
        values["error_message"] = error_message
    if status in ("completed", "failed"):
        values["completed_at"] = datetime.utcnow()

    stmt = (
        update(IngestionJob)
        .where(IngestionJob.id == job_id)
        .values(**values)
        .returning(IngestionJob)
    )
    result = await db.execute(stmt)
    return result.scalar_one_or_none()


async def get_ingestion_job_by_task_id(
    db: AsyncSession, task_id: str
) -> Optional[IngestionJob]:
    """
    Fetch an ingestion job by its Celery task ID.

    Args:
        db: Active async database session.
        task_id: Celery task ID string.

    Returns:
        IngestionJob object or None.
    """
    result = await db.execute(
        select(IngestionJob).where(IngestionJob.task_id == task_id)
    )
    return result.scalar_one_or_none()


async def check_source_already_ingested(
    db: AsyncSession, source_url: str
) -> bool:
    """
    Check whether a source URL has already been successfully ingested.

    Used to make seed_documents.py idempotent.

    Args:
        db: Active async database session.
        source_url: The URL or path to check.

    Returns:
        True if a completed ingestion job exists for this source.
    """
    result = await db.execute(
        select(IngestionJob).where(
            IngestionJob.source_url == source_url,
            IngestionJob.status == "completed",
        )
    )
    return result.scalar_one_or_none() is not None
