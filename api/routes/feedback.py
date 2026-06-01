"""
api/routes/feedback.py — Feedback collection endpoint.
"""

import uuid

import structlog
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from api.schemas import FeedbackRequest, FeedbackResponse
from db.connection import get_db
from db.crud import get_query
from feedback.collector import FeedbackCollector

logger = structlog.get_logger(__name__)
router = APIRouter(prefix="/feedback", tags=["feedback"])

_collector = FeedbackCollector()


@router.post("/{query_id}", response_model=FeedbackResponse)
async def submit_feedback(
    query_id: uuid.UUID,
    request: FeedbackRequest,
    db: AsyncSession = Depends(get_db),
) -> FeedbackResponse:
    """
    Submit a rating for a query response.

    Saves the rating to PostgreSQL and immediately recomputes source
    reputation scores. The updated scores affect reranking for all
    subsequent queries from these sources.

    Args:
        query_id: UUID of the query being rated.
        request: FeedbackRequest with rating (1-5) and optional comment.
        db: Async database session.

    Returns:
        FeedbackResponse confirming the rating was saved.

    Raises:
        404 if query not found.
    """
    # Verify the query exists
    query = await get_query(db, query_id)
    if not query:
        raise HTTPException(status_code=404, detail="Query not found")

    result = await _collector.collect(
        db=db,
        query_id=query_id,
        rating=request.rating,
        comment=request.comment,
    )

    logger.info(
        "feedback_submitted",
        query_id=str(query_id),
        rating=request.rating,
    )

    return FeedbackResponse(
        feedback_id=result["feedback_id"],
        query_id=result["query_id"],
        rating=result["rating"],
        reputation_sources_updated=result["reputation_sources_updated"],
        message=(
            f"Thank you for your rating. "
            f"{result['reputation_sources_updated']} source reputation scores updated."
        ),
    )
