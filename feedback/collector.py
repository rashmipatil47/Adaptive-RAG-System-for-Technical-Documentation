"""
feedback/collector.py — Save user feedback and trigger reputation updates.
"""

import uuid
from typing import Optional

import structlog
from sqlalchemy.ext.asyncio import AsyncSession

from db.crud import create_feedback
from feedback.aggregator import ReputationAggregator

logger = structlog.get_logger(__name__)


class FeedbackCollector:
    """
    Saves user feedback ratings to PostgreSQL and triggers
    an async reputation score update for the rated sources.
    """

    def __init__(self):
        self._aggregator = ReputationAggregator()

    async def collect(
        self,
        db: AsyncSession,
        query_id: uuid.UUID,
        rating: int,
        comment: Optional[str] = None,
    ) -> dict:
        """
        Save feedback and update source reputation scores.

        Args:
            db: Active database session.
            query_id: The query being rated.
            rating: Integer 1-5.
            comment: Optional free-text comment.

        Returns:
            Dict with feedback_id and updated reputation count.
        """
        feedback = await create_feedback(db, query_id, rating, comment)

        # Trigger reputation update for sources in this query
        updated_count = await self._aggregator.update_reputations(db)

        logger.info(
            "feedback_collected",
            query_id=str(query_id),
            rating=rating,
            reputation_sources_updated=updated_count,
        )

        return {
            "feedback_id": str(feedback.id),
            "query_id": str(query_id),
            "rating": rating,
            "reputation_sources_updated": updated_count,
        }
