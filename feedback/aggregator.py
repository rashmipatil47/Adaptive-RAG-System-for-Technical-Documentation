"""
feedback/aggregator.py — Compute and persist source reputation scores.

Runs after each feedback submission and on a scheduled basis.
The computed scores are read by FeedbackAwareReranker at query time.
"""

import structlog
from sqlalchemy.ext.asyncio import AsyncSession

from config import settings
from db.crud import compute_source_reputation_from_feedback, upsert_source_reputation

logger = structlog.get_logger(__name__)


class ReputationAggregator:
    """
    Aggregates user feedback ratings into per-source reputation scores.

    Queries the last N days of feedback, computes average ratings grouped
    by source URL, and writes them to the source_reputation table.

    These scores are then read by FeedbackAwareReranker to boost or
    penalise sources in the reranking step.
    """

    async def update_reputations(
        self, db: AsyncSession, lookback_days: Optional[int] = None
    ) -> int:
        """
        Recompute and persist reputation scores for all rated sources.

        Steps:
          1. JOIN feedback → queries → retrieved_sources (JSONB)
          2. GROUP BY source_url, compute AVG(rating) and COUNT(*)
          3. UPSERT into source_reputation table
          4. Return number of sources updated

        Args:
            db: Active database session.
            lookback_days: Days of feedback to include. Defaults to settings value.

        Returns:
            Number of source reputation records updated.
        """
        days = lookback_days or settings.reputation_lookback_days

        rows = await compute_source_reputation_from_feedback(db, lookback_days=days)

        if not rows:
            logger.info("reputation_aggregator_no_data", lookback_days=days)
            return 0

        updated = 0
        for row in rows:
            await upsert_source_reputation(
                db,
                source_url=row["source_url"],
                avg_rating=row["avg_rating"],
                total_ratings=row["total_ratings"],
            )
            updated += 1

        logger.info(
            "reputation_aggregator_complete",
            sources_updated=updated,
            lookback_days=days,
        )
        return updated


# Allow Optional import at module level
from typing import Optional
