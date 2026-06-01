"""
retrieval/reranker.py — Feedback-aware reranker.

This is the core differentiator of the adaptive learning system.

Two-stage reranking:
  1. Cohere Rerank: semantic relevance scoring (0-1)
  2. Feedback boost: historical user ratings per source (1-5 normalised to 0-1)

Final score = cohere_score * 0.7 + feedback_boost * 0.3

The feedback boost is read from the source_reputation table in PostgreSQL.
A 5-minute TTL in-memory cache avoids a DB round-trip on every rerank call.

Sources with no rating history get a neutral boost of 0.5 (equivalent to
a 3.0/5.0 rating — neither boosted nor penalised).
"""

import asyncio
import time
from typing import Optional

import cohere
import structlog
from langchain_core.documents import Document

from config import settings

logger = structlog.get_logger(__name__)

# Neutral boost value for sources with no rating history (maps 3.0/5.0 → 0.5)
_NEUTRAL_BOOST = 0.5

# Cache TTL in seconds — reputation scores refreshed every 5 minutes
_CACHE_TTL_SECONDS = 300


def _normalise_rating(avg_rating: float) -> float:
    """
    Normalise a 1-5 average rating to a 0-1 boost value.

    Uses min-max normalisation: (rating - 1) / (5 - 1)
    Results:
      1.0 → 0.00 (worst, penalised)
      3.0 → 0.50 (neutral)
      5.0 → 1.00 (best, boosted)

    Args:
        avg_rating: Average user rating between 1 and 5.

    Returns:
        Normalised boost value between 0 and 1.
    """
    return max(0.0, min(1.0, (avg_rating - 1.0) / 4.0))


class FeedbackAwareReranker:
    """
    Reranks retrieved documents using Cohere relevance scores boosted
    by historical user feedback ratings per source.

    The formula keeps Cohere as the dominant signal (70%) while allowing
    consistently well-rated sources to gain a meaningful edge (30%).
    This prevents noisy single ratings from dominating while still
    rewarding consistently good sources over time.
    """

    def __init__(self):
        self._cohere_client = cohere.Client(api_key=settings.cohere_api_key)
        # In-memory reputation cache: {source_url: (avg_rating, timestamp)}
        self._reputation_cache: dict[str, tuple[float, float]] = {}
        self._cache_built_at: float = 0.0
        self._cache_lock = asyncio.Lock()

    async def rerank(
        self,
        query: str,
        documents: list[Document],
        top_n: Optional[int] = None,
    ) -> list[Document]:
        """
        Rerank documents using Cohere + feedback boost.

        Steps:
          1. Call Cohere Rerank to score all documents by semantic relevance.
          2. Load source reputation scores from cache (or DB).
          3. Compute final_score = cohere * 0.7 + feedback * 0.3.
          4. Sort by final_score descending.
          5. Return top_n documents.

        Args:
            query: The original user query.
            documents: Documents to rerank (typically 20-40 from hybrid retrieval).
            top_n: How many to return. Defaults to settings.rerank_top_n.

        Returns:
            Top N documents sorted by final score, highest first.
        """
        top_n = top_n or settings.rerank_top_n

        if not documents:
            return []

        # Step 1: Cohere reranking
        cohere_scored = await self._cohere_rerank(query, documents)

        if not cohere_scored:
            logger.warning("cohere_rerank_returned_empty", query=query[:80])
            return documents[:top_n]

        # Step 2: Load reputation scores
        source_urls = list({
            doc.metadata.get("source_url", doc.metadata.get("source", ""))
            for doc, _ in cohere_scored
        })
        reputation_scores = await self._get_reputation_scores(source_urls)

        # Step 3: Compute blended scores
        blended: list[tuple[Document, float, float, float]] = []

        for doc, cohere_score in cohere_scored:
            source_url = doc.metadata.get(
                "source_url", doc.metadata.get("source", "")
            )
            avg_rating = reputation_scores.get(source_url, 3.0)
            feedback_boost = _normalise_rating(avg_rating)

            final_score = (
                settings.cohere_score_weight * cohere_score
                + settings.feedback_boost_weight * feedback_boost
            )

            blended.append((doc, final_score, cohere_score, feedback_boost))

            logger.debug(
                "rerank_score",
                source=source_url[-60:] if source_url else "",
                cohere=round(cohere_score, 3),
                feedback_boost=round(feedback_boost, 3),
                final=round(final_score, 3),
                avg_rating=round(avg_rating, 2),
            )

        # Step 4: Sort by final score
        blended.sort(key=lambda x: x[1], reverse=True)

        # Step 5: Annotate docs with scores and return top N
        results: list[Document] = []
        for doc, final_score, cohere_score, feedback_boost in blended[:top_n]:
            doc.metadata["rerank_final_score"] = round(final_score, 4)
            doc.metadata["rerank_cohere_score"] = round(cohere_score, 4)
            doc.metadata["rerank_feedback_boost"] = round(feedback_boost, 4)
            results.append(doc)

        logger.info(
            "rerank_complete",
            query=query[:80],
            input_docs=len(documents),
            output_docs=len(results),
            top_score=round(blended[0][1], 3) if blended else 0,
        )
        return results

    async def _cohere_rerank(
        self, query: str, documents: list[Document]
    ) -> list[tuple[Document, float]]:
        """
        Call Cohere's rerank endpoint and return (document, relevance_score) pairs.

        Cohere scores are normalised to 0-1 (they already are in v3 API).

        Args:
            query: User query string.
            documents: Documents to rerank.

        Returns:
            List of (Document, score) tuples, sorted by score descending.
        """
        texts = [doc.page_content for doc in documents]

        try:
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None,
                lambda: self._cohere_client.rerank(
                    model="rerank-english-v3.0",
                    query=query,
                    documents=texts,
                    top_n=len(documents),  # Score all, we'll filter after boost
                    return_documents=False,
                ),
            )
        except Exception as e:
            logger.error("cohere_rerank_error", error=str(e))
            # Fall back: return all documents with equal scores
            return [(doc, 0.5) for doc in documents]

        # Map Cohere result indices back to original documents
        scored: list[tuple[Document, float]] = []
        for result in response.results:
            doc = documents[result.index]
            score = result.relevance_score
            scored.append((doc, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    async def _get_reputation_scores(
        self, source_urls: list[str]
    ) -> dict[str, float]:
        """
        Return avg_rating for each source URL from cache or database.

        Cache has a 5-minute TTL. On cache miss or expiry, queries PostgreSQL
        via get_source_reputations_by_urls and rebuilds the cache.

        Args:
            source_urls: List of unique source URLs from the retrieved documents.

        Returns:
            Dict mapping source_url → avg_rating (default 3.0 for unknowns).
        """
        now = time.monotonic()

        # Check if cache is fresh enough (within TTL)
        cache_age = now - self._cache_built_at
        if cache_age < _CACHE_TTL_SECONDS and self._reputation_cache:
            # Cache hit — serve from memory
            scores = {}
            for url in source_urls:
                scores[url] = self._reputation_cache.get(url, 3.0)
            return scores

        # Cache expired or empty — rebuild from DB
        async with self._cache_lock:
            # Double-check after acquiring lock (another task may have rebuilt)
            cache_age = now - self._cache_built_at
            if cache_age < _CACHE_TTL_SECONDS and self._reputation_cache:
                scores = {}
                for url in source_urls:
                    scores[url] = self._reputation_cache.get(url, 3.0)
                return scores

            try:
                from db.connection import get_db_context
                from db.crud import get_all_source_reputations

                async with get_db_context() as db:
                    all_reputations = await get_all_source_reputations(
                        db, lookback_days=settings.reputation_lookback_days
                    )

                # Rebuild cache
                new_cache = {r.source_url: r.avg_rating for r in all_reputations}
                self._reputation_cache = new_cache
                self._cache_built_at = time.monotonic()

                logger.debug(
                    "reputation_cache_rebuilt",
                    sources_cached=len(new_cache),
                )

            except Exception as e:
                logger.error("reputation_cache_rebuild_failed", error=str(e))
                # Return neutral scores on DB failure — don't crash reranking
                return {url: 3.0 for url in source_urls}

        # Return scores for requested URLs
        return {
            url: self._reputation_cache.get(url, 3.0)
            for url in source_urls
        }
