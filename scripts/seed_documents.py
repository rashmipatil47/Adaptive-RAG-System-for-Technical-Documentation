"""
scripts/seed_documents.py — Idempotent document seeder.

Runs on startup and ingests a curated set of technical documents.
Skips any source that's already been successfully ingested.

Add your own sources to SEED_SOURCES below.
"""

import asyncio
import structlog

logger = structlog.get_logger(__name__)

# Edit this list to seed different documents
SEED_SOURCES = [
    {
        "type": "url",
        "url": "https://docs.python.org/3/library/asyncio.html",
        "description": "Python asyncio documentation",
    },
    {
        "type": "url",
        "url": "https://fastapi.tiangolo.com/tutorial/",
        "description": "FastAPI tutorial",
    },
    {
        "type": "url",
        "url": "https://python.langchain.com/docs/introduction/",
        "description": "LangChain introduction docs",
    },
    {
        "type": "url",
        "url": "https://qdrant.tech/documentation/concepts/",
        "description": "Qdrant vector database concepts",
    },
    {
        "type": "url",
        "url": "https://docs.cohere.com/reference/rerank",
        "description": "Cohere Rerank API documentation",
    },
]


async def seed_documents() -> bool:
    """
    Ingest all SEED_SOURCES that haven't been ingested yet.

    Returns:
        True if any new documents were ingested (caller should rebuild BM25).
        False if all sources were already ingested.
    """
    from db.connection import get_db_context
    from db.crud import check_source_already_ingested
    from ingestion.pipeline import IngestionPipeline

    pipeline = IngestionPipeline()
    any_new = False

    for source in SEED_SOURCES:
        url = source["url"]

        async with get_db_context() as db:
            already_done = await check_source_already_ingested(db, url)

        if already_done:
            logger.debug("seed_skip_already_ingested", url=url)
            continue

        logger.info("seed_ingesting", url=url, description=source["description"])

        try:
            result = await pipeline.ingest_url(url=url, force=False)
            if result["status"] == "completed":
                logger.info(
                    "seed_ingested",
                    url=url,
                    chunks=result["chunks_created"],
                )
                any_new = True
            else:
                logger.warning("seed_skipped", url=url, status=result["status"])
        except Exception as e:
            logger.error("seed_failed", url=url, error=str(e))

    return any_new


if __name__ == "__main__":
    asyncio.run(seed_documents())
