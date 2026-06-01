"""
api/routes/health.py — Health check endpoint.
"""

import structlog
from fastapi import APIRouter

from api.schemas import HealthResponse

logger = structlog.get_logger(__name__)
router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """
    System health check.

    Checks connectivity to PostgreSQL, Qdrant, and Redis.

    Returns:
        HealthResponse with status of each service.
    """
    services = {}

    # Check PostgreSQL
    try:
        from db.connection import async_engine
        async with async_engine.connect() as conn:
            await conn.execute(__import__("sqlalchemy").text("SELECT 1"))
        services["postgresql"] = "healthy"
    except Exception as e:
        services["postgresql"] = f"unhealthy: {str(e)[:100]}"

    # Check Qdrant
    collection_info = None
    try:
        from retrieval.vector_store import VectorStore
        vs = VectorStore()
        collection_info = vs.collection_info()
        services["qdrant"] = "healthy"
    except Exception as e:
        services["qdrant"] = f"unhealthy: {str(e)[:100]}"

    # Check Redis
    try:
        import redis
        r = redis.from_url(__import__("config").settings.redis_url, socket_timeout=2)
        r.ping()
        services["redis"] = "healthy"
    except Exception as e:
        services["redis"] = f"unhealthy: {str(e)[:100]}"

    overall = "healthy" if all(
        v == "healthy" for v in services.values()
    ) else "degraded"

    return HealthResponse(
        status=overall,
        version="1.0.0",
        services=services,
        collection_info=collection_info,
    )
