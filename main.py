"""
main.py — FastAPI application entry point.

Handles:
  - App lifecycle (startup / shutdown)
  - Router registration
  - BM25 index rebuild on startup
  - Auto-ingest seed documents on startup (idempotent)
  - Structured logging configuration
"""

import structlog
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from config import settings


# =========================================================================== #
# Logging
# =========================================================================== #

structlog.configure(
    processors=[
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.dev.ConsoleRenderer() if settings.debug else structlog.processors.JSONRenderer(),
    ],
    wrapper_class=structlog.make_filtering_bound_logger(
        logging.DEBUG if settings.debug else logging.INFO
    ),
    context_class=dict,
    logger_factory=structlog.PrintLoggerFactory(),
)

logger = structlog.get_logger(__name__)


# =========================================================================== #
# Lifespan
# =========================================================================== #

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan handler.

    Startup:
      1. Run DB migrations (create tables if not exist)
      2. Rebuild BM25 index from Qdrant
      3. Seed default documents (idempotent)

    Shutdown:
      - Close Snowflake connection if active
    """
    logger.info("adaptive_rag_starting", version="1.0.0")

    # Step 1: Initialise database tables
    from db.connection import init_db
    await init_db()
    logger.info("database_initialised")

    # Step 2: Rebuild BM25 index from Qdrant
    try:
        from retrieval.bm25_store import BM25Store
        bm25 = BM25Store(k=settings.sparse_retrieval_k)
        await bm25.build_from_qdrant()
        # Store on app state for access in routes
        app.state.bm25_store = bm25
        logger.info("bm25_index_ready", doc_count=bm25.doc_count)
    except Exception as e:
        logger.warning("bm25_index_build_failed", error=str(e))
        from retrieval.bm25_store import BM25Store
        app.state.bm25_store = BM25Store()

    # Step 3: Seed default documents (idempotent — skips already-ingested sources)
    try:
        from scripts.seed_documents import seed_documents
        seeded = await seed_documents()
        if seeded:
            # Rebuild BM25 after seeding new documents
            await app.state.bm25_store.build_from_qdrant()
            logger.info("bm25_rebuilt_after_seed")
    except Exception as e:
        logger.warning("seed_documents_failed", error=str(e))

    logger.info("adaptive_rag_ready")
    yield

    # Shutdown
    logger.info("adaptive_rag_shutting_down")
    try:
        from analytics.snowflake_client import SnowflakeClient
        if settings.snowflake_enabled:
            SnowflakeClient().close()
    except Exception:
        pass
    logger.info("adaptive_rag_stopped")


# =========================================================================== #
# App
# =========================================================================== #

app = FastAPI(
    title="Adaptive Learning RAG System",
    description=(
        "Production-grade RAG system where user feedback ratings "
        "continuously improve retrieval quality via feedback-aware reranking."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS — allow all origins in development; restrict in production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if settings.debug else settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================================================================== #
# Routers
# =========================================================================== #

from api.routes.query import router as query_router
from api.routes.ingest import router as ingest_router
from api.routes.feedback import router as feedback_router
from api.routes.health import router as health_router

app.include_router(query_router)
app.include_router(ingest_router)
app.include_router(feedback_router)
app.include_router(health_router)


# =========================================================================== #
# Root
# =========================================================================== #

@app.get("/", tags=["root"])
async def root():
    return {
        "service": "Adaptive Learning RAG System",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
    }
