"""
db/connection.py — Async PostgreSQL connection management.

Provides:
  - async_engine   : SQLAlchemy async engine (module-level singleton)
  - AsyncSessionLocal: sessionmaker factory
  - get_db()       : FastAPI dependency that yields a session per request
  - init_db()      : creates all tables on startup
"""

from contextlib import asynccontextmanager
from typing import AsyncGenerator

import structlog
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from config import settings
from db.models import Base

logger = structlog.get_logger(__name__)

# --------------------------------------------------------------------------- #
# Engine — one per process, thread-safe
# --------------------------------------------------------------------------- #
async_engine: AsyncEngine = create_async_engine(
    settings.database_url,
    echo=(settings.app_env == "development"),
    pool_size=10,
    max_overflow=20,
    pool_pre_ping=True,
)

# --------------------------------------------------------------------------- #
# Session factory
# --------------------------------------------------------------------------- #
AsyncSessionLocal: async_sessionmaker[AsyncSession] = async_sessionmaker(
    bind=async_engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autocommit=False,
    autoflush=False,
)


# --------------------------------------------------------------------------- #
# FastAPI dependency — yields one session per request, auto-closes on exit
# --------------------------------------------------------------------------- #
async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """
    FastAPI dependency that provides a scoped AsyncSession.

    Usage::

        @router.get("/items")
        async def list_items(db: AsyncSession = Depends(get_db)):
            ...
    """
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


# --------------------------------------------------------------------------- #
# Convenience context manager for use outside FastAPI (scripts, Celery tasks)
# --------------------------------------------------------------------------- #
@asynccontextmanager
async def get_db_context() -> AsyncGenerator[AsyncSession, None]:
    """
    Async context manager for DB access outside request scope.

    Usage::

        async with get_db_context() as db:
            result = await db.execute(...)
    """
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


# --------------------------------------------------------------------------- #
# Table creation (called once on app startup)
# --------------------------------------------------------------------------- #
async def init_db() -> None:
    """
    Create all database tables defined in db/models.py.

    Safe to call multiple times — uses CREATE TABLE IF NOT EXISTS semantics
    via SQLAlchemy's checkfirst behaviour.
    """
    async with async_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("Database tables initialised")


async def close_db() -> None:
    """Dispose the async engine. Called on app shutdown."""
    await async_engine.dispose()
    logger.info("Database engine disposed")
