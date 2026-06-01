"""
ingestion/tasks.py — Celery tasks for async document ingestion.

All ingestion routes call these tasks so the API thread is never blocked.
Each task runs the IngestionPipeline inside an asyncio event loop.
"""

import asyncio
import uuid
from typing import Optional

import structlog
from celery import Celery

from config import settings

logger = structlog.get_logger(__name__)

# --------------------------------------------------------------------------- #
# Celery app
# --------------------------------------------------------------------------- #
celery_app = Celery(
    "adaptive_rag",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    task_routes={
        "ingestion.tasks.ingest_url_task": {"queue": "ingestion"},
        "ingestion.tasks.ingest_pdf_task": {"queue": "ingestion"},
        "ingestion.tasks.ingest_github_task": {"queue": "ingestion"},
        "ingestion.tasks.ingest_markdown_task": {"queue": "ingestion"},
    },
)


def _run_async(coro):
    """Run an async coroutine from a sync Celery task."""
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


# --------------------------------------------------------------------------- #
# Tasks
# --------------------------------------------------------------------------- #


@celery_app.task(
    bind=True,
    name="ingestion.tasks.ingest_url_task",
    max_retries=3,
    default_retry_delay=60,
)
def ingest_url_task(
    self,
    url: str,
    job_id: Optional[str] = None,
    force: bool = False,
) -> dict:
    """
    Celery task: ingest a web page by URL.

    Args:
        url: The URL to fetch and index.
        job_id: UUID string of the IngestionJob record.
        force: Skip idempotency check.

    Returns:
        Dict with ingestion result from IngestionPipeline.
    """
    from ingestion.pipeline import IngestionPipeline

    logger.info("task_ingest_url_started", url=url, task_id=self.request.id)

    try:
        pipeline = IngestionPipeline()
        result = _run_async(
            pipeline.ingest_url(
                url=url,
                job_id=uuid.UUID(job_id) if job_id else None,
                force=force,
            )
        )
        logger.info("task_ingest_url_done", url=url, result=result)
        return result
    except Exception as exc:
        logger.error("task_ingest_url_failed", url=url, error=str(exc))
        raise self.retry(exc=exc)


@celery_app.task(
    bind=True,
    name="ingestion.tasks.ingest_pdf_task",
    max_retries=3,
    default_retry_delay=60,
)
def ingest_pdf_task(
    self,
    file_path: str,
    source_url: Optional[str] = None,
    job_id: Optional[str] = None,
    force: bool = False,
) -> dict:
    """
    Celery task: ingest a PDF file.

    Args:
        file_path: Local path to the PDF.
        source_url: Optional canonical URL.
        job_id: UUID string of the IngestionJob record.
        force: Skip idempotency check.

    Returns:
        Dict with ingestion result.
    """
    from ingestion.pipeline import IngestionPipeline

    logger.info("task_ingest_pdf_started", file_path=file_path, task_id=self.request.id)

    try:
        pipeline = IngestionPipeline()
        result = _run_async(
            pipeline.ingest_pdf(
                file_path=file_path,
                source_url=source_url,
                job_id=uuid.UUID(job_id) if job_id else None,
                force=force,
            )
        )
        logger.info("task_ingest_pdf_done", file_path=file_path, result=result)
        return result
    except Exception as exc:
        logger.error("task_ingest_pdf_failed", file_path=file_path, error=str(exc))
        raise self.retry(exc=exc)


@celery_app.task(
    bind=True,
    name="ingestion.tasks.ingest_github_task",
    max_retries=2,
    default_retry_delay=120,
    time_limit=600,  # 10 minutes — repos can be large
)
def ingest_github_task(
    self,
    repo_url: str,
    job_id: Optional[str] = None,
    force: bool = False,
) -> dict:
    """
    Celery task: clone and ingest a GitHub repository.

    Args:
        repo_url: HTTPS URL of the GitHub repository.
        job_id: UUID string of the IngestionJob record.
        force: Skip idempotency check.

    Returns:
        Dict with ingestion result.
    """
    from ingestion.pipeline import IngestionPipeline

    logger.info("task_ingest_github_started", repo_url=repo_url, task_id=self.request.id)

    try:
        pipeline = IngestionPipeline()
        result = _run_async(
            pipeline.ingest_github(
                repo_url=repo_url,
                job_id=uuid.UUID(job_id) if job_id else None,
                force=force,
            )
        )
        logger.info("task_ingest_github_done", repo_url=repo_url, result=result)
        return result
    except Exception as exc:
        logger.error("task_ingest_github_failed", repo_url=repo_url, error=str(exc))
        raise self.retry(exc=exc)


@celery_app.task(
    bind=True,
    name="ingestion.tasks.ingest_markdown_task",
    max_retries=3,
    default_retry_delay=60,
)
def ingest_markdown_task(
    self,
    file_path: str,
    source_url: Optional[str] = None,
    job_id: Optional[str] = None,
    force: bool = False,
) -> dict:
    """
    Celery task: ingest a Markdown file.

    Args:
        file_path: Local path to the .md file.
        source_url: Optional canonical URL.
        job_id: UUID string of the IngestionJob record.
        force: Skip idempotency check.

    Returns:
        Dict with ingestion result.
    """
    from ingestion.pipeline import IngestionPipeline

    logger.info(
        "task_ingest_markdown_started", file_path=file_path, task_id=self.request.id
    )

    try:
        pipeline = IngestionPipeline()
        result = _run_async(
            pipeline.ingest_markdown(
                file_path=file_path,
                source_url=source_url,
                job_id=uuid.UUID(job_id) if job_id else None,
                force=force,
            )
        )
        logger.info("task_ingest_markdown_done", file_path=file_path, result=result)
        return result
    except Exception as exc:
        logger.error(
            "task_ingest_markdown_failed", file_path=file_path, error=str(exc)
        )
        raise self.retry(exc=exc)
