"""
api/routes/ingest.py — Document ingestion endpoints.

All ingestion is async via Celery tasks — the API returns immediately
with a task_id that can be polled for status.
"""

import uuid

import structlog
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

from api.schemas import IngestGitHubRequest, IngestMarkdownRequest, IngestResponse, IngestStatusResponse, IngestURLRequest
from db.connection import get_db
from db.crud import create_ingestion_job, get_ingestion_job_by_task_id, update_ingestion_job

logger = structlog.get_logger(__name__)
router = APIRouter(prefix="/ingest", tags=["ingest"])


@router.post("/url", response_model=IngestResponse)
async def ingest_url(
    request: IngestURLRequest,
    db: AsyncSession = Depends(get_db),
) -> IngestResponse:
    """
    Ingest a web page by URL (async via Celery).

    The page is fetched, cleaned, chunked, embedded, and stored in Qdrant.
    Returns immediately with a task_id for status polling.

    Args:
        request: IngestURLRequest with url and force flag.
        db: Async database session.

    Returns:
        IngestResponse with task_id and job_id.
    """
    from ingestion.tasks import ingest_url_task

    job = await create_ingestion_job(db, source_type="url", source_url=request.url)

    task = ingest_url_task.delay(
        url=request.url,
        job_id=str(job.id),
        force=request.force,
    )

    await update_ingestion_job(db, job.id, status="pending", task_id=task.id)

    logger.info("ingest_url_dispatched", url=request.url, task_id=task.id)

    return IngestResponse(
        task_id=task.id,
        job_id=str(job.id),
        status="pending",
        message=f"Ingestion queued for {request.url}",
        source=request.url,
    )


@router.post("/pdf", response_model=IngestResponse)
async def ingest_pdf(
    file: UploadFile = File(...),
    source_url: str = Form(default=None),
    force: bool = Form(default=False),
    db: AsyncSession = Depends(get_db),
) -> IngestResponse:
    """
    Upload and ingest a PDF file (async via Celery).

    The file is saved to a temp directory, then processed by Celery.

    Args:
        file: Uploaded PDF file.
        source_url: Optional original URL for the PDF.
        force: Re-ingest even if already indexed.
        db: Async database session.

    Returns:
        IngestResponse with task_id.
    """
    import aiofiles
    import tempfile
    from pathlib import Path
    from ingestion.tasks import ingest_pdf_task

    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files accepted")

    # Save to a temp directory accessible to Celery workers
    tmp_dir = Path(tempfile.gettempdir()) / "rag_uploads"
    tmp_dir.mkdir(exist_ok=True)
    tmp_path = tmp_dir / f"{uuid.uuid4()}_{file.filename}"

    async with aiofiles.open(tmp_path, "wb") as f:
        content = await file.read()
        await f.write(content)

    effective_url = source_url or str(tmp_path)
    job = await create_ingestion_job(db, source_type="pdf", source_url=effective_url)

    task = ingest_pdf_task.delay(
        file_path=str(tmp_path),
        source_url=source_url,
        job_id=str(job.id),
        force=force,
    )

    await update_ingestion_job(db, job.id, status="pending", task_id=task.id)

    logger.info("ingest_pdf_dispatched", filename=file.filename, task_id=task.id)

    return IngestResponse(
        task_id=task.id,
        job_id=str(job.id),
        status="pending",
        message=f"PDF ingestion queued for {file.filename}",
        source=effective_url,
    )


@router.post("/github", response_model=IngestResponse)
async def ingest_github(
    request: IngestGitHubRequest,
    db: AsyncSession = Depends(get_db),
) -> IngestResponse:
    """
    Clone and ingest a GitHub repository (async via Celery).

    Shallow-clones the repo, extracts all supported file types,
    chunks code with language-aware splitting, and stores in Qdrant.

    Args:
        request: IngestGitHubRequest with repo_url.
        db: Async database session.

    Returns:
        IngestResponse with task_id.
    """
    from ingestion.tasks import ingest_github_task

    job = await create_ingestion_job(db, source_type="github", source_url=request.repo_url)

    task = ingest_github_task.delay(
        repo_url=request.repo_url,
        job_id=str(job.id),
        force=request.force,
    )

    await update_ingestion_job(db, job.id, status="pending", task_id=task.id)

    logger.info("ingest_github_dispatched", repo_url=request.repo_url, task_id=task.id)

    return IngestResponse(
        task_id=task.id,
        job_id=str(job.id),
        status="pending",
        message=f"GitHub ingestion queued for {request.repo_url}",
        source=request.repo_url,
    )


@router.post("/markdown", response_model=IngestResponse)
async def ingest_markdown(
    file: UploadFile = File(...),
    source_url: str = Form(default=None),
    force: bool = Form(default=False),
    db: AsyncSession = Depends(get_db),
) -> IngestResponse:
    """
    Upload and ingest a Markdown file (async via Celery).

    Args:
        file: Uploaded .md file.
        source_url: Optional canonical URL for this document.
        force: Re-ingest even if already indexed.
        db: Async database session.

    Returns:
        IngestResponse with task_id.
    """
    import aiofiles
    import tempfile
    from pathlib import Path
    from ingestion.tasks import ingest_markdown_task

    if not (file.filename.endswith(".md") or file.filename.endswith(".markdown")):
        raise HTTPException(status_code=400, detail="Only Markdown files accepted")

    tmp_dir = Path(tempfile.gettempdir()) / "rag_uploads"
    tmp_dir.mkdir(exist_ok=True)
    tmp_path = tmp_dir / f"{uuid.uuid4()}_{file.filename}"

    async with aiofiles.open(tmp_path, "wb") as f:
        content = await file.read()
        await f.write(content)

    effective_url = source_url or str(tmp_path)
    job = await create_ingestion_job(db, source_type="markdown", source_url=effective_url)

    task = ingest_markdown_task.delay(
        file_path=str(tmp_path),
        source_url=source_url,
        job_id=str(job.id),
        force=force,
    )

    await update_ingestion_job(db, job.id, status="pending", task_id=task.id)

    logger.info("ingest_markdown_dispatched", filename=file.filename, task_id=task.id)

    return IngestResponse(
        task_id=task.id,
        job_id=str(job.id),
        status="pending",
        message=f"Markdown ingestion queued for {file.filename}",
        source=effective_url,
    )


@router.get("/status/{task_id}", response_model=IngestStatusResponse)
async def get_ingest_status(
    task_id: str,
    db: AsyncSession = Depends(get_db),
) -> IngestStatusResponse:
    """
    Check the status of an ingestion task.

    Args:
        task_id: Celery task ID returned by any ingest endpoint.
        db: Async database session.

    Returns:
        IngestStatusResponse with current status and results.

    Raises:
        404 if task_id not found.
    """
    from celery.result import AsyncResult
    from ingestion.tasks import celery_app

    # Check Celery task state
    celery_result = AsyncResult(task_id, app=celery_app)

    # Also check DB record
    job = await get_ingestion_job_by_task_id(db, task_id)

    if not job and celery_result.state == "PENDING":
        raise HTTPException(status_code=404, detail="Task not found")

    # Sync Celery state to DB if task has completed
    if job and celery_result.state in ("SUCCESS", "FAILURE"):
        new_status = "completed" if celery_result.state == "SUCCESS" else "failed"
        if job.status != new_status:
            error_msg = str(celery_result.result) if celery_result.state == "FAILURE" else None
            chunks = celery_result.result.get("chunks_created") if celery_result.state == "SUCCESS" else None
            await update_ingestion_job(
                db, job.id, status=new_status,
                chunks_created=chunks,
                error_message=error_msg,
            )
            await db.refresh(job)

    return IngestStatusResponse(
        task_id=task_id,
        job_id=str(job.id) if job else None,
        status=job.status if job else celery_result.state.lower(),
        source_type=job.source_type if job else None,
        source_url=job.source_url if job else None,
        chunks_created=job.chunks_created if job else None,
        error_message=job.error_message if job else None,
        created_at=job.created_at if job else None,
        completed_at=job.completed_at if job else None,
    )
