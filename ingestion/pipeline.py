"""
ingestion/pipeline.py — Main ingestion orchestration pipeline.

Accepts a source (URL, PDF path, GitHub URL, or Markdown path),
loads it with the appropriate loader, chunks it with AdaptiveChunker,
embeds it, and stores it in Qdrant + PostgreSQL.
"""

import uuid
from pathlib import Path
from typing import Optional

import structlog
from langchain_core.documents import Document

from config import settings
from db.connection import get_db_context
from db.crud import check_source_already_ingested, create_ingestion_job, update_ingestion_job
from ingestion.chunkers.adaptive_chunker import AdaptiveChunker
from ingestion.loaders.github_loader import GitHubLoader
from ingestion.loaders.markdown_loader import MarkdownLoader
from ingestion.loaders.pdf_loader import PDFLoader
from ingestion.loaders.web_loader import WebLoader
from retrieval.vector_store import VectorStore

logger = structlog.get_logger(__name__)


class IngestionPipeline:
    """
    Orchestrates the full ingestion flow:
      load → chunk → embed → store in Qdrant → record job in PostgreSQL

    Idempotent: will skip sources that are already marked 'completed'
    in the ingestion_jobs table.
    """

    def __init__(self):
        self._pdf_loader = PDFLoader()
        self._web_loader = WebLoader()
        self._github_loader = GitHubLoader()
        self._markdown_loader = MarkdownLoader()
        self._chunker = AdaptiveChunker(
            collection_name=settings.qdrant_collection_name
        )
        self._vector_store = VectorStore()

    async def ingest_url(
        self,
        url: str,
        job_id: Optional[uuid.UUID] = None,
        force: bool = False,
    ) -> dict:
        """
        Ingest a web page by URL.

        Args:
            url: The web page URL to fetch and index.
            job_id: Existing IngestionJob UUID to update (created if None).
            force: If True, skip the idempotency check and re-ingest.

        Returns:
            Dict with 'chunks_created', 'source', 'status'.
        """
        return await self._run(
            source_url=url,
            source_type="url",
            job_id=job_id,
            force=force,
            loader_fn=self._web_loader.aload,
            loader_kwargs={"url": url},
        )

    async def ingest_pdf(
        self,
        file_path: str,
        source_url: Optional[str] = None,
        job_id: Optional[uuid.UUID] = None,
        force: bool = False,
    ) -> dict:
        """
        Ingest a PDF file from disk.

        Args:
            file_path: Local path to the PDF.
            source_url: Optional original URL if the PDF was downloaded.
            job_id: Existing IngestionJob UUID to update.
            force: Skip idempotency check.

        Returns:
            Dict with ingestion result.
        """
        effective_url = source_url or str(file_path)
        return await self._run(
            source_url=effective_url,
            source_type="pdf",
            job_id=job_id,
            force=force,
            loader_fn=self._pdf_loader.aload,
            loader_kwargs={"file_path": file_path, "source_url": source_url},
        )

    async def ingest_github(
        self,
        repo_url: str,
        job_id: Optional[uuid.UUID] = None,
        force: bool = False,
    ) -> dict:
        """
        Ingest a GitHub repository.

        Args:
            repo_url: HTTPS URL of the GitHub repository.
            job_id: Existing IngestionJob UUID to update.
            force: Skip idempotency check.

        Returns:
            Dict with ingestion result.
        """
        return await self._run(
            source_url=repo_url,
            source_type="github",
            job_id=job_id,
            force=force,
            loader_fn=self._github_loader.aload,
            loader_kwargs={"repo_url": repo_url},
        )

    async def ingest_markdown(
        self,
        file_path: str,
        source_url: Optional[str] = None,
        job_id: Optional[uuid.UUID] = None,
        force: bool = False,
    ) -> dict:
        """
        Ingest a Markdown file from disk.

        Args:
            file_path: Local path to the .md file.
            source_url: Optional canonical URL for this document.
            job_id: Existing IngestionJob UUID to update.
            force: Skip idempotency check.

        Returns:
            Dict with ingestion result.
        """
        effective_url = source_url or str(file_path)
        return await self._run(
            source_url=effective_url,
            source_type="markdown",
            job_id=job_id,
            force=force,
            loader_fn=self._markdown_loader.aload,
            loader_kwargs={"file_path": file_path, "source_url": source_url},
        )

    # ------------------------------------------------------------------ #
    # Core pipeline
    # ------------------------------------------------------------------ #

    async def _run(
        self,
        source_url: str,
        source_type: str,
        job_id: Optional[uuid.UUID],
        force: bool,
        loader_fn,
        loader_kwargs: dict,
    ) -> dict:
        """
        Execute the full load → chunk → embed → store pipeline.

        Args:
            source_url: Canonical URL/path for this document.
            source_type: One of 'url', 'pdf', 'github', 'markdown'.
            job_id: IngestionJob to update (created if None).
            force: Skip idempotency check.
            loader_fn: Async callable that returns list[Document].
            loader_kwargs: Arguments to pass to loader_fn.

        Returns:
            Dict with 'status', 'chunks_created', 'source'.
        """
        async with get_db_context() as db:
            # Idempotency check
            if not force:
                already_done = await check_source_already_ingested(db, source_url)
                if already_done:
                    logger.info("ingestion_skipped_already_done", source=source_url)
                    return {
                        "status": "skipped",
                        "reason": "already_ingested",
                        "source": source_url,
                        "chunks_created": 0,
                    }

            # Create or retrieve the job record
            if job_id is None:
                job = await create_ingestion_job(db, source_type, source_url)
                job_id = job.id
            
            await update_ingestion_job(db, job_id, status="running")

        try:
            # Step 1: Load
            logger.info("ingestion_loading", source=source_url, type=source_type)
            documents: list[Document] = await loader_fn(**loader_kwargs)

            if not documents:
                logger.warning("ingestion_no_documents", source=source_url)
                async with get_db_context() as db:
                    await update_ingestion_job(
                        db, job_id, status="failed",
                        error_message="Loader returned no documents"
                    )
                return {"status": "failed", "reason": "no_documents", "source": source_url}

            # Step 2: Chunk
            logger.info(
                "ingestion_chunking",
                source=source_url,
                input_docs=len(documents),
            )
            chunks = self._chunker.chunk(documents, source_url=source_url)

            if not chunks:
                logger.warning("ingestion_no_chunks", source=source_url)
                async with get_db_context() as db:
                    await update_ingestion_job(
                        db, job_id, status="failed",
                        error_message="Chunker produced no chunks"
                    )
                return {"status": "failed", "reason": "no_chunks", "source": source_url}

            # Step 3: Embed + Store in Qdrant
            logger.info(
                "ingestion_embedding",
                source=source_url,
                chunks=len(chunks),
            )
            await self._vector_store.add_documents(chunks)

            # Step 4: Mark job complete
            async with get_db_context() as db:
                await update_ingestion_job(
                    db,
                    job_id,
                    status="completed",
                    chunks_created=len(chunks),
                )

            logger.info(
                "ingestion_complete",
                source=source_url,
                chunks_created=len(chunks),
            )
            return {
                "status": "completed",
                "source": source_url,
                "chunks_created": len(chunks),
            }

        except Exception as e:
            error_msg = str(e)
            logger.error("ingestion_failed", source=source_url, error=error_msg)
            async with get_db_context() as db:
                await update_ingestion_job(
                    db, job_id, status="failed", error_message=error_msg
                )
            raise
