"""
api/routes/query.py — Query endpoints.

POST /query         — answer a question
GET  /query/{id}    — retrieve stored query + response
POST /query/stream  — SSE streaming response
"""

import uuid
from typing import Optional

import structlog
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from api.schemas import QueryRequest, QueryResponse, StoredQueryResponse
from db.connection import get_db
from db.crud import create_query, get_query, list_queries, update_query
from generation.generator import RAGGenerator
from observability.langfuse_client import create_trace, get_callback_handler

logger = structlog.get_logger(__name__)
router = APIRouter(prefix="/query", tags=["query"])

# Module-level generator — reuses the same retriever and model instances
_generator = RAGGenerator()


@router.post("", response_model=QueryResponse)
async def create_query_endpoint(
    request: QueryRequest,
    db: AsyncSession = Depends(get_db),
) -> QueryResponse:
    """
    Answer a question using the RAG pipeline.

    1. Creates a query record in PostgreSQL
    2. Runs hybrid retrieval (HyDE + MultiQuery + BM25)
    3. Generates answer with Claude
    4. Self-evaluates faithfulness (retries if below threshold)
    5. Builds sentence-level citations
    6. Updates query record with answer and metadata
    7. Returns full response

    Args:
        request: QueryRequest with question, collection, and strategy settings.
        db: Async database session.

    Returns:
        QueryResponse with answer, citations, confidence, and latency.
    """
    # Create the DB record first (so we have the query_id)
    query_record = await create_query(
        db,
        question=request.question,
        retrieval_strategy=request.strategy,
        hyde_enabled=request.hyde_enabled,
    )

    trace_id = create_trace(
        "rag_query",
        metadata={
            "query_id": str(query_record.id),
            "strategy": request.strategy,
            "hyde_enabled": request.hyde_enabled,
        },
    )

    try:
        result = await _generator.generate(
            question=request.question,
            query_id=query_record.id,
            hyde_enabled=request.hyde_enabled,
            strategy=request.strategy,
        )
    except Exception as e:
        logger.error("query_generation_failed", error=str(e))
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")

    # Persist the answer back to the query record
    sources_list = result.sources_used or []
    await update_query(
        db,
        query_id=query_record.id,
        answer=result.answer,
        confidence_score=result.confidence_score,
        retrieved_sources=sources_list,
        tokens_used=result.tokens_used,
        latency_ms=result.latency_ms,
        faithfulness_score=result.faithfulness_score,
    )

    logger.info(
        "query_answered",
        query_id=str(query_record.id),
        latency_ms=result.latency_ms,
        faithfulness=result.faithfulness_score,
    )

    return QueryResponse(
        query_id=result.query_id,
        question=result.question,
        answer=result.answer,
        confidence_score=result.confidence_score,
        faithfulness_score=result.faithfulness_score,
        citations=[c if isinstance(c, dict) else c.model_dump() for c in result.citations],
        unique_sources=result.unique_sources,
        sources_used=result.sources_used,
        tokens_used=result.tokens_used,
        latency_ms=result.latency_ms,
        retrieval_strategy=result.retrieval_strategy,
        hyde_enabled=result.hyde_enabled,
    )


@router.get("/{query_id}", response_model=StoredQueryResponse)
async def get_query_endpoint(
    query_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
) -> StoredQueryResponse:
    """
    Retrieve a stored query and its response by ID.

    Args:
        query_id: UUID of the query.
        db: Async database session.

    Returns:
        StoredQueryResponse with query, answer, and feedback summary.

    Raises:
        404 if query not found.
    """
    record = await get_query(db, query_id)
    if not record:
        raise HTTPException(status_code=404, detail="Query not found")

    feedbacks = record.feedbacks or []
    avg_rating = (
        sum(f.rating for f in feedbacks) / len(feedbacks)
        if feedbacks
        else None
    )

    return StoredQueryResponse(
        query_id=record.id,
        question=record.question,
        answer=record.answer,
        confidence_score=record.confidence_score,
        faithfulness_score=record.faithfulness_score,
        retrieved_sources=record.retrieved_sources,
        tokens_used=record.tokens_used,
        latency_ms=record.latency_ms,
        retrieval_strategy=record.retrieval_strategy,
        hyde_enabled=record.hyde_enabled,
        created_at=record.created_at,
        feedback_count=len(feedbacks),
        avg_rating=avg_rating,
    )


@router.get("", response_model=list[StoredQueryResponse])
async def list_queries_endpoint(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: AsyncSession = Depends(get_db),
) -> list[StoredQueryResponse]:
    """
    List recent queries with pagination.

    Args:
        limit: Max records to return (1-100).
        offset: Records to skip.
        db: Async database session.

    Returns:
        List of StoredQueryResponse objects, newest first.
    """
    records = await list_queries(db, limit=limit, offset=offset)
    results = []
    for record in records:
        feedbacks = record.feedbacks or []
        avg_rating = (
            sum(f.rating for f in feedbacks) / len(feedbacks)
            if feedbacks
            else None
        )
        results.append(
            StoredQueryResponse(
                query_id=record.id,
                question=record.question,
                answer=record.answer,
                confidence_score=record.confidence_score,
                faithfulness_score=record.faithfulness_score,
                retrieved_sources=record.retrieved_sources,
                tokens_used=record.tokens_used,
                latency_ms=record.latency_ms,
                retrieval_strategy=record.retrieval_strategy,
                hyde_enabled=record.hyde_enabled,
                created_at=record.created_at,
                feedback_count=len(feedbacks),
                avg_rating=avg_rating,
            )
        )
    return results


@router.post("/stream")
async def stream_query_endpoint(
    request: QueryRequest,
    db: AsyncSession = Depends(get_db),
) -> StreamingResponse:
    """
    Stream a query response as Server-Sent Events.

    Events emitted:
      - {"event": "start", "query_id": "..."}
      - {"event": "answer_start"}
      - {"event": "token", "text": "..."}  (repeated per token)
      - {"event": "answer_end"}
      - {"event": "sources", "data": [...]}
      - {"event": "done"}

    Args:
        request: QueryRequest.
        db: Async database session.

    Returns:
        StreamingResponse with text/event-stream content type.
    """
    # Create DB record
    query_record = await create_query(
        db,
        question=request.question,
        retrieval_strategy=request.strategy,
        hyde_enabled=request.hyde_enabled,
    )

    async def event_stream():
        async for chunk in _generator.stream_generate(
            question=request.question,
            query_id=query_record.id,
            hyde_enabled=request.hyde_enabled,
        ):
            yield chunk

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
