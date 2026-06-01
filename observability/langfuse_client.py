"""
observability/langfuse_client.py — Langfuse tracing setup and helpers.

Every query, retrieval step, generation call, and evaluation is traced
in Langfuse for cost monitoring, latency analysis, and quality scoring.
"""

from functools import lru_cache
from typing import Optional

import structlog

from config import settings

logger = structlog.get_logger(__name__)


@lru_cache(maxsize=1)
def get_langfuse_client():
    """
    Return a cached Langfuse client instance.

    Returns None if Langfuse keys are not configured (e.g., local dev
    without Langfuse account).

    Returns:
        Langfuse client or None.
    """
    if not settings.langfuse_public_key or not settings.langfuse_secret_key:
        logger.warning("langfuse_not_configured_tracing_disabled")
        return None

    try:
        from langfuse import Langfuse

        client = Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_host,
        )
        logger.info("langfuse_client_initialised", host=settings.langfuse_host)
        return client
    except Exception as e:
        logger.error("langfuse_init_failed", error=str(e))
        return None


def get_callback_handler(trace_name: str, metadata: Optional[dict] = None):
    """
    Create a Langfuse callback handler for use with LangChain chains.

    Attach this to any LangChain chain invoke call to get automatic
    tracing of LLM calls, token counts, and latencies.

    Args:
        trace_name: Human-readable name for this trace (e.g. 'rag_query').
        metadata: Optional dict of additional metadata to attach to the trace.

    Returns:
        LangfuseCallbackHandler or None if Langfuse is not configured.

    Usage::

        handler = get_callback_handler("rag_query", {"user_id": "abc"})
        response = await chain.ainvoke(inputs, config={"callbacks": [handler]})
    """
    client = get_langfuse_client()
    if client is None:
        return None

    try:
        from langfuse.callback import CallbackHandler

        return CallbackHandler(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_host,
            trace_name=trace_name,
            metadata=metadata or {},
        )
    except Exception as e:
        logger.error("langfuse_callback_handler_failed", error=str(e))
        return None


def log_agent_execution(
    trace_id: str,
    agent_name: str,
    tokens: int,
    latency_ms: int,
    output: Optional[str] = None,
) -> None:
    """
    Log a single agent/node execution as a Langfuse span.

    Args:
        trace_id: Parent trace ID to attach this span to.
        agent_name: Name of the agent/node that ran.
        tokens: Tokens consumed by this agent.
        latency_ms: Wall-clock time in milliseconds.
        output: Optional truncated output string for the span.
    """
    client = get_langfuse_client()
    if client is None:
        return

    try:
        trace = client.trace(id=trace_id)
        trace.span(
            name=agent_name,
            metadata={
                "tokens": tokens,
                "latency_ms": latency_ms,
            },
            output=output[:500] if output else None,
        )
    except Exception as e:
        logger.error("langfuse_log_agent_error", agent=agent_name, error=str(e))


def score_investigation(
    trace_id: str,
    score: float,
    comment: Optional[str] = None,
) -> None:
    """
    Attach a quality score to a Langfuse trace.

    Used to log self-evaluation scores, user ratings, etc.

    Args:
        trace_id: The trace to score.
        score: Numeric score (0-1 for faithfulness, 1-5 for user rating).
        comment: Optional explanation of the score.
    """
    client = get_langfuse_client()
    if client is None:
        return

    try:
        client.score(
            trace_id=trace_id,
            name="quality_score",
            value=score,
            comment=comment,
        )
    except Exception as e:
        logger.error("langfuse_score_error", trace_id=trace_id, error=str(e))


def log_cost(
    trace_id: str,
    input_tokens: int,
    output_tokens: int,
    model: str,
) -> None:
    """
    Log token costs to a Langfuse trace for cost tracking.

    Langfuse calculates actual cost based on model pricing.

    Args:
        trace_id: The trace to attach cost data to.
        input_tokens: Number of input/prompt tokens.
        output_tokens: Number of output/completion tokens.
        model: Model identifier string (e.g. 'claude-sonnet-4-20250514').
    """
    client = get_langfuse_client()
    if client is None:
        return

    try:
        trace = client.trace(id=trace_id)
        trace.generation(
            name="llm_call",
            model=model,
            usage={
                "input": input_tokens,
                "output": output_tokens,
                "total": input_tokens + output_tokens,
            },
        )
    except Exception as e:
        logger.error("langfuse_log_cost_error", trace_id=trace_id, error=str(e))


def create_trace(name: str, metadata: Optional[dict] = None) -> Optional[str]:
    """
    Create a new Langfuse trace and return its ID.

    Args:
        name: Trace name (e.g. 'rag_pipeline').
        metadata: Optional metadata dict.

    Returns:
        Trace ID string or None if Langfuse unavailable.
    """
    client = get_langfuse_client()
    if client is None:
        return None

    try:
        trace = client.trace(name=name, metadata=metadata or {})
        return trace.id
    except Exception as e:
        logger.error("langfuse_create_trace_error", error=str(e))
        return None
