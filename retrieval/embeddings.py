"""
retrieval/embeddings.py — Embedding model wrapper.

Provides a singleton HuggingFace embedding model and convenience
functions for embedding queries and documents.
"""

from functools import lru_cache
from typing import Union

import structlog
from langchain_community.embeddings import HuggingFaceEmbeddings

from config import settings

logger = structlog.get_logger(__name__)


@lru_cache(maxsize=1)
def get_embedding_model() -> HuggingFaceEmbeddings:
    """
    Return a cached singleton HuggingFaceEmbeddings model.

    Downloads the model on first call; subsequent calls return cached instance.
    The model runs locally — no API key required.

    Returns:
        HuggingFaceEmbeddings instance configured with settings.embedding_model.
    """
    logger.info("loading_embedding_model", model=settings.embedding_model)
    model = HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    logger.info("embedding_model_loaded", model=settings.embedding_model)
    return model


async def embed_query(text: str) -> list[float]:
    """
    Embed a single query string.

    Runs in an executor to avoid blocking the async event loop
    during the CPU-bound embedding computation.

    Args:
        text: Query string to embed.

    Returns:
        Embedding vector as a list of floats.
    """
    import asyncio

    model = get_embedding_model()
    loop = asyncio.get_event_loop()
    embedding = await loop.run_in_executor(
        None, model.embed_query, text
    )
    return embedding


async def embed_documents(texts: list[str]) -> list[list[float]]:
    """
    Embed a list of document strings.

    Args:
        texts: List of text strings to embed.

    Returns:
        List of embedding vectors.
    """
    import asyncio

    model = get_embedding_model()
    loop = asyncio.get_event_loop()
    embeddings = await loop.run_in_executor(
        None, model.embed_documents, texts
    )
    return embeddings
