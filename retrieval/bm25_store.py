"""
retrieval/bm25_store.py — BM25 sparse retrieval index management.

Maintains an in-memory BM25 index rebuilt from Qdrant on startup
or on explicit refresh calls. BM25 complements dense retrieval
by matching exact keywords that semantic search can miss.
"""

import asyncio
from typing import Optional

import structlog
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from config import settings

logger = structlog.get_logger(__name__)


class BM25Store:
    """
    Manages a BM25 keyword retrieval index over the ingested documents.

    The index is built in-memory from the documents returned by Qdrant.
    Since BM25Retriever (rank_bm25) requires all documents in memory,
    we rebuild it from a Qdrant scroll on startup and after bulk ingestion.

    Thread-safety: the index is replaced atomically; concurrent reads
    during rebuild will use the previous index.
    """

    def __init__(self, k: int = 20):
        """
        Args:
            k: Number of documents to return per BM25 query.
        """
        self.k = k
        self._retriever: Optional[BM25Retriever] = None
        self._doc_count: int = 0

    async def build_from_documents(self, documents: list[Document]) -> None:
        """
        Build the BM25 index from a list of documents.

        Runs in an executor to avoid blocking the event loop during
        tokenisation of a large corpus.

        Args:
            documents: Documents to index (same set as Qdrant collection).
        """
        if not documents:
            logger.warning("bm25_build_empty_documents")
            return

        loop = asyncio.get_event_loop()
        retriever = await loop.run_in_executor(
            None, self._build_retriever, documents
        )
        # Atomic swap
        self._retriever = retriever
        self._doc_count = len(documents)

        logger.info("bm25_index_built", doc_count=self._doc_count)

    async def build_from_qdrant(self) -> None:
        """
        Rebuild the BM25 index by scrolling all documents from Qdrant.

        Called on app startup and after large ingestion batches.
        Uses Qdrant's scroll API to page through all stored points.
        """
        from qdrant_client import QdrantClient
        from qdrant_client.models import ScrollRequest

        logger.info("bm25_rebuilding_from_qdrant")

        client = QdrantClient(
            host=settings.qdrant_host, port=settings.qdrant_port,
            **({"api_key": settings.qdrant_api_key} if settings.qdrant_api_key else {}),
        )

        documents: list[Document] = []
        offset = None

        try:
            while True:
                loop = asyncio.get_event_loop()
                result, next_offset = await loop.run_in_executor(
                    None,
                    lambda: client.scroll(
                        collection_name=settings.qdrant_collection_name,
                        limit=1000,
                        offset=offset,
                        with_payload=True,
                        with_vectors=False,
                    ),
                )

                for point in result:
                    payload = point.payload or {}
                    page_content = payload.get("page_content", "")
                    metadata = {
                        k: v for k, v in payload.items() if k != "page_content"
                    }
                    if page_content:
                        documents.append(
                            Document(page_content=page_content, metadata=metadata)
                        )

                if next_offset is None:
                    break
                offset = next_offset

        except Exception as e:
            logger.error("bm25_qdrant_scroll_failed", error=str(e))
            return

        await self.build_from_documents(documents)

    def retrieve(self, query: str) -> list[Document]:
        """
        Retrieve documents using BM25 keyword matching.

        Args:
            query: Query string.

        Returns:
            List of up to k Document objects.
        """
        if self._retriever is None:
            logger.warning("bm25_index_not_built", query=query)
            return []

        try:
            return self._retriever.invoke(query)
        except Exception as e:
            logger.error("bm25_retrieve_error", error=str(e))
            return []

    async def aretrieve(self, query: str) -> list[Document]:
        """
        Async BM25 retrieval — runs sync retrieve in executor.

        Args:
            query: Query string.

        Returns:
            List of up to k Document objects.
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.retrieve, query)

    @property
    def is_ready(self) -> bool:
        """True if the BM25 index has been built and is ready for queries."""
        return self._retriever is not None

    @property
    def doc_count(self) -> int:
        """Number of documents currently in the BM25 index."""
        return self._doc_count

    def _build_retriever(self, documents: list[Document]) -> BM25Retriever:
        """
        Build a BM25Retriever from documents (CPU-bound, runs in executor).

        Args:
            documents: Documents to index.

        Returns:
            Configured BM25Retriever instance.
        """
        retriever = BM25Retriever.from_documents(documents, k=self.k)
        return retriever
