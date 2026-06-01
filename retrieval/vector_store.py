"""
retrieval/vector_store.py — Qdrant vector store operations.

Wraps QdrantClient with collection management, document upsert,
and similarity search methods used by the retrieval pipeline.
"""

import uuid
from typing import Optional

import structlog
from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, AsyncQdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

from config import settings
from retrieval.embeddings import get_embedding_model, embed_query

logger = structlog.get_logger(__name__)


def _build_qdrant_client() -> QdrantClient:
    """Build a synchronous Qdrant client from settings."""
    if settings.qdrant_api_key:
        return QdrantClient(
            host=settings.qdrant_host,
            port=settings.qdrant_port,
            api_key=settings.qdrant_api_key,
            prefer_grpc=False,
        )
    return QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)


def _build_async_qdrant_client() -> AsyncQdrantClient:
    """Build an async Qdrant client from settings."""
    if settings.qdrant_api_key:
        return AsyncQdrantClient(
            host=settings.qdrant_host,
            port=settings.qdrant_port,
            api_key=settings.qdrant_api_key,
        )
    return AsyncQdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)


class VectorStore:
    """
    Manages the Qdrant collection and provides add/search operations.

    Initialises the collection on first use (creates it if it doesn't exist).
    """

    def __init__(self, collection_name: Optional[str] = None):
        """
        Args:
            collection_name: Qdrant collection to use. Defaults to settings value.
        """
        self.collection_name = collection_name or settings.qdrant_collection_name
        self._client: Optional[QdrantClient] = None
        self._langchain_store: Optional[QdrantVectorStore] = None

    def _get_client(self) -> QdrantClient:
        """Lazily initialise and return the sync Qdrant client."""
        if self._client is None:
            self._client = _build_qdrant_client()
        return self._client

    def _get_langchain_store(self) -> QdrantVectorStore:
        """Build and return a LangChain QdrantVectorStore wrapper."""
        if self._langchain_store is None:
            self._ensure_collection_exists()
            self._langchain_store = QdrantVectorStore(
                client=self._get_client(),
                collection_name=self.collection_name,
                embedding=get_embedding_model(),
            )
        return self._langchain_store

    def _ensure_collection_exists(self) -> None:
        """
        Create the Qdrant collection if it does not already exist.

        Uses cosine similarity and the dimension from settings.
        """
        client = self._get_client()
        existing = [c.name for c in client.get_collections().collections]

        if self.collection_name not in existing:
            client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=settings.embedding_dimension,
                    distance=Distance.COSINE,
                ),
            )
            logger.info(
                "qdrant_collection_created",
                collection=self.collection_name,
                dimension=settings.embedding_dimension,
            )
        else:
            logger.debug(
                "qdrant_collection_exists", collection=self.collection_name
            )

    async def add_documents(self, documents: list[Document]) -> list[str]:
        """
        Embed and upsert a list of documents into Qdrant.

        Args:
            documents: Documents with page_content and metadata.

        Returns:
            List of Qdrant point IDs as strings.
        """
        import asyncio

        store = self._get_langchain_store()
        loop = asyncio.get_event_loop()

        # LangChain's add_documents is sync — run in executor
        ids = await loop.run_in_executor(None, store.add_documents, documents)
        logger.info(
            "qdrant_documents_added",
            collection=self.collection_name,
            count=len(documents),
        )
        return ids

    async def similarity_search(
        self,
        query: str,
        k: int = 20,
        filter_metadata: Optional[dict] = None,
    ) -> list[Document]:
        """
        Run a dense similarity search against the collection.

        Args:
            query: Query string (will be embedded).
            k: Number of results to return.
            filter_metadata: Optional Qdrant filter dict.

        Returns:
            List of Document objects sorted by similarity (highest first).
        """
        import asyncio

        store = self._get_langchain_store()
        loop = asyncio.get_event_loop()

        search_kwargs = {"k": k}
        if filter_metadata:
            search_kwargs["filter"] = filter_metadata

        docs = await loop.run_in_executor(
            None,
            lambda: store.similarity_search(query, **search_kwargs),
        )
        return docs

    async def similarity_search_with_score(
        self,
        query: str,
        k: int = 20,
    ) -> list[tuple[Document, float]]:
        """
        Dense similarity search returning (document, score) pairs.

        Args:
            query: Query string.
            k: Number of results.

        Returns:
            List of (Document, cosine_similarity_score) tuples.
        """
        import asyncio

        store = self._get_langchain_store()
        loop = asyncio.get_event_loop()

        results = await loop.run_in_executor(
            None,
            lambda: store.similarity_search_with_score(query, k=k),
        )
        return results

    def get_langchain_retriever(self, k: int = 20):
        """
        Return a LangChain retriever interface for use in chains.

        Args:
            k: Number of documents to retrieve per query.

        Returns:
            LangChain VectorStoreRetriever.
        """
        store = self._get_langchain_store()
        return store.as_retriever(search_kwargs={"k": k})

    def collection_info(self) -> dict:
        """
        Return basic information about the collection.

        Returns:
            Dict with 'name', 'vector_count', 'dimension'.
        """
        client = self._get_client()
        info = client.get_collection(self.collection_name)
        return {
            "name": self.collection_name,
            "vector_count": info.vectors_count,
            "dimension": settings.embedding_dimension,
        }
