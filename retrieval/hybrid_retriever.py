"""
retrieval/hybrid_retriever.py — Full hybrid retrieval pipeline.

Combines:
  - Dense retrieval: Qdrant vector search via HyDE + MultiQuery expansion
  - Sparse retrieval: BM25 keyword matching
  - Reranking: Cohere + feedback boost

This is the single entry point for all retrieval operations.
"""

import asyncio
from typing import Optional

import structlog
from langchain_core.documents import Document

from config import settings
from retrieval.bm25_store import BM25Store
from retrieval.hyde import HyDE
from retrieval.multi_query import MultiQueryExpander
from retrieval.reranker import FeedbackAwareReranker
from retrieval.vector_store import VectorStore

logger = structlog.get_logger(__name__)


class HybridRetriever:
    """
    Orchestrates the full retrieval pipeline:

      Query
        ↓
      [MultiQueryExpander] → 3 query phrasings
        ↓
      [HyDE] → hypothetical document embedding (per phrasing)
        ↓
      Dense: Qdrant similarity search (k=20 per phrasing)
      Sparse: BM25 keyword search (k=20)
        ↓
      EnsembleRetriever: merge + deduplicate
        ↓
      [FeedbackAwareReranker] → Cohere score * 0.7 + feedback boost * 0.3
        ↓
      Top N documents with rerank scores in metadata

    The dense and sparse results are merged by simple union (deduplication
    by content_hash). Dense results dominate at k=20 per phrasing, while
    BM25 fills in exact-match gaps.
    """

    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
        bm25_store: Optional[BM25Store] = None,
    ):
        """
        Args:
            vector_store: Qdrant wrapper. Created fresh if not provided.
            bm25_store: BM25 index. Created fresh if not provided.
        """
        self._vector_store = vector_store or VectorStore()
        self._bm25_store = bm25_store or BM25Store(k=settings.sparse_retrieval_k)
        self._hyde = HyDE(vector_store=self._vector_store)
        self._reranker = FeedbackAwareReranker()
        # MultiQueryExpander needs a retriever — use the VectorStore retriever
        self._multi_query = MultiQueryExpander(
            retriever=self._vector_store.get_langchain_retriever(
                k=settings.dense_retrieval_k
            ),
            num_queries=3,
        )

    async def retrieve(
        self,
        query: str,
        k: int = 5,
        hyde_enabled: Optional[bool] = None,
        strategy: str = "hybrid",
    ) -> list[Document]:
        """
        Run the full hybrid retrieval pipeline.

        Strategy options:
          - 'dense'         : Qdrant only (for A/B comparison)
          - 'hybrid'        : Qdrant + BM25 (no HyDE/MultiQuery)
          - 'hybrid_hyde'   : Qdrant + BM25 + HyDE + MultiQuery (full pipeline)

        Args:
            query: User question.
            k: Number of documents to return after reranking.
            hyde_enabled: Override HyDE setting. If None, uses settings value.
            strategy: Retrieval strategy name (affects A/B eval results).

        Returns:
            Top k reranked documents.
        """
        use_hyde = hyde_enabled if hyde_enabled is not None else settings.hyde_enabled

        logger.info(
            "hybrid_retrieval_start",
            query=query[:80],
            strategy=strategy,
            hyde_enabled=use_hyde,
        )

        if strategy == "dense":
            return await self._dense_only(query, k)
        elif strategy == "hybrid":
            return await self._hybrid(query, k, hyde_enabled=False)
        else:
            # Full pipeline: hybrid + HyDE + MultiQuery
            return await self._hybrid(query, k, hyde_enabled=use_hyde)

    async def _dense_only(self, query: str, k: int) -> list[Document]:
        """
        Strategy A: plain dense retrieval, no hybrid, no HyDE.
        Used for A/B comparison baseline.

        Args:
            query: User query.
            k: Number of results.

        Returns:
            Top k documents from Qdrant.
        """
        docs = await self._vector_store.similarity_search(
            query, k=settings.dense_retrieval_k
        )
        reranked = await self._reranker.rerank(query, docs, top_n=k)
        return reranked

    async def _hybrid(
        self, query: str, k: int, hyde_enabled: bool = True
    ) -> list[Document]:
        """
        Strategy B/C: dense + BM25 retrieval, with optional HyDE + MultiQuery.

        Args:
            query: User query.
            k: Number of results after reranking.
            hyde_enabled: Whether to use HyDE for dense retrieval.

        Returns:
            Top k documents after fusion and reranking.
        """
        # Run dense and sparse retrieval in parallel
        if hyde_enabled:
            # Full pipeline: MultiQuery → HyDE per phrasing → dense results
            dense_task = asyncio.create_task(
                self._multi_query_hyde_retrieve(query)
            )
        else:
            # Hybrid only: single HyDE query (or plain if hyde disabled)
            dense_task = asyncio.create_task(
                self._hyde.retrieve(
                    query,
                    k=settings.dense_retrieval_k,
                    hyde_enabled=False,
                )
            )

        sparse_task = asyncio.create_task(
            self._bm25_store.aretrieve(query)
        )

        dense_docs, sparse_docs = await asyncio.gather(dense_task, sparse_task)

        logger.debug(
            "hybrid_pre_merge",
            dense_count=len(dense_docs),
            sparse_count=len(sparse_docs),
        )

        # Merge: dense results first (higher quality), then sparse fills gaps
        all_docs = self._merge_results(dense_docs, sparse_docs)

        # Rerank the merged set
        reranked = await self._reranker.rerank(query, all_docs, top_n=k)

        logger.info(
            "hybrid_retrieval_complete",
            query=query[:80],
            total_before_rerank=len(all_docs),
            total_after_rerank=len(reranked),
        )
        return reranked

    async def _multi_query_hyde_retrieve(self, query: str) -> list[Document]:
        """
        Combine MultiQuery expansion with HyDE per phrasing.

        Generates 3 alternative phrasings, applies HyDE to each,
        then merges all results.

        Args:
            query: Original user query.

        Returns:
            Merged and deduplicated documents from all phrasings.
        """
        # Get alternative phrasings
        expander = MultiQueryExpander(
            retriever=self._vector_store.get_langchain_retriever(
                k=settings.dense_retrieval_k
            ),
            num_queries=3,
        )

        # Generate alternatives
        alternatives = await expander._generate_alternatives(query)
        all_queries = [query] + alternatives

        # Run HyDE retrieval for each query variant in parallel
        hyde_tasks = [
            asyncio.create_task(
                self._hyde.retrieve(q, k=settings.dense_retrieval_k, hyde_enabled=True)
            )
            for q in all_queries
        ]

        results = await asyncio.gather(*hyde_tasks)

        # Merge all results
        all_docs: list[Document] = []
        for docs in results:
            all_docs.extend(docs)

        return self._dedup(all_docs)

    def _merge_results(
        self,
        dense_docs: list[Document],
        sparse_docs: list[Document],
    ) -> list[Document]:
        """
        Merge dense and sparse results, deduplicating by content hash.

        Dense documents take priority (added first). Sparse documents
        that aren't already in the set are appended.

        Args:
            dense_docs: Results from Qdrant vector search.
            sparse_docs: Results from BM25 keyword search.

        Returns:
            Merged unique document list.
        """
        return self._dedup(dense_docs + sparse_docs)

    def _dedup(self, documents: list[Document]) -> list[Document]:
        """
        Deduplicate documents by content_hash metadata field.

        Args:
            documents: List of documents (may have duplicates).

        Returns:
            Deduplicated list preserving original order.
        """
        seen: set[str] = set()
        unique: list[Document] = []

        for doc in documents:
            key = doc.metadata.get(
                "content_hash",
                str(hash(doc.page_content[:200])),
            )
            if key not in seen:
                seen.add(key)
                unique.append(doc)

        return unique
