"""
retrieval/hyde.py — Hypothetical Document Embeddings (HyDE) implementation.

HyDE improves retrieval quality for complex or abstract queries by:
  1. Using an LLM to generate a hypothetical answer to the query
  2. Embedding the hypothetical answer (not the raw query)
  3. Retrieving documents similar to the hypothetical answer

The intuition: the hypothetical answer's embedding is closer to real
answer documents in vector space than the raw query's embedding is,
because both use the same vocabulary and style as the documents.

Reference: Gao et al., 2022 — "Precise Zero-Shot Dense Retrieval without
           Relevance Labels"
"""

import asyncio
from typing import Optional

import structlog
from langchain_anthropic import ChatAnthropic
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from config import settings
from retrieval.embeddings import embed_query

logger = structlog.get_logger(__name__)

_HYDE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a technical documentation assistant. "
            "Write a concise, factual passage that would appear in technical "
            "documentation and directly answers the following question. "
            "Write as if you are the document, not as if you are answering a question. "
            "Be specific and use precise technical language. "
            "Length: 100-150 words.",
        ),
        ("human", "{question}"),
    ]
)


class HyDE:
    """
    Hypothetical Document Embedding retriever.

    Generates a synthetic document for the query, embeds it,
    and uses that embedding for dense retrieval. Merges results
    with standard query-embedding retrieval and deduplicates.

    Toggle with hyde_enabled parameter to support A/B testing.
    """

    def __init__(self, vector_store):
        """
        Args:
            vector_store: VectorStore instance for similarity search.
        """
        self._vector_store = vector_store
        self._llm = ChatAnthropic(
            model=settings.llm_model,
            api_key=settings.anthropic_api_key,
            max_tokens=300,
            temperature=0.3,  # Slightly higher for diverse hypotheticals
        )
        self._chain = _HYDE_PROMPT | self._llm

    async def retrieve(
        self,
        query: str,
        k: int = 20,
        hyde_enabled: bool = True,
    ) -> list[Document]:
        """
        Retrieve documents using HyDE (or plain query embedding if disabled).

        When hyde_enabled=True:
          - Generates a hypothetical document via LLM
          - Embeds the hypothetical document
          - Retrieves k documents using hypothetical embedding
          - Also retrieves k documents using the original query embedding
          - Merges and deduplicates by content hash

        When hyde_enabled=False:
          - Returns plain similarity_search results for the raw query

        Args:
            query: The user's question.
            k: Number of documents to retrieve per embedding.
            hyde_enabled: Toggle HyDE on/off.

        Returns:
            List of unique Document objects ranked by relevance.
        """
        if not hyde_enabled:
            logger.debug("hyde_disabled", query=query[:80])
            return await self._vector_store.similarity_search(query, k=k)

        logger.debug("hyde_generating_hypothetical", query=query[:80])

        # Run hypothetical doc generation and query embedding in parallel
        hypothetical_task = asyncio.create_task(
            self._generate_hypothetical(query)
        )
        query_results_task = asyncio.create_task(
            self._vector_store.similarity_search(query, k=k)
        )

        hypothetical_doc, query_results = await asyncio.gather(
            hypothetical_task, query_results_task
        )

        if hypothetical_doc is None:
            logger.warning("hyde_generation_failed_using_query_only", query=query[:80])
            return query_results

        # Retrieve using hypothetical document embedding
        hyde_results = await self._vector_store.similarity_search(
            hypothetical_doc, k=k
        )

        logger.debug(
            "hyde_results",
            query_results=len(query_results),
            hyde_results=len(hyde_results),
        )

        # Merge and deduplicate by content hash
        merged = self._merge_and_deduplicate(query_results, hyde_results)
        return merged

    async def _generate_hypothetical(self, query: str) -> Optional[str]:
        """
        Generate a hypothetical document that would answer the query.

        Args:
            query: The user's question.

        Returns:
            Hypothetical document text, or None if generation fails.
        """
        try:
            response = await self._chain.ainvoke({"question": query})
            hypothetical = response.content.strip()
            logger.debug(
                "hyde_hypothetical_generated",
                length=len(hypothetical),
                preview=hypothetical[:100],
            )
            return hypothetical
        except Exception as e:
            logger.error("hyde_generation_error", error=str(e))
            return None

    def _merge_and_deduplicate(
        self,
        query_results: list[Document],
        hyde_results: list[Document],
    ) -> list[Document]:
        """
        Merge two result lists, deduplicating by page_content hash.

        HyDE results are added first (they tend to be more precise),
        then query results that aren't already in the set are appended.

        Args:
            query_results: Documents from plain query embedding search.
            hyde_results: Documents from hypothetical document embedding search.

        Returns:
            Deduplicated list of Document objects.
        """
        seen_hashes: set[str] = set()
        merged: list[Document] = []

        for doc in hyde_results + query_results:
            # Use content_hash from metadata if available, else hash content
            content_hash = doc.metadata.get(
                "content_hash",
                str(hash(doc.page_content[:200])),
            )
            if content_hash not in seen_hashes:
                seen_hashes.add(content_hash)
                merged.append(doc)

        logger.debug(
            "hyde_merged",
            total_before_dedup=len(query_results) + len(hyde_results),
            total_after_dedup=len(merged),
        )
        return merged
