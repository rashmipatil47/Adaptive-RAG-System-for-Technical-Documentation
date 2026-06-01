"""
retrieval/multi_query.py — MultiQueryRetriever setup.

Expands a single query into multiple phrasings using an LLM,
retrieves documents for each phrasing, then merges results.

This improves recall for queries where the user's wording doesn't
match the vocabulary used in the indexed documents.
"""

import asyncio
from typing import Optional

import structlog
from langchain_anthropic import ChatAnthropic
from langchain_core.documents import Document
from langchain_core.output_parsers import BaseOutputParser
from langchain_core.prompts import ChatPromptTemplate

from config import settings

logger = structlog.get_logger(__name__)

_MULTI_QUERY_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an AI assistant helping to improve document retrieval. "
            "Generate {num_queries} different versions of the given question. "
            "Each version should:\n"
            "  - Approach the topic from a different angle\n"
            "  - Use different vocabulary or technical terms\n"
            "  - Vary in specificity (one broad, one specific, one mid-level)\n\n"
            "Output ONLY the alternative questions, one per line. "
            "Do not number them. Do not include explanations.",
        ),
        ("human", "Original question: {question}"),
    ]
)


class LineListOutputParser(BaseOutputParser[list[str]]):
    """Parses LLM output into a list of non-empty lines."""

    def parse(self, text: str) -> list[str]:
        """
        Parse newline-separated questions from LLM output.

        Args:
            text: Raw LLM response text.

        Returns:
            List of non-empty question strings.
        """
        lines = text.strip().split("\n")
        return [line.strip() for line in lines if line.strip()]


class MultiQueryExpander:
    """
    Generates multiple query phrasings and retrieves documents for each.

    Using 3 phrasings per query provides a good recall boost without
    tripling latency (queries run in parallel).
    """

    def __init__(self, retriever, num_queries: int = 3):
        """
        Args:
            retriever: Any retriever with an async ainvoke / invoke method.
            num_queries: Number of alternative query phrasings to generate.
        """
        self.num_queries = num_queries
        self._retriever = retriever
        self._llm = ChatAnthropic(
            model=settings.llm_model,
            api_key=settings.anthropic_api_key,
            max_tokens=300,
            temperature=0.7,  # Higher temperature for diverse phrasings
        )
        self._chain = (
            _MULTI_QUERY_PROMPT.partial(num_queries=str(num_queries))
            | self._llm
            | LineListOutputParser()
        )

    async def retrieve(self, query: str) -> list[Document]:
        """
        Expand query to multiple phrasings, retrieve for each, merge results.

        The original query is always included in the retrieval set.
        Alternative phrasings are generated in parallel with retrieval
        of the original query to minimise added latency.

        Args:
            query: Original user question.

        Returns:
            Deduplicated list of Documents from all query variants.
        """
        # Generate alternatives and retrieve for original query in parallel
        generate_task = asyncio.create_task(self._generate_alternatives(query))
        original_task = asyncio.create_task(
            self._safe_retrieve(query, label="original")
        )

        alternatives, original_docs = await asyncio.gather(
            generate_task, original_task
        )

        if not alternatives:
            logger.warning("multi_query_no_alternatives", query=query[:80])
            return original_docs

        # Retrieve for each alternative in parallel
        alt_tasks = [
            asyncio.create_task(
                self._safe_retrieve(alt, label=f"alt_{i}")
            )
            for i, alt in enumerate(alternatives)
        ]
        alt_results = await asyncio.gather(*alt_tasks)

        # Merge all results
        all_docs = original_docs + [doc for docs in alt_results for doc in docs]
        merged = self._deduplicate(all_docs)

        logger.info(
            "multi_query_merged",
            original_query=query[:80],
            alternatives=len(alternatives),
            total_before_dedup=len(all_docs),
            total_after_dedup=len(merged),
        )
        return merged

    async def _generate_alternatives(self, query: str) -> list[str]:
        """
        Use LLM to generate alternative phrasings of the query.

        Args:
            query: Original question.

        Returns:
            List of alternative question strings.
        """
        try:
            alternatives = await self._chain.ainvoke({"question": query})
            # Ensure we don't include the original query again
            filtered = [
                alt for alt in alternatives
                if alt.lower().strip() != query.lower().strip()
            ][: self.num_queries]
            logger.debug(
                "multi_query_alternatives_generated",
                count=len(filtered),
                alternatives=filtered,
            )
            return filtered
        except Exception as e:
            logger.error("multi_query_generation_error", error=str(e))
            return []

    async def _safe_retrieve(
        self, query: str, label: str = ""
    ) -> list[Document]:
        """
        Retrieve documents for a single query, swallowing errors.

        Args:
            query: Query string.
            label: Debug label for logging.

        Returns:
            List of Documents (empty on error).
        """
        try:
            if hasattr(self._retriever, "ainvoke"):
                return await self._retriever.ainvoke(query)
            elif hasattr(self._retriever, "aget_relevant_documents"):
                return await self._retriever.aget_relevant_documents(query)
            else:
                # Sync fallback
                loop = asyncio.get_event_loop()
                return await loop.run_in_executor(
                    None, self._retriever.invoke, query
                )
        except Exception as e:
            logger.error("multi_query_retrieve_error", label=label, error=str(e))
            return []

    def _deduplicate(self, documents: list[Document]) -> list[Document]:
        """
        Deduplicate documents by content hash, preserving order.

        Args:
            documents: All retrieved documents across all query variants.

        Returns:
            Deduplicated list.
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
