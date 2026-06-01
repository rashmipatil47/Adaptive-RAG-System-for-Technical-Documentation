"""
generation/citation_builder.py — Sentence-level citation extraction.

For each sentence in the generated answer, finds the source document
that best supports it and builds structured Citation objects.
"""

import json
import re
from typing import Optional

import structlog
from langchain_anthropic import ChatAnthropic
from langchain_core.documents import Document
from pydantic import BaseModel, Field

from config import settings
from generation.prompts import CITATION_EXTRACTION_PROMPT

logger = structlog.get_logger(__name__)


class Citation(BaseModel):
    """Represents a single sentence-level citation."""

    sentence: str = Field(description="The sentence from the answer")
    source_url: str = Field(description="URL of the supporting document")
    chunk_id: Optional[str] = Field(
        default=None, description="Qdrant point ID of the chunk"
    )
    page_number: Optional[int] = Field(
        default=None, description="Page number for PDF sources"
    )
    relevance_score: float = Field(
        default=0.0, description="Rerank relevance score of this source"
    )
    source_index: int = Field(
        description="0-based index into the retrieved documents list"
    )


class CitationResult(BaseModel):
    """Full citation result for an answer."""

    citations: list[Citation] = Field(
        description="Per-sentence citations"
    )
    unique_sources: list[dict] = Field(
        description="Deduplicated list of sources used"
    )
    sources_as_dict: list[dict] = Field(
        description="Retrieved sources in API response format"
    )


class CitationBuilder:
    """
    Extracts sentence-level citations from a generated answer.

    Uses an LLM to map each sentence to a source document index,
    then enriches with metadata from the retrieved documents.
    """

    def __init__(self):
        self._llm = ChatAnthropic(
            model=settings.llm_model,
            api_key=settings.anthropic_api_key,
            max_tokens=1000,
            temperature=0.0,
        )

    async def build(
        self,
        answer: str,
        documents: list[Document],
    ) -> CitationResult:
        """
        Build citations for an answer against its source documents.

        Args:
            answer: The generated answer text.
            documents: The retrieved documents used to generate the answer.

        Returns:
            CitationResult with per-sentence citations and unique sources.
        """
        if not documents or not answer.strip():
            return CitationResult(
                citations=[],
                unique_sources=[],
                sources_as_dict=[],
            )

        # Format sources for the LLM prompt
        sources_text = self._format_sources_for_prompt(documents)

        try:
            raw = await self._extract_citations_llm(answer, sources_text)
            sentence_map = self._parse_citation_response(raw)
        except Exception as e:
            logger.error("citation_extraction_error", error=str(e))
            sentence_map = []

        # Build Citation objects
        citations: list[Citation] = []
        for item in sentence_map:
            source_index = item.get("source_index", -1)
            if source_index < 0 or source_index >= len(documents):
                continue

            doc = documents[source_index]
            citations.append(
                Citation(
                    sentence=item.get("sentence", ""),
                    source_url=doc.metadata.get(
                        "source_url", doc.metadata.get("source", "")
                    ),
                    chunk_id=doc.metadata.get("chunk_id"),
                    page_number=doc.metadata.get("page"),
                    relevance_score=doc.metadata.get("rerank_final_score", 0.0),
                    source_index=source_index,
                )
            )

        # Build unique sources list (for the API response)
        sources_as_dict = self._documents_to_dict(documents)
        unique_sources = self._deduplicate_sources(citations, documents)

        return CitationResult(
            citations=citations,
            unique_sources=unique_sources,
            sources_as_dict=sources_as_dict,
        )

    async def _extract_citations_llm(
        self, answer: str, sources_text: str
    ) -> str:
        """
        Call the LLM to map sentences to source documents.

        Args:
            answer: Generated answer.
            sources_text: Formatted source documents string.

        Returns:
            Raw LLM response (should be a JSON array string).
        """
        chain = CITATION_EXTRACTION_PROMPT | self._llm
        response = await chain.ainvoke(
            {"answer": answer, "sources": sources_text}
        )
        return response.content

    def _parse_citation_response(self, raw: str) -> list[dict]:
        """
        Parse the LLM's JSON citation response.

        Args:
            raw: Raw LLM output string.

        Returns:
            List of {sentence, source_index} dicts.
        """
        # Strip markdown code fences if present
        cleaned = re.sub(r"```json\s*|```\s*", "", raw).strip()

        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, list):
                return parsed
        except json.JSONDecodeError:
            logger.warning("citation_parse_failed", raw=raw[:200])

        return []

    def _format_sources_for_prompt(self, documents: list[Document]) -> str:
        """
        Format retrieved documents for inclusion in the citation prompt.

        Args:
            documents: Retrieved documents.

        Returns:
            Formatted string with numbered documents.
        """
        parts = []
        for i, doc in enumerate(documents):
            source = doc.metadata.get("source_url", doc.metadata.get("source", ""))
            title = doc.metadata.get("title", "")
            section = doc.metadata.get("section_title", "")

            header = f"[Document {i}]"
            if source:
                header += f" Source: {source}"
            if title:
                header += f" | Title: {title}"
            if section:
                header += f" | Section: {section}"

            parts.append(f"{header}\n{doc.page_content[:500]}")

        return "\n\n---\n\n".join(parts)

    def _documents_to_dict(self, documents: list[Document]) -> list[dict]:
        """
        Convert retrieved documents to API-response-friendly dicts.

        Args:
            documents: Retrieved Document objects.

        Returns:
            List of dicts with source metadata and content preview.
        """
        result = []
        for i, doc in enumerate(documents):
            result.append(
                {
                    "index": i,
                    "source_url": doc.metadata.get(
                        "source_url", doc.metadata.get("source", "")
                    ),
                    "title": doc.metadata.get("title", ""),
                    "section": doc.metadata.get("section_title", ""),
                    "page": doc.metadata.get("page"),
                    "doc_type": doc.metadata.get("doc_type", ""),
                    "relevance_score": doc.metadata.get("rerank_final_score", 0.0),
                    "content_preview": doc.page_content[:200],
                }
            )
        return result

    def _deduplicate_sources(
        self,
        citations: list[Citation],
        documents: list[Document],
    ) -> list[dict]:
        """
        Build a deduplicated list of sources actually referenced in citations.

        Args:
            citations: Citation objects referencing source indices.
            documents: All retrieved documents.

        Returns:
            List of unique source dicts referenced in at least one citation.
        """
        referenced_indices = {c.source_index for c in citations}
        unique: list[dict] = []
        seen_urls: set[str] = set()

        for idx in sorted(referenced_indices):
            if idx < 0 or idx >= len(documents):
                continue
            doc = documents[idx]
            url = doc.metadata.get("source_url", doc.metadata.get("source", ""))
            if url not in seen_urls:
                seen_urls.add(url)
                unique.append(
                    {
                        "source_url": url,
                        "title": doc.metadata.get("title", ""),
                        "doc_type": doc.metadata.get("doc_type", ""),
                    }
                )

        return unique
