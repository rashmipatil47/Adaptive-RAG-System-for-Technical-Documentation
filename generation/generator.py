"""
generation/generator.py — Main RAG generation pipeline.

Orchestrates: retrieve → generate → self-evaluate → (retry if needed) → return.
"""

import json
import re
import time
import uuid
from typing import AsyncGenerator, Optional

import structlog
from langchain_anthropic import ChatAnthropic
from langchain_core.documents import Document
from pydantic import BaseModel

from config import settings
from generation.citation_builder import CitationBuilder, CitationResult
from generation.prompts import RAG_GENERATION_PROMPT
from generation.self_evaluator import EvaluationResult, SelfEvaluator
from retrieval.hybrid_retriever import HybridRetriever

logger = structlog.get_logger(__name__)


class GenerationResult(BaseModel):
    """Full result of the RAG generation pipeline."""

    query_id: uuid.UUID
    question: str
    answer: str
    confidence_score: float
    citations: list[dict]
    unique_sources: list[dict]
    sources_used: list[dict]
    tokens_used: int
    latency_ms: int
    faithfulness_score: float
    retrieval_strategy: str
    hyde_enabled: bool


class RAGGenerator:
    """
    End-to-end RAG generation pipeline.

    Flow per query:
      1. Retrieve top K documents via HybridRetriever
      2. Format context and call Claude for generation
      3. Self-evaluate the answer for faithfulness
      4. If faithfulness < threshold: retry with fallback retrieval
      5. Build sentence-level citations
      6. Return GenerationResult

    Retries:
      - On first failure: retry with hyde_enabled=False (plain dense)
      - On second failure: return best answer found so far
      - Max retries: settings.max_eval_retries (default 2)
    """

    def __init__(
        self,
        retriever: Optional[HybridRetriever] = None,
    ):
        """
        Args:
            retriever: HybridRetriever instance. Created fresh if not provided.
        """
        self._retriever = retriever or HybridRetriever()
        self._llm = ChatAnthropic(
            model=settings.llm_model,
            api_key=settings.anthropic_api_key,
            max_tokens=settings.llm_max_tokens,
            temperature=settings.llm_temperature,
        )
        self._evaluator = SelfEvaluator()
        self._citation_builder = CitationBuilder()

    async def generate(
        self,
        question: str,
        query_id: Optional[uuid.UUID] = None,
        hyde_enabled: Optional[bool] = None,
        strategy: str = "hybrid_hyde",
    ) -> GenerationResult:
        """
        Run the full RAG pipeline for a question.

        Args:
            question: User question string.
            query_id: Pre-created UUID (from DB insert). Generated if not provided.
            hyde_enabled: Override HyDE setting.
            strategy: Retrieval strategy ('dense', 'hybrid', 'hybrid_hyde').

        Returns:
            GenerationResult with answer, citations, and quality scores.
        """
        start_time = time.monotonic()
        query_id = query_id or uuid.uuid4()
        use_hyde = hyde_enabled if hyde_enabled is not None else settings.hyde_enabled

        logger.info(
            "rag_generation_start",
            query_id=str(query_id),
            question=question[:80],
            strategy=strategy,
        )

        best_result: Optional[dict] = None
        best_eval: Optional[EvaluationResult] = None
        current_strategy = strategy
        current_hyde = use_hyde
        tokens_used = 0

        for attempt in range(settings.max_eval_retries + 1):
            try:
                # Step 1: Retrieve
                documents = await self._retriever.retrieve(
                    query=question,
                    k=settings.rerank_top_n,
                    hyde_enabled=current_hyde,
                    strategy=current_strategy,
                )

                if not documents:
                    logger.warning("no_documents_retrieved", question=question[:80])
                    break

                # Step 2: Generate
                context_str = self._format_context(documents)
                generation_response = await self._call_llm(question, context_str)
                tokens_used += generation_response.get("tokens", 0)

                answer = generation_response["answer"]
                confidence = generation_response["confidence_score"]

                # Step 3: Self-evaluate
                eval_result = await self._evaluator.evaluate(
                    question, answer, documents
                )

                current_result = {
                    "answer": answer,
                    "confidence_score": confidence,
                    "documents": documents,
                    "faithfulness_score": eval_result.faithfulness,
                    "strategy": current_strategy,
                }

                # Keep track of best result so far
                if best_eval is None or eval_result.faithfulness > best_eval.faithfulness:
                    best_result = current_result
                    best_eval = eval_result

                if eval_result.is_acceptable:
                    logger.info(
                        "rag_generation_accepted",
                        attempt=attempt,
                        faithfulness=eval_result.faithfulness,
                    )
                    break

                # Failed — retry with degraded strategy
                logger.warning(
                    "rag_generation_retry",
                    attempt=attempt,
                    faithfulness=eval_result.faithfulness,
                    feedback=eval_result.feedback,
                )

                # Fallback strategies: HyDE → no HyDE → dense only
                if current_hyde:
                    current_hyde = False
                    current_strategy = "hybrid"
                else:
                    current_strategy = "dense"

            except Exception as e:
                logger.error(
                    "rag_generation_attempt_error",
                    attempt=attempt,
                    error=str(e),
                )
                continue

        if best_result is None:
            # Complete failure — return a safe fallback
            end_ms = int((time.monotonic() - start_time) * 1000)
            return GenerationResult(
                query_id=query_id,
                question=question,
                answer="I was unable to find relevant information to answer your question.",
                confidence_score=0.0,
                citations=[],
                unique_sources=[],
                sources_used=[],
                tokens_used=tokens_used,
                latency_ms=end_ms,
                faithfulness_score=0.0,
                retrieval_strategy=strategy,
                hyde_enabled=use_hyde,
            )

        # Step 4: Build citations
        citation_result: CitationResult = await self._citation_builder.build(
            best_result["answer"],
            best_result["documents"],
        )

        end_ms = int((time.monotonic() - start_time) * 1000)

        logger.info(
            "rag_generation_complete",
            query_id=str(query_id),
            latency_ms=end_ms,
            tokens_used=tokens_used,
            faithfulness=best_result["faithfulness_score"],
            confidence=best_result["confidence_score"],
        )

        return GenerationResult(
            query_id=query_id,
            question=question,
            answer=best_result["answer"],
            confidence_score=best_result["confidence_score"],
            citations=[c.model_dump() for c in citation_result.citations],
            unique_sources=citation_result.unique_sources,
            sources_used=citation_result.sources_as_dict,
            tokens_used=tokens_used,
            latency_ms=end_ms,
            faithfulness_score=best_result["faithfulness_score"],
            retrieval_strategy=best_result["strategy"],
            hyde_enabled=use_hyde,
        )

    async def stream_generate(
        self,
        question: str,
        query_id: Optional[uuid.UUID] = None,
        hyde_enabled: Optional[bool] = None,
    ) -> AsyncGenerator[str, None]:
        """
        Stream the generated answer as Server-Sent Events.

        Retrieval and self-evaluation happen before streaming begins.
        The answer itself is streamed token by token.

        Args:
            question: User question.
            query_id: Pre-created UUID.
            hyde_enabled: Override HyDE.

        Yields:
            SSE-formatted strings: 'data: <token>\\n\\n'
        """
        use_hyde = hyde_enabled if hyde_enabled is not None else settings.hyde_enabled
        query_id = query_id or uuid.uuid4()

        yield f"data: {{\"event\": \"start\", \"query_id\": \"{query_id}\"}}\n\n"

        try:
            documents = await self._retriever.retrieve(
                query=question,
                k=settings.rerank_top_n,
                hyde_enabled=use_hyde,
            )

            if not documents:
                yield 'data: {"event": "error", "message": "No relevant documents found"}\n\n'
                return

            context_str = self._format_context(documents)
            chain = RAG_GENERATION_PROMPT | self._llm

            yield 'data: {"event": "answer_start"}\n\n'

            full_answer = ""
            async for chunk in chain.astream(
                {"question": question, "context": context_str}
            ):
                token = chunk.content if hasattr(chunk, "content") else str(chunk)
                if token:
                    full_answer += token
                    escaped = token.replace('"', '\\"').replace("\n", "\\n")
                    yield f'data: {{"event": "token", "text": "{escaped}"}}\n\n'

            yield 'data: {"event": "answer_end"}\n\n'

            # Send citation metadata at the end
            citation_result = await self._citation_builder.build(
                full_answer, documents
            )
            sources_json = json.dumps(citation_result.unique_sources)
            yield f'data: {{"event": "sources", "data": {sources_json}}}\n\n'

        except Exception as e:
            logger.error("stream_generation_error", error=str(e))
            yield f'data: {{"event": "error", "message": "{str(e)}"}}\n\n'

        yield 'data: {"event": "done"}\n\n'

    async def _call_llm(self, question: str, context: str) -> dict:
        """
        Call Claude with the RAG prompt and parse the structured response.

        Args:
            question: User question.
            context: Formatted context documents.

        Returns:
            Dict with 'answer', 'confidence_score', 'tokens'.
        """
        chain = RAG_GENERATION_PROMPT | self._llm
        response = await chain.ainvoke(
            {"question": question, "context": context}
        )

        raw = response.content
        tokens = response.usage_metadata.get("total_tokens", 0) if hasattr(response, "usage_metadata") else 0

        # Parse JSON response
        cleaned = re.sub(r"```json\s*|```\s*", "", raw).strip()
        try:
            parsed = json.loads(cleaned)
            return {
                "answer": parsed.get("answer", raw),
                "confidence_score": float(parsed.get("confidence_score", 0.7)),
                "tokens": tokens,
            }
        except json.JSONDecodeError:
            # If the model didn't return JSON, use the raw text as the answer
            logger.warning("generation_json_parse_failed", raw=raw[:200])
            return {
                "answer": raw,
                "confidence_score": 0.6,
                "tokens": tokens,
            }

    def _format_context(self, documents: list[Document]) -> str:
        """
        Format retrieved documents into a numbered context string for the prompt.

        Args:
            documents: Retrieved and reranked documents.

        Returns:
            Formatted context string.
        """
        parts = []
        for i, doc in enumerate(documents):
            source = doc.metadata.get("source_url", doc.metadata.get("source", ""))
            title = doc.metadata.get("title", "")
            section = doc.metadata.get("section_title", "")
            score = doc.metadata.get("rerank_final_score", "")

            header_parts = [f"[Source {i + 1}]"]
            if source:
                header_parts.append(f"URL: {source}")
            if title:
                header_parts.append(f"Title: {title}")
            if section:
                header_parts.append(f"Section: {section}")
            if score:
                header_parts.append(f"Relevance: {score:.3f}")

            parts.append(" | ".join(header_parts) + f"\n\n{doc.page_content}")

        return "\n\n{'='*60}\n\n".join(parts)
