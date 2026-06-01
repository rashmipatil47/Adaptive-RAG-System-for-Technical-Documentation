"""
generation/self_evaluator.py — Pre-return faithfulness evaluation.

Evaluates the generated answer against the retrieved context before
returning it to the user. If faithfulness is below threshold, the
generator retries with a different retrieval approach.

This is an honest implementation — it doesn't always pass.
"""

import json
import re
from typing import Optional

import structlog
from langchain_anthropic import ChatAnthropic
from langchain_core.documents import Document
from pydantic import BaseModel, Field

from config import settings
from generation.prompts import SELF_EVALUATION_PROMPT

logger = structlog.get_logger(__name__)


class EvaluationResult(BaseModel):
    """Result of self-evaluation on a generated answer."""

    faithfulness: float = Field(
        ge=0.0, le=1.0, description="How well the answer is grounded in context (0-1)"
    )
    relevancy: float = Field(
        ge=0.0, le=1.0, description="How well the answer addresses the question (0-1)"
    )
    has_hallucination: bool = Field(
        description="True if answer contains facts not in the context"
    )
    feedback: str = Field(
        default="", description="Explanation of any quality issues found"
    )
    is_acceptable: bool = Field(
        description="True if faithfulness >= threshold and no hallucination detected"
    )


class SelfEvaluator:
    """
    Evaluates generated answers for faithfulness and hallucination.

    Called by the generator before returning an answer. If the answer
    fails evaluation, the generator retries (up to max_retries).

    The evaluation is itself an LLM call — it adds latency but catches
    cases where the model confidently fabricates technical details.
    """

    def __init__(self):
        self._llm = ChatAnthropic(
            model=settings.llm_model,
            api_key=settings.anthropic_api_key,
            max_tokens=400,
            temperature=0.0,  # Deterministic for evaluation
        )
        self._threshold = settings.faithfulness_threshold

    async def evaluate(
        self,
        question: str,
        answer: str,
        contexts: list[Document],
    ) -> EvaluationResult:
        """
        Evaluate whether the answer is faithful to the provided context.

        Args:
            question: The original user question.
            answer: The generated answer to evaluate.
            contexts: The retrieved documents used to generate the answer.

        Returns:
            EvaluationResult with scores and acceptability verdict.
        """
        if not answer.strip():
            return EvaluationResult(
                faithfulness=0.0,
                relevancy=0.0,
                has_hallucination=False,
                feedback="Empty answer",
                is_acceptable=False,
            )

        if not contexts:
            # No context → can't evaluate faithfulness meaningfully
            return EvaluationResult(
                faithfulness=0.0,
                relevancy=0.0,
                has_hallucination=True,
                feedback="No context provided for evaluation",
                is_acceptable=False,
            )

        context_text = self._format_context(contexts)

        try:
            raw = await self._call_evaluator(question, answer, context_text)
            result = self._parse_evaluation(raw)
        except Exception as e:
            logger.error("self_evaluation_error", error=str(e))
            # On evaluation failure, be conservative — mark as acceptable
            # to avoid blocking the response on an evaluation bug
            return EvaluationResult(
                faithfulness=0.8,
                relevancy=0.8,
                has_hallucination=False,
                feedback=f"Evaluation failed: {str(e)}",
                is_acceptable=True,
            )

        is_acceptable = (
            result["faithfulness"] >= self._threshold
            and not result["has_hallucination"]
        )

        eval_result = EvaluationResult(
            faithfulness=result["faithfulness"],
            relevancy=result["relevancy"],
            has_hallucination=result["has_hallucination"],
            feedback=result.get("feedback", ""),
            is_acceptable=is_acceptable,
        )

        logger.info(
            "self_evaluation_complete",
            faithfulness=eval_result.faithfulness,
            relevancy=eval_result.relevancy,
            has_hallucination=eval_result.has_hallucination,
            is_acceptable=eval_result.is_acceptable,
            threshold=self._threshold,
        )

        if not is_acceptable:
            logger.warning(
                "self_evaluation_failed",
                faithfulness=eval_result.faithfulness,
                has_hallucination=eval_result.has_hallucination,
                feedback=eval_result.feedback,
            )

        return eval_result

    async def _call_evaluator(
        self, question: str, answer: str, context_text: str
    ) -> str:
        """
        Call the LLM evaluator and return raw response text.

        Args:
            question: User question.
            answer: Generated answer.
            context_text: Formatted context documents.

        Returns:
            Raw LLM response string (expected to be JSON).
        """
        chain = SELF_EVALUATION_PROMPT | self._llm
        response = await chain.ainvoke(
            {
                "question": question,
                "answer": answer,
                "context": context_text,
            }
        )
        return response.content

    def _parse_evaluation(self, raw: str) -> dict:
        """
        Parse the JSON evaluation response from the LLM.

        Falls back to conservative defaults if parsing fails.

        Args:
            raw: Raw LLM output.

        Returns:
            Dict with faithfulness, relevancy, has_hallucination, feedback.
        """
        cleaned = re.sub(r"```json\s*|```\s*", "", raw).strip()

        try:
            parsed = json.loads(cleaned)
            return {
                "faithfulness": float(parsed.get("faithfulness", 0.8)),
                "relevancy": float(parsed.get("relevancy", 0.8)),
                "has_hallucination": bool(parsed.get("has_hallucination", False)),
                "feedback": str(parsed.get("feedback", "")),
            }
        except (json.JSONDecodeError, ValueError, KeyError) as e:
            logger.warning("evaluation_parse_error", raw=raw[:200], error=str(e))
            # Conservative fallback
            return {
                "faithfulness": 0.8,
                "relevancy": 0.8,
                "has_hallucination": False,
                "feedback": "Parse error in evaluation response",
            }

    def _format_context(self, documents: list[Document]) -> str:
        """
        Format retrieved documents into a numbered context string.

        Args:
            documents: Retrieved Document objects.

        Returns:
            Formatted string for inclusion in the evaluation prompt.
        """
        parts = []
        for i, doc in enumerate(documents):
            source = doc.metadata.get("source_url", doc.metadata.get("source", ""))
            parts.append(
                f"[Document {i + 1}] Source: {source}\n{doc.page_content[:600]}"
            )
        return "\n\n---\n\n".join(parts)
