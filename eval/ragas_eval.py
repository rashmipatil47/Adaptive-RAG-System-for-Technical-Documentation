"""
eval/ragas_eval.py — RAGAS evaluation harness.

Evaluates the RAG pipeline on the golden dataset using RAGAS metrics:
  - faithfulness:         Are all claims in the answer supported by context?
  - answer_relevancy:     Does the answer address the question?
  - context_recall:       Does the retrieved context contain the ground truth?
  - context_precision:    Is the retrieved context relevant (signal-to-noise)?

The LLM judge is Claude via langchain_anthropic, keeping evaluation
model-consistent with the generation model.
"""

import asyncio
import json
import time
import uuid
from pathlib import Path
from typing import Optional

import structlog
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)
from langchain_anthropic import ChatAnthropic
from langchain_community.embeddings import HuggingFaceEmbeddings

from config import settings

logger = structlog.get_logger(__name__)

GOLDEN_DATASET_PATH = Path(__file__).parent / "golden_dataset.json"


def _build_ragas_llm():
    """
    Return a LangChain ChatAnthropic instance configured for RAGAS.

    RAGAS uses LangChain's LLM interface under the hood.

    Returns:
        ChatAnthropic instance.
    """
    return ChatAnthropic(
        model=settings.llm_model,
        api_key=settings.anthropic_api_key,
        max_tokens=1000,
        temperature=0.0,
    )


def _build_ragas_embeddings():
    """
    Return HuggingFace embeddings for RAGAS semantic metrics.

    Returns:
        HuggingFaceEmbeddings instance.
    """
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


async def run_pipeline_for_eval(
    question: str,
    strategy: str = "hybrid_hyde",
    hyde_enabled: bool = True,
) -> dict:
    """
    Run the RAG pipeline for a single evaluation question.

    Args:
        question: The question to answer.
        strategy: Retrieval strategy to evaluate.
        hyde_enabled: Whether HyDE is active.

    Returns:
        Dict with 'answer', 'contexts' (list of str), 'latency_ms'.
    """
    from generation.generator import RAGGenerator
    from retrieval.hybrid_retriever import HybridRetriever

    retriever = HybridRetriever()
    generator = RAGGenerator(retriever=retriever)

    start = time.monotonic()
    result = await generator.generate(
        question=question,
        query_id=uuid.uuid4(),
        hyde_enabled=hyde_enabled,
        strategy=strategy,
    )
    latency_ms = int((time.monotonic() - start) * 1000)

    # Extract context strings from sources_used
    contexts = [
        s.get("content_preview", "") for s in result.sources_used
        if s.get("content_preview")
    ]

    return {
        "answer": result.answer,
        "contexts": contexts,
        "latency_ms": latency_ms,
        "faithfulness_score": result.faithfulness_score,
        "confidence_score": result.confidence_score,
    }


async def build_ragas_dataset(
    strategy: str = "hybrid_hyde",
    hyde_enabled: bool = True,
    max_samples: Optional[int] = None,
) -> tuple[Dataset, list[dict]]:
    """
    Run the pipeline on the golden dataset and build a RAGAS Dataset.

    Args:
        strategy: Retrieval strategy to evaluate.
        hyde_enabled: Whether HyDE is active.
        max_samples: Limit to first N samples (useful for quick smoke tests).

    Returns:
        Tuple of (ragas_dataset, raw_results_list).
    """
    with open(GOLDEN_DATASET_PATH) as f:
        golden = json.load(f)

    if max_samples:
        golden = golden[:max_samples]

    logger.info(
        "ragas_eval_starting",
        strategy=strategy,
        hyde_enabled=hyde_enabled,
        samples=len(golden),
    )

    questions = []
    answers = []
    contexts = []
    ground_truths = []
    raw_results = []

    for item in golden:
        question = item["question"]
        logger.info("ragas_eval_running", question=question[:60])

        try:
            pipeline_result = await run_pipeline_for_eval(
                question, strategy=strategy, hyde_enabled=hyde_enabled
            )
        except Exception as e:
            logger.error("ragas_eval_pipeline_error", question=question[:60], error=str(e))
            pipeline_result = {
                "answer": "Error during evaluation",
                "contexts": [],
                "latency_ms": 0,
            }

        questions.append(question)
        answers.append(pipeline_result["answer"])
        contexts.append(pipeline_result["contexts"] or ["No context retrieved"])
        ground_truths.append(item["ground_truth"])

        raw_results.append(
            {
                "id": item["id"],
                "question": question,
                "answer": pipeline_result["answer"],
                "ground_truth": item["ground_truth"],
                "latency_ms": pipeline_result.get("latency_ms", 0),
                "faithfulness_score": pipeline_result.get("faithfulness_score", 0),
            }
        )

    dataset = Dataset.from_dict(
        {
            "question": questions,
            "answer": answers,
            "contexts": contexts,
            "ground_truth": ground_truths,
        }
    )

    return dataset, raw_results


def run_ragas_evaluation(
    dataset: Dataset,
    strategy_name: str = "hybrid_hyde",
) -> dict:
    """
    Run RAGAS evaluation metrics on a dataset.

    Args:
        dataset: HuggingFace Dataset with question/answer/contexts/ground_truth.
        strategy_name: Label for logging.

    Returns:
        Dict with metric scores and strategy metadata.
    """
    llm = _build_ragas_llm()
    embeddings = _build_ragas_embeddings()

    metrics = [
        Faithfulness(llm=llm),
        AnswerRelevancy(llm=llm, embeddings=embeddings),
        ContextRecall(llm=llm),
        ContextPrecision(llm=llm),
    ]

    logger.info("ragas_metrics_computing", strategy=strategy_name)

    result = evaluate(dataset=dataset, metrics=metrics)
    result_dict = result.to_pandas().mean().to_dict()

    logger.info(
        "ragas_eval_complete",
        strategy=strategy_name,
        faithfulness=round(result_dict.get("faithfulness", 0), 4),
        answer_relevancy=round(result_dict.get("answer_relevancy", 0), 4),
        context_recall=round(result_dict.get("context_recall", 0), 4),
        context_precision=round(result_dict.get("context_precision", 0), 4),
    )

    return {
        "strategy": strategy_name,
        "faithfulness": result_dict.get("faithfulness", 0),
        "answer_relevancy": result_dict.get("answer_relevancy", 0),
        "context_recall": result_dict.get("context_recall", 0),
        "context_precision": result_dict.get("context_precision", 0),
        "sample_count": len(dataset),
    }
