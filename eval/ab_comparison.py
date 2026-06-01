"""
eval/ab_comparison.py — Compare three retrieval strategies head-to-head.

Strategy A: Dense only (Qdrant + Cohere rerank, no BM25, no HyDE)
Strategy B: Hybrid   (Qdrant + BM25 + Cohere rerank, no HyDE)
Strategy C: Full     (Qdrant + BM25 + HyDE + MultiQuery + Cohere rerank)

Outputs:
  - Console table with all RAGAS metrics per strategy
  - JSON file with full results
  - Snowflake logs (if enabled)
"""

import asyncio
import json
import time
import uuid
from datetime import datetime
from pathlib import Path

import structlog

from config import settings

logger = structlog.get_logger(__name__)

RESULTS_DIR = Path(__file__).parent / "results"

STRATEGIES = [
    {
        "name": "A_dense_only",
        "strategy": "dense",
        "hyde_enabled": False,
        "label": "Strategy A: Dense Only",
    },
    {
        "name": "B_hybrid",
        "strategy": "hybrid",
        "hyde_enabled": False,
        "label": "Strategy B: Hybrid (Dense + BM25)",
    },
    {
        "name": "C_hybrid_hyde_multiquery",
        "strategy": "hybrid_hyde",
        "hyde_enabled": True,
        "label": "Strategy C: Full Pipeline (Dense + BM25 + HyDE + MultiQuery)",
    },
]


async def run_ab_comparison(
    max_samples: int = None,
    log_to_snowflake: bool = True,
) -> dict:
    """
    Run all three strategies on the golden dataset and compare results.

    Args:
        max_samples: Limit to N samples per strategy (speeds up testing).
        log_to_snowflake: Whether to log results to Snowflake RAG_EVAL_RUNS.

    Returns:
        Dict mapping strategy_name → metrics dict.
    """
    from eval.ragas_eval import build_ragas_dataset, run_ragas_evaluation

    RESULTS_DIR.mkdir(exist_ok=True)
    run_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    all_results = {}

    for strategy_config in STRATEGIES:
        name = strategy_config["name"]
        label = strategy_config["label"]
        logger.info("ab_comparison_running_strategy", strategy=name)

        start = time.monotonic()

        dataset, raw_results = await build_ragas_dataset(
            strategy=strategy_config["strategy"],
            hyde_enabled=strategy_config["hyde_enabled"],
            max_samples=max_samples,
        )

        metrics = run_ragas_evaluation(dataset, strategy_name=name)
        metrics["latency_avg_ms"] = (
            sum(r["latency_ms"] for r in raw_results) / len(raw_results)
            if raw_results else 0
        )
        metrics["wall_time_s"] = round(time.monotonic() - start, 1)

        all_results[name] = metrics

        # Save per-strategy raw results
        results_path = RESULTS_DIR / f"{run_id}_{name}.json"
        with open(results_path, "w") as f:
            json.dump(
                {"strategy": strategy_config, "metrics": metrics, "samples": raw_results},
                f,
                indent=2,
            )
        logger.info("ab_strategy_results_saved", path=str(results_path))

        # Log to Snowflake if enabled
        if log_to_snowflake and settings.snowflake_enabled:
            try:
                from analytics.snowflake_client import SnowflakeClient
                sf = SnowflakeClient()
                sf.log_eval_run(metrics_dict=metrics, strategy_name=name)
            except Exception as e:
                logger.warning("snowflake_eval_log_failed", error=str(e))

    # Print comparison table
    _print_comparison_table(all_results)

    # Save combined results
    combined_path = RESULTS_DIR / f"{run_id}_comparison.json"
    with open(combined_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info("ab_comparison_complete", results_path=str(combined_path))

    return all_results


def _print_comparison_table(results: dict) -> None:
    """
    Print a formatted comparison table to stdout.

    Args:
        results: Dict mapping strategy_name → metrics dict.
    """
    metrics_keys = [
        "faithfulness",
        "answer_relevancy",
        "context_recall",
        "context_precision",
        "latency_avg_ms",
    ]

    col_w = 28
    num_w = 14

    header = f"{'Strategy':<{col_w}}" + "".join(
        f"{k:>{num_w}}" for k in metrics_keys
    )
    separator = "-" * len(header)

    print("\n" + separator)
    print("RAGAS Evaluation Comparison")
    print(separator)
    print(header)
    print(separator)

    for strategy_name, metrics in results.items():
        row = f"{strategy_name:<{col_w}}"
        for key in metrics_keys:
            val = metrics.get(key, 0)
            if key == "latency_avg_ms":
                row += f"{val:>{num_w}.0f}"
            else:
                row += f"{val:>{num_w}.4f}"
        print(row)

    print(separator + "\n")

    # Highlight winner for each metric
    print("Best per metric:")
    for key in metrics_keys:
        if key == "latency_avg_ms":
            winner = min(results.items(), key=lambda x: x[1].get(key, float("inf")))
            print(f"  {key}: {winner[0]} ({winner[1].get(key, 0):.0f} ms)")
        else:
            winner = max(results.items(), key=lambda x: x[1].get(key, 0))
            print(f"  {key}: {winner[0]} ({winner[1].get(key, 0):.4f})")
    print()
