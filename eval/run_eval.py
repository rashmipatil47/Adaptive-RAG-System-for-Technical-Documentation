"""
eval/run_eval.py — CLI for running RAGAS evaluations.

Usage:
  python -m eval.run_eval --strategy hybrid_hyde --samples 10
  python -m eval.run_eval --ab-comparison --samples 5
  python -m eval.run_eval --ab-comparison  # Full run on all 20 samples
"""

import argparse
import asyncio

import structlog

logger = structlog.get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Run RAGAS evaluation")
    parser.add_argument(
        "--strategy",
        choices=["dense", "hybrid", "hybrid_hyde"],
        default="hybrid_hyde",
        help="Single strategy to evaluate",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help="Limit to N samples (default: all 20)",
    )
    parser.add_argument(
        "--ab-comparison",
        action="store_true",
        help="Run all three strategies for comparison",
    )
    parser.add_argument(
        "--no-snowflake",
        action="store_true",
        help="Skip Snowflake logging",
    )
    return parser.parse_args()


async def main():
    args = parse_args()

    if args.ab_comparison:
        from eval.ab_comparison import run_ab_comparison
        results = await run_ab_comparison(
            max_samples=args.samples,
            log_to_snowflake=not args.no_snowflake,
        )
        print(f"\nRan A/B comparison across {len(results)} strategies.")
    else:
        from eval.ragas_eval import build_ragas_dataset, run_ragas_evaluation
        hyde_enabled = args.strategy == "hybrid_hyde"
        dataset, raw = await build_ragas_dataset(
            strategy=args.strategy,
            hyde_enabled=hyde_enabled,
            max_samples=args.samples,
        )
        metrics = run_ragas_evaluation(dataset, strategy_name=args.strategy)
        print("\nResults:")
        for k, v in metrics.items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    asyncio.run(main())
