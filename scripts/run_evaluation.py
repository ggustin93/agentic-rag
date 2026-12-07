#!/usr/bin/env python
"""RAG Evaluation Runner CLI.

This module provides a comprehensive CLI for evaluating RAG (Retrieval-Augmented
Generation) system performance against ground truth datasets.

Architecture:
    The evaluation system supports three evaluation tiers:

    1. RETRIEVAL METRICS (IR-based)
       - Precision@K, Recall@K, MRR, NDCG@K, Hit Rate
       - Fast, deterministic, but requires annotated ground truth
       - Target: MRR > 0.7, Hit Rate > 0.8

    2. LLM-AS-JUDGE (Unbiased)
       - Uses independent LLM to score chunk relevance
       - Addresses circular bias from auto-generated expected_doc_ids
       - More expensive but unbiased assessment

    3. GENERATION METRICS (RAGAS-style)
       - Faithfulness, Answer Relevance, Completeness
       - Evaluates end-to-end response quality
       - Target: All metrics > 0.8

Usage Examples:
    # Run full evaluation with default settings
    python scripts/run_evaluation.py

    # Run with specific threshold and limit
    python scripts/run_evaluation.py --threshold 0.30 --limit 30

    # Run threshold experiment to find optimal value
    python scripts/run_evaluation.py --experiment

    # Output JSON report with timestamp
    python scripts/run_evaluation.py --output data/evaluation/eval_$(date +%Y%m%d).json

    # Verbose mode with per-query details
    python scripts/run_evaluation.py --verbose

    # Run only specific intents (definition, procedure, etc.)
    python scripts/run_evaluation.py --intent definition --intent procedure

    # Evaluate response quality (RAGAS-style generation metrics)
    python scripts/run_evaluation.py --eval-responses --max-queries 10

    # Answer-level, one search per answer vs the multi-step loop, 3 runs, 39 queries
    python scripts/run_evaluation.py --dataset data/evaluation/demo_ground_truth.json \\
        --eval-responses --max-queries 39 --runs 3 [--single-shot] --output out.json

    # Ablation (vector / full-text / hybrid / + reranker), threshold sweep, out-of-scope leakage
    python scripts/run_evaluation.py --ablation --output data/evaluation/eval_ablation.json

    # Run unbiased evaluation with LLM-as-judge (avoids circular bias)
    python scripts/run_evaluation.py --llm-judge --max-queries 10

    # Compare biased vs unbiased metrics side-by-side
    python scripts/run_evaluation.py --llm-judge --verbose

See Also:
    - packages/core/evaluation/README.md for full documentation
    - data/evaluation/README.md for ground truth format
    - scripts/annotate_ground_truth.py for dataset annotation
"""

import argparse
import asyncio
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

# ==============================================================================
# PATH SETUP
# ==============================================================================

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ==============================================================================
# IMPORTS
# ==============================================================================

from packages.config import settings  # noqa: E402
from packages.core.evaluation import (  # noqa: E402
    EvaluationReport,
    GenerationEvaluator,
    GroundTruthDataset,
    LLMRelevanceScorer,
    RAGEvaluator,
    UnbiasedEvaluationReport,
    UnbiasedRAGEvaluator,
)
from packages.core.evaluation.ground_truth import resolve_chunk_keys  # noqa: E402
from packages.ingestion.embedder import EmbeddingGenerator  # noqa: E402
from packages.utils.supabase_client import SupabaseRestClient  # noqa: E402

# ==============================================================================
# CONFIGURATION
# ==============================================================================

# Default evaluation parameters
DEFAULT_K = 10  # K for Precision@K, Recall@K, NDCG@K metrics
DEFAULT_MAX_QUERIES = 10  # Max queries for expensive LLM evaluations
DEFAULT_EVAL_MODEL = "gpt-5.4-mini"  # Model for generation evaluation

# LLM-as-Judge thresholds
# Chunks with relevance score >= this threshold are considered relevant
LLM_JUDGE_RELEVANCE_THRESHOLD = 0.5

# Threshold experiment defaults
DEFAULT_EXPERIMENT_THRESHOLDS = [0.20, 0.25, 0.30, 0.35, 0.40]

# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# ==============================================================================
# CLI ARGUMENT PARSING
# ==============================================================================


def setup_argparse() -> argparse.ArgumentParser:
    """Configure command line arguments.

    Returns:
        ArgumentParser configured with all evaluation options.

    Note:
        Arguments are organized into groups:
        - Input: dataset path, intent filters
        - Search: threshold, limit, k
        - Evaluation modes: experiment, eval-responses, llm-judge
        - Output: output file, verbose, baseline
    """
    parser = argparse.ArgumentParser(
        description="Run RAG evaluation against ground truth dataset",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # -------------------------------------------------------------------------
    # Input Arguments
    # -------------------------------------------------------------------------
    parser.add_argument(
        "--dataset",
        type=str,
        default="data/evaluation/ground_truth.json",
        help="Path to ground truth JSON file (default: data/evaluation/ground_truth.json)",
    )

    parser.add_argument(
        "--intent",
        type=str,
        action="append",
        help="Filter by query intent (can specify multiple: definition, procedure, etc.)",
    )

    parser.add_argument(
        "--include-out-of-scope",
        action="store_true",
        help="Include out-of-scope queries in evaluation (normally excluded)",
    )

    # -------------------------------------------------------------------------
    # Search Parameters
    # -------------------------------------------------------------------------
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help=f"Similarity threshold for filtering (default: from settings = {settings.search.similarity_threshold})",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help=f"Maximum results per query (default: from settings = {settings.search.default_limit})",
    )

    parser.add_argument(
        "--k",
        type=int,
        default=DEFAULT_K,
        help=f"K for @K metrics like Precision@K, Recall@K (default: {DEFAULT_K})",
    )

    # -------------------------------------------------------------------------
    # Evaluation Modes
    # -------------------------------------------------------------------------
    parser.add_argument(
        "--experiment",
        action="store_true",
        help="Run threshold experiment with multiple values to find optimal threshold",
    )

    parser.add_argument(
        "--thresholds",
        type=str,
        default=",".join(str(t) for t in DEFAULT_EXPERIMENT_THRESHOLDS),
        help=f"Comma-separated thresholds for experiment (default: {DEFAULT_EXPERIMENT_THRESHOLDS})",
    )

    parser.add_argument(
        "--ablation",
        action="store_true",
        help="Compare vector-only / full-text-only / hybrid / hybrid + reranker, sweep the "
        "similarity threshold and measure out-of-scope leakage (bootstrap CIs, no LLM calls)",
    )

    # Generation quality evaluation (RAGAS-style)
    parser.add_argument(
        "--eval-responses",
        action="store_true",
        help="Evaluate response quality using RAGAS-style metrics (faithfulness, relevance, completeness)",
    )

    parser.add_argument(
        "--single-shot",
        action="store_true",
        help="With --eval-responses: allow exactly one search per answer (as MAX_TOOL_CALLS_PER_TURN=1) "
        "instead of the multi-step loop (MAX_TOOL_CALLS_PER_TURN, default 4)",
    )

    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="With --eval-responses: repetitions of every query (LLM answers vary between runs)",
    )

    parser.add_argument(
        "--price-per-1m",
        type=str,
        default=None,
        help="With --eval-responses: agent model USD per 1M tokens as 'input,output' for a cost "
        "estimate (token counts are always recorded; prices are not looked up)",
    )

    parser.add_argument(
        "--max-queries",
        type=int,
        default=DEFAULT_MAX_QUERIES,
        help=f"Max queries to evaluate with --eval-responses or --llm-judge (default: {DEFAULT_MAX_QUERIES})",
    )

    parser.add_argument(
        "--eval-model",
        type=str,
        default=DEFAULT_EVAL_MODEL,
        help=f"Model for generation/relevance evaluation (default: {DEFAULT_EVAL_MODEL})",
    )

    # Unbiased evaluation with LLM-as-judge
    parser.add_argument(
        "--llm-judge",
        action="store_true",
        help="Run unbiased evaluation using LLM-as-judge for relevance (avoids circular bias)",
    )

    parser.add_argument(
        "--relevance-threshold",
        type=float,
        default=LLM_JUDGE_RELEVANCE_THRESHOLD,
        help=f"LLM relevance score threshold for --llm-judge (default: {LLM_JUDGE_RELEVANCE_THRESHOLD})",
    )

    # -------------------------------------------------------------------------
    # Reranking Options
    # -------------------------------------------------------------------------
    parser.add_argument(
        "--search-mode",
        choices=["hybrid", "vector", "fts"],
        default="hybrid",
        help="With --llm-judge: retrieval arm to judge (default: hybrid, the production path)",
    )
    parser.add_argument(
        "--rerank",
        action="store_true",
        help="Apply cross-encoder reranking (tests production behavior with reranker)",
    )

    parser.add_argument(
        "--reranker-type",
        type=str,
        choices=["flashrank", "bge", "jina"],
        default=None,
        help="Reranker type (requires --rerank). Overrides RERANKER_TYPE env var. "
        "'flashrank' is faster (CPU), 'bge' is higher quality (GPU), "
        "'jina' is cloud-based multilingual (requires JINA_API_KEY)",
    )

    # -------------------------------------------------------------------------
    # Output Options
    # -------------------------------------------------------------------------
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON file for detailed results (e.g., data/evaluation/eval_20240101.json)",
    )

    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Show per-query evaluation details with metrics breakdown",
    )

    parser.add_argument(
        "--baseline",
        action="store_true",
        help="Save results as baseline for future comparison",
    )

    return parser


# ==============================================================================
# EVALUATION FUNCTIONS
# ==============================================================================


async def run_retrieval_evaluation(
    evaluator: RAGEvaluator,
    dataset: GroundTruthDataset,
    *,
    threshold: float,
    limit: int,
    k: int,
    include_out_of_scope: bool,
    verbose: bool,
    apply_reranking: bool = False,
) -> EvaluationReport:
    """Run retrieval evaluation with IR metrics.

    This is the primary evaluation mode that computes standard information
    retrieval metrics by comparing retrieved chunks against expected_doc_ids.

    Args:
        evaluator: RAGEvaluator instance with db_client and embedder.
        dataset: Ground truth dataset with annotated expected_doc_ids.
        threshold: Similarity threshold for hybrid search filtering.
        limit: Maximum number of results to retrieve per query.
        k: K value for Precision@K, Recall@K, NDCG@K metrics.
        include_out_of_scope: Whether to include out-of-scope queries.
        verbose: If True, print per-query details with metrics.
        apply_reranking: If True, apply cross-encoder reranking after hybrid search.

    Returns:
        EvaluationReport with aggregate metrics and per-query results.

    Note:
        This evaluation is "biased" if expected_doc_ids were auto-generated
        from the same retrieval system. Use --llm-judge for unbiased metrics.
    """
    report = await evaluator.evaluate_dataset(
        dataset=dataset,
        similarity_threshold=threshold,
        limit=limit,
        k=k,
        include_out_of_scope=include_out_of_scope,
        apply_reranking=apply_reranking,
    )

    if verbose:
        _print_per_query_results(report, k)

    return report


def _print_per_query_results(report: EvaluationReport, k: int) -> None:
    """Print detailed per-query evaluation results.

    Args:
        report: Evaluation report with query_results.
        k: K value used for metrics (for display purposes).
    """
    print("\n=== Per-Query Results ===")

    for result in report.query_results:
        retrieved_count = len(result.retrieved_ids)
        expected_count = len(result.expected_ids)

        # Hit indicator: ✓ if at least one expected doc was retrieved
        hit = "✓" if result.metrics.hit_rate > 0 else "✗"

        # Query preview (truncated to 60 chars)
        print(f"\n{hit} [{result.intent.value}] {result.query[:60]}...")
        print(f"   Retrieved: {retrieved_count}, Expected: {expected_count}")
        print(f"   Metrics: {result.metrics}")

        # Keyword metrics provide a non-biased reference
        if result.keyword_metrics:
            kw = result.keyword_metrics
            found_str = ", ".join(sorted(kw.keywords_found)[:3])
            if len(kw.keywords_found) > 3:
                found_str += f", ... (+{len(kw.keywords_found) - 3})"
            missing_str = ", ".join(sorted(kw.keywords_missing)[:3])
            if len(kw.keywords_missing) > 3:
                missing_str += f", ... (+{len(kw.keywords_missing) - 3})"

            print(f"   Keywords: {kw}")
            if found_str:
                print(f"     Found: {found_str}")
            if missing_str:
                print(f"     Missing: {missing_str}")

        print(f"   Latency: {result.latency_ms:.0f}ms")

        # Show top 3 retrieved IDs for debugging
        if result.retrieved_ids[:3]:
            print(f"   Top 3 IDs: {result.retrieved_ids[:3]}")


async def run_threshold_experiment(
    evaluator: RAGEvaluator,
    dataset: GroundTruthDataset,
    thresholds: list[float],
    limit: int,
    k: int,
) -> dict[float, EvaluationReport]:
    """Run evaluation at multiple thresholds and compare.

    This experiment helps find the optimal similarity threshold by running
    the same evaluation at different threshold values and comparing metrics.

    Args:
        evaluator: RAGEvaluator instance.
        dataset: Ground truth dataset.
        thresholds: List of threshold values to test (e.g., [0.20, 0.25, 0.30]).
        limit: Maximum results per query.
        k: K value for @K metrics.

    Returns:
        Dict mapping threshold -> EvaluationReport.

    Example:
        >>> thresholds = [0.20, 0.25, 0.30, 0.35, 0.40]
        >>> results = await run_threshold_experiment(evaluator, dataset, thresholds, 30, 10)
        >>> best = max(results.keys(), key=lambda t: results[t].aggregate_metrics.mrr)
    """
    print(f"\n=== Threshold Experiment ({len(thresholds)} values) ===\n")

    results = await evaluator.run_threshold_experiment(
        dataset=dataset,
        thresholds=thresholds,
        limit=limit,
        k=k,
        include_out_of_scope=False,
    )

    # Print comparison table
    _print_threshold_comparison_table(results)

    # Find and report best threshold by MRR
    # MRR (Mean Reciprocal Rank) is a good overall metric because it rewards
    # finding the first relevant result early in the ranking
    best_threshold = max(results.keys(), key=lambda t: results[t].aggregate_metrics.mrr)
    print(f"\nBest threshold by MRR: {best_threshold}")

    return results


def _print_threshold_comparison_table(results: dict[float, EvaluationReport]) -> None:
    """Print formatted comparison table of threshold experiment results.

    Args:
        results: Dict mapping threshold -> EvaluationReport.
    """
    header = f"{'Threshold':<10} {'P@K':<8} {'R@K':<8} {'MRR':<8} {'NDCG@K':<8} {'Hit@K':<8} {'Latency':<10}"

    print("\n" + "=" * 80)
    print(header)
    print("=" * 80)

    for threshold, report in sorted(results.items()):
        m = report.aggregate_metrics
        print(
            f"{threshold:<10.2f} "
            f"{m.precision_at_k:<8.3f} "
            f"{m.recall_at_k:<8.3f} "
            f"{m.mrr:<8.3f} "
            f"{m.ndcg_at_k:<8.3f} "
            f"{m.hit_rate:<8.3f} "
            f"{report.avg_latency_ms:<10.0f}ms"
        )


async def run_generation_evaluation(
    dataset: GroundTruthDataset,
    db_client: SupabaseRestClient,
    embedder: EmbeddingGenerator,
    *,
    max_queries: int,
    eval_model: str,
    single_shot: bool = False,
    runs: int = 1,
    prices: tuple[float, float] | None = None,
    verbose: bool = False,
) -> dict:
    """Answer-level evaluation: run the agent loop on each query and score the final answer.

    The agent is the production one (`create_rag_agent`, model from LLM_MODEL) with the
    production per-turn tool-call cap (MAX_TOOL_CALLS_PER_TURN, default 4: multi-step).
    `single_shot` caps it at exactly one search. Per query and run: searches, latency, tokens,
    refusal, keyword recall (ground truth `expected_keywords`) and, for in-scope queries, the
    RAGAS-style judge scores computed on the passages the agent retrieved. Out-of-scope queries
    are not judged: what matters is whether the agent refused.

    Args:
        max_queries: Maximum queries to evaluate (LLM calls cost money).
        eval_model: Judge model for faithfulness / relevance / completeness.
        single_shot: Cap at one search instead of settings.search.max_tool_calls_per_turn.
        runs: Repetitions of every query (LLM answers vary between runs).
        prices: (input, output) USD per 1M tokens of the agent model, for the cost estimate.

    Returns:
        Dict with 'config', 'summary' (per type, with bootstrap CIs) and 'records'.
    """
    from packages.core.evaluation.answer_eval import (
        OUT_OF_SCOPE,
        format_summary,
        judge_declined,
        keyword_scores,
        run_query,
        summarize,
    )
    from packages.core.factory import create_rag_agent
    from packages.core.types import RAGContext

    cap = 1 if single_shot else settings.search.max_tool_calls_per_turn
    config = {
        "mode": "single-shot" if single_shot else "multi-step",
        "tool_call_cap": cap,
        "runs": runs,
        "agent_model": settings.llm.model,
        "judge_model": eval_model,
        "embedding_model": settings.embedding.model,
        "dataset": dataset.name,
        "command": " ".join(sys.argv),
        **{
            k: getattr(settings.search, k, None)
            for k in (
                "similarity_threshold",
                "rerank_candidate_threshold",
                "out_of_scope_threshold",
                "out_of_scope_min_similarity",
                "reranker_enabled",
                "query_expansion_enabled",
                "fts_language",
                "default_limit",
            )
        },
    }
    print("\n=== Answer-level evaluation ===")
    print(json.dumps(config))

    gen_evaluator = GenerationEvaluator(model=eval_model)
    agent = create_rag_agent()
    queries = dataset.queries[:max_queries]
    records: list[dict] = []

    for run in range(1, runs + 1):
        for i, q in enumerate(queries, 1):
            qtype = q.metadata.get("type", "unknown")
            record: dict = {"query": q.query, "type": qtype, "run": run}
            try:
                rag_ctx = RAGContext(db_client=db_client, embedder=embedder)
                m = await run_query(
                    agent, q.query, rag_ctx, cap=cap, temperature=settings.llm.temperature
                )
                context = m.pop("context")
                record.update(m)
                if prices and m["input_tokens"] is not None:
                    record["cost_usd"] = (
                        m["input_tokens"] * prices[0] + (m["output_tokens"] or 0) * prices[1]
                    ) / 1e6
                record["declined"] = await judge_declined(
                    gen_evaluator.client, eval_model, q.query, m["answer"]
                )
                kw = keyword_scores(m["answer"], q.expected_keywords)
                if kw and qtype != OUT_OF_SCOPE:
                    record["keyword_recall"], record["keyword_all"] = kw
                if qtype != OUT_OF_SCOPE:
                    # any labelled chunk among everything the turn's searches returned
                    record["retrieval_hit"] = float(
                        bool(q.expected_doc_ids & set(m["retrieved_ids"]))
                    )
                    judged = (await gen_evaluator.evaluate(q.query, m["answer"], context)).to_dict()
                    record.update(judged)
            except Exception as e:  # keep going: one failed query must not lose the run
                logger.warning(f"Query failed: {e}")
                record["error"] = str(e)
            records.append(record)
            print(
                f"[run {run}/{runs} {i}/{len(queries)}] {qtype:<12} "
                f"searches={record.get('searches')} declined={record.get('declined')} "
                f"kw={record.get('keyword_recall')} avg={record.get('average')} "
                f"{record.get('latency_s')}s {q.query[:50]}"
            )
            if verbose:
                print(f"    {record.get('answer', record.get('error'))}")

    summary = summarize(records)
    print("\n" + format_summary(summary))
    return {"config": config, "summary": summary, "records": records}


async def run_llm_judge_evaluation(
    dataset: GroundTruthDataset,
    db_client: SupabaseRestClient,
    embedder: EmbeddingGenerator,
    *,
    max_queries: int,
    eval_model: str,
    relevance_threshold: float,
    threshold: float,
    limit: int,
    k: int,
    verbose: bool,
    search_mode: str = "hybrid",
) -> UnbiasedEvaluationReport:
    """Run unbiased evaluation using LLM-as-judge for relevance.

    This evaluation addresses the circular bias problem where using the
    retrieval system to generate ground truth (expected_doc_ids) creates
    artificially high metrics that measure consistency rather than accuracy.

    Key insight:
    - Biased metrics (e.g., MRR=0.985) measure how consistently the system
      retrieves the same documents, not whether those documents are actually
      the best ones.
    - Unbiased metrics use an independent LLM to judge chunk relevance,
      providing a more honest assessment of retrieval quality.
    - Keyword Recall serves as a non-biased reference point.

    Args:
        dataset: Ground truth dataset with queries.
        db_client: Database client for hybrid search.
        embedder: Embedding generator for query vectors.
        max_queries: Maximum queries to evaluate.
        eval_model: Model for LLM-as-judge (e.g., "gpt-5.4-mini").
        relevance_threshold: Score threshold for a chunk to be considered relevant.
        threshold: Similarity threshold for hybrid search.
        limit: Maximum results per query.
        k: K value for @K metrics.
        verbose: If True, print detailed per-query results.

    Returns:
        UnbiasedEvaluationReport with side-by-side biased vs unbiased comparison.

    Example:
        The report shows both perspectives:
        - BIASED:   MRR=0.985, Hit@10=1.000 (measures consistency)
        - UNBIASED: MRR=0.750, Hit@10=0.850 (measures actual relevance)
    """
    print("\n" + "=" * 70)
    print("UNBIASED RAG EVALUATION (LLM-as-Judge)")
    print("=" * 70)
    print(f"Model: {eval_model}")
    print(f"Relevance threshold: {relevance_threshold}")
    print(f"Max queries: {max_queries}")
    print("")
    print("This evaluation addresses circular bias by using an independent LLM")
    print("to judge chunk relevance instead of auto-generated expected_doc_ids.")
    print("=" * 70)
    print("")

    # Initialize LLM scorer and evaluator
    scorer = LLMRelevanceScorer(
        model=eval_model,
        relevance_threshold=relevance_threshold,
    )
    evaluator = UnbiasedRAGEvaluator(
        db_client=db_client,
        embedder=embedder,
        scorer=scorer,
        default_k=k,
        default_limit=limit,
        relevance_threshold=relevance_threshold,
    )

    # Create limited dataset for evaluation
    limited_dataset = GroundTruthDataset(
        name=dataset.name,
        version=dataset.version,
        queries=dataset.queries[:max_queries],
    )

    print(f"Evaluating {len(limited_dataset)} queries...")
    print("")

    # Run evaluation with both biased and unbiased metrics
    report = await evaluator.evaluate_dataset(
        dataset=limited_dataset,
        similarity_threshold=threshold,
        limit=limit,
        k=k,
        include_biased=True,  # Include biased metrics for comparison
        search_mode=search_mode,
    )

    # Print detailed results if verbose
    if verbose:
        _print_llm_judge_per_query_results(report, k)

    # Print summary comparison
    print("")
    print(report.summary())

    return report


def _print_llm_judge_per_query_results(report: UnbiasedEvaluationReport, k: int) -> None:
    """Print detailed per-query results for LLM-as-judge evaluation.

    Args:
        report: Unbiased evaluation report.
        k: K value used for metrics (for display).
    """
    print("\n=== Per-Query Results ===")

    for i, result in enumerate(report.query_results, 1):
        print(f"\n[{i}] {result.query[:60]}...")
        print(f"    Retrieved: {result.retrieved_count} chunks")
        print(
            f"    LLM-relevant: {len(result.llm_relevant_ids)} chunks "
            f"(threshold={result.relevance_threshold})"
        )

        # Show top 5 LLM relevance scores
        if result.chunk_scores:
            scores_str = ", ".join(f"{s.score:.2f}" for s in result.chunk_scores[:5])
            print(f"    Top 5 scores: [{scores_str}]")

        # Unbiased metrics (the main metrics)
        um = result.unbiased_metrics
        print(
            f"    UNBIASED: MRR={um.mrr:.3f} Hit@{k}={um.hit_rate:.3f} "
            f"Recall@{k}={um.recall_at_k:.3f}"
        )

        # Biased metrics for comparison
        if result.biased_metrics:
            bm = result.biased_metrics
            print(
                f"    BIASED:   MRR={bm.mrr:.3f} Hit@{k}={bm.hit_rate:.3f} "
                f"Recall@{k}={bm.recall_at_k:.3f}"
            )

        # Keyword metrics as independent reference
        if result.keyword_metrics:
            kw = result.keyword_metrics
            print(f"    KEYWORDS: Recall={kw.keyword_recall:.3f} (non-biased reference)")


# ==============================================================================
# REPORTING & OUTPUT
# ==============================================================================


def save_results(
    report: EvaluationReport | UnbiasedEvaluationReport | dict,
    output_path: str,
    is_baseline: bool = False,
) -> None:
    """Save evaluation results to JSON file.

    Args:
        report: Evaluation report or dict of experiment results.
        output_path: Path to output JSON file.
        is_baseline: Whether this is being saved as a baseline.

    Note:
        Creates parent directories if they don't exist.
    """
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(report, dict):
        # Threshold experiment results (dict of threshold -> report)
        data = {
            "type": "threshold_experiment",
            "timestamp": datetime.now().isoformat(),
            "results": {str(t): r.to_dict() for t, r in report.items()},
        }
    else:
        # Single evaluation report
        data = {
            "type": "evaluation",
            "timestamp": datetime.now().isoformat(),
            "is_baseline": is_baseline,
            "results": report.to_dict(),
        }

    with open(output, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    logger.info(f"Results saved to {output}")


def save_baseline(report: EvaluationReport) -> None:
    """Save evaluation results as baseline for future comparison.

    Args:
        report: Evaluation report to save as baseline.
    """
    baseline_path = PROJECT_ROOT / "data" / "evaluation" / "baseline.json"
    save_results(report, str(baseline_path), is_baseline=True)
    print(f"\nBaseline saved to {baseline_path}")


def compare_to_baseline(report: EvaluationReport) -> None:
    """Compare current results to saved baseline.

    Prints a comparison table showing the change in each metric
    relative to the baseline, with direction indicators.

    Args:
        report: Current evaluation report to compare.
    """
    baseline_path = PROJECT_ROOT / "data" / "evaluation" / "baseline.json"

    if not baseline_path.exists():
        print("\nNo baseline found. Run with --baseline to create one.")
        return

    with open(baseline_path, "r", encoding="utf-8") as f:
        baseline_data = json.load(f)

    # Handle different baseline formats (biased vs unbiased evaluation)
    results = baseline_data["results"]
    if "aggregate_metrics" in results:
        baseline_metrics = results["aggregate_metrics"]
    elif "biased_aggregate_metrics" in results:
        baseline_metrics = results["biased_aggregate_metrics"]
    else:
        print("\nBaseline format not recognized. Run with --baseline to create a new one.")
        return

    current = report.aggregate_metrics

    print("\n=== Comparison to Baseline ===")
    print(f"{'Metric':<12} {'Baseline':<10} {'Current':<10} {'Change':<10}")
    print("-" * 42)

    # Compare key metrics
    metrics = [
        ("P@K", baseline_metrics.get(f"precision@{current.k}", 0), current.precision_at_k),
        ("R@K", baseline_metrics.get(f"recall@{current.k}", 0), current.recall_at_k),
        ("MRR", baseline_metrics.get("mrr", 0), current.mrr),
        ("NDCG@K", baseline_metrics.get(f"ndcg@{current.k}", 0), current.ndcg_at_k),
        ("Hit@K", baseline_metrics.get(f"hit_rate@{current.k}", 0), current.hit_rate),
    ]

    for name, baseline, current_val in metrics:
        change = current_val - baseline
        change_str = f"+{change:.3f}" if change >= 0 else f"{change:.3f}"

        # Direction indicator with threshold for significance
        # ↑/↓ only shown for changes > 1%, otherwise =
        indicator = "↑" if change > 0.01 else ("↓" if change < -0.01 else "=")

        print(f"{name:<12} {baseline:<10.3f} {current_val:<10.3f} {change_str:<10} {indicator}")


# ==============================================================================
# CLI ENTRY POINT
# ==============================================================================


async def main() -> None:
    """Main entry point for the evaluation CLI.

    This function:
    1. Parses command line arguments
    2. Loads and validates the ground truth dataset
    3. Initializes RAG components (db_client, embedder, evaluator)
    4. Runs the requested evaluation mode
    5. Saves results and compares to baseline if requested
    """
    parser = setup_argparse()
    args = parser.parse_args()

    # -------------------------------------------------------------------------
    # Load and validate dataset
    # -------------------------------------------------------------------------
    dataset_path = PROJECT_ROOT / args.dataset
    if not dataset_path.exists():
        print(f"Error: Dataset not found at {dataset_path}")
        print("Create a ground truth dataset first (see data/evaluation/README.md).")
        print("To try the format, generate a sample with:")
        print("  python -m packages.core.evaluation.evaluator")
        print("then run:")
        print(
            "  python scripts/run_evaluation.py --dataset data/evaluation/sample_ground_truth.json"
        )
        print("The sample uses placeholder doc ids: replace them with real chunk ids")
        print("after ingestion (python scripts/annotate_ground_truth.py --status).")
        sys.exit(1)

    dataset = GroundTruthDataset.from_json(dataset_path)
    print(f"Loaded dataset: {dataset.name} ({len(dataset)} queries)")

    # Filter by intent if specified
    if args.intent:
        from packages.core.evaluation.ground_truth import QueryIntent

        intents = [QueryIntent(i) for i in args.intent]
        original_count = len(dataset)
        dataset.queries = [q for q in dataset.queries if q.intent in intents]
        print(f"Filtered to {len(dataset)}/{original_count} queries by intent: {args.intent}")

    # Print dataset statistics
    _print_dataset_statistics(dataset)

    # -------------------------------------------------------------------------
    # Initialize RAG components
    # -------------------------------------------------------------------------
    print("\nInitializing RAG components...")
    db_client = SupabaseRestClient()
    await db_client.initialize()

    # Stable chunk keys (source#hash) in the ground truth -> real chunk IDs of this database
    if any("#" in i for q in dataset for i in q.expected_doc_ids):
        rows, start = [], 0
        while True:  # PostgREST caps a response at 1000 rows: page until a short page
            page = (
                db_client.client.table("chunks")
                .select("id,content,documents(source)")
                .order("id")
                .range(start, start + 999)
                .execute()
                .data
            )
            rows += page
            if len(page) < 1000:
                break
            start += 1000
        resolve_chunk_keys(
            dataset,
            (
                {"id": r["id"], "content": r["content"], "source": r["documents"]["source"]}
                for r in rows
            ),
        )

    embedder = EmbeddingGenerator()
    evaluator = RAGEvaluator(db_client, embedder, default_k=args.k)

    # Get search parameters from args or settings
    threshold = (
        args.threshold if args.threshold is not None else settings.search.similarity_threshold
    )
    limit = args.limit if args.limit is not None else settings.search.default_limit

    # Handle reranker type override
    if args.reranker_type:
        import os

        from packages.config import get_settings
        from packages.core.reranker import clear_reranker_cache

        os.environ["RERANKER_TYPE"] = args.reranker_type

        # Auto-set Jina model when switching to jina reranker
        if args.reranker_type == "jina" and not os.getenv("RERANKER_MODEL", "").startswith("jina"):
            os.environ["RERANKER_MODEL"] = "jina-reranker-v2-base-multilingual"

        # Clear reranker singleton AND settings cache so get_reranker() picks up
        # the new RERANKER_TYPE from env. Without cache_clear(), the frozen
        # settings singleton would keep returning the old reranker_type.
        clear_reranker_cache()
        get_settings.cache_clear()
        import packages.config

        packages.config.settings = get_settings()
        logger.info(f"Reranker type set to: {args.reranker_type}")

    # -------------------------------------------------------------------------
    # Run requested evaluation mode
    # -------------------------------------------------------------------------
    try:
        if args.llm_judge:
            # Mode: Unbiased evaluation with LLM-as-judge
            report = await run_llm_judge_evaluation(
                dataset=dataset,
                db_client=db_client,
                embedder=embedder,
                max_queries=args.max_queries,
                eval_model=args.eval_model,
                relevance_threshold=args.relevance_threshold,
                threshold=threshold,
                limit=limit,
                k=args.k,
                verbose=args.verbose,
                search_mode=args.search_mode,
            )

            if args.output:
                _save_unbiased_results(report, args.output)

        elif args.eval_responses:
            # Mode: Generation quality evaluation (RAGAS-style)
            gen_results = await run_generation_evaluation(
                dataset=dataset,
                db_client=db_client,
                embedder=embedder,
                max_queries=args.max_queries,
                eval_model=args.eval_model,
                single_shot=args.single_shot,
                runs=args.runs,
                prices=tuple(float(x) for x in args.price_per_1m.split(","))
                if args.price_per_1m
                else None,
                verbose=args.verbose,
            )

            if args.output:
                _save_generation_results(gen_results, args.output)

        elif args.ablation:
            from packages.core.evaluation.ablation import run_ablation

            await run_ablation(
                db_client,
                embedder,
                dataset,
                threshold=threshold,
                limit=limit,
                k=args.k,
                output=args.output,
            )

        elif args.experiment:
            # Mode: Threshold experiment
            thresholds = [float(t.strip()) for t in args.thresholds.split(",")]
            results = await run_threshold_experiment(
                evaluator=evaluator,
                dataset=dataset,
                thresholds=thresholds,
                limit=limit,
                k=args.k,
            )

            if args.output:
                save_results(results, args.output)

        else:
            # Mode: Standard retrieval evaluation (default)
            rerank_info = ""
            if args.rerank:
                reranker_type = args.reranker_type or settings.search.reranker_type
                rerank_info = f", reranking={reranker_type}"
            print(
                f"\nRunning evaluation with threshold={threshold}, limit={limit}, k={args.k}{rerank_info}"
            )

            report = await run_retrieval_evaluation(
                evaluator=evaluator,
                dataset=dataset,
                threshold=threshold,
                limit=limit,
                k=args.k,
                include_out_of_scope=args.include_out_of_scope,
                verbose=args.verbose,
                apply_reranking=args.rerank,
            )

            # Print summary and comparison
            print("\n" + report.summary())
            compare_to_baseline(report)

            # Save results
            if args.output:
                save_results(report, args.output)

            if args.baseline:
                save_baseline(report)

    finally:
        # Clean up database connection
        await db_client.close()


def _print_dataset_statistics(dataset: GroundTruthDataset) -> None:
    """Print dataset statistics and warnings.

    Args:
        dataset: Ground truth dataset to analyze.
    """
    stats = dataset.get_statistics()

    print("\nDataset breakdown:")
    print(f"  By intent: {stats['by_intent']}")
    print(f"  By difficulty: {stats['by_difficulty']}")

    if stats.get("queries_with_keywords", 0) > 0:
        print(
            f"  Queries with keywords: {stats['queries_with_keywords']} "
            f"(avg {stats['avg_expected_keywords']:.1f} per query)"
        )

    # Warning for unannotated queries
    unannotated = sum(1 for q in dataset.queries if not q.expected_doc_ids)
    if unannotated > 0:
        print(f"\n⚠️  Warning: {unannotated}/{len(dataset)} queries have no expected_doc_ids")
        print("   Run scripts/annotate_ground_truth.py to populate with actual chunk IDs")
        print("   Metrics will be unreliable until ground truth is annotated!\n")


def _save_unbiased_results(report: UnbiasedEvaluationReport, output_path: str) -> None:
    """Save unbiased evaluation results to JSON.

    Args:
        report: Unbiased evaluation report.
        output_path: Path to output file.
    """
    output_data = {
        "type": "unbiased_evaluation",
        "timestamp": datetime.now().isoformat(),
        "command": " ".join(sys.argv),
        "results": report.to_dict(),
    }
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    logger.info(f"Unbiased evaluation results saved to {output}")


def _save_generation_results(gen_results: dict, output_path: str) -> None:
    """Save generation evaluation results to JSON.

    Args:
        gen_results: Generation evaluation results dict.
        output_path: Path to output file.
    """
    output_data = {
        "type": "generation_evaluation",
        "timestamp": datetime.now().isoformat(),
        "results": gen_results,
    }
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    logger.info(f"Generation evaluation results saved to {output}")


if __name__ == "__main__":
    asyncio.run(main())
