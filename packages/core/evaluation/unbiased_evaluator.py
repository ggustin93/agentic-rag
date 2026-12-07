"""Unbiased RAG Evaluator using LLM-as-Judge for relevance.

Addresses circular evaluation bias by using an independent LLM to assess
chunk relevance instead of relying on auto-generated expected_doc_ids.

The key insight: using the retrieval system to generate ground truth
creates circular bias (MRR=0.985, Hit=1.0 measure consistency, not accuracy).

This evaluator:
1. Retrieves chunks using the RAG system
2. Scores each chunk's relevance using an independent LLM judge
3. Computes IR metrics based on LLM-assessed relevance

Usage:
    from packages.core.evaluation.unbiased_evaluator import UnbiasedRAGEvaluator

    evaluator = UnbiasedRAGEvaluator(db_client, embedder, scorer)
    report = await evaluator.evaluate_dataset(dataset)

    # Compare with biased metrics
    print(f"Unbiased MRR: {report.aggregate_metrics.mrr:.3f}")
"""

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol

from packages.core.evaluation.ground_truth import (
    GroundTruthDataset,
    QueryDifficulty,
    QueryGroundTruth,
    QueryIntent,
)
from packages.core.evaluation.keyword_metrics import (
    KeywordMetrics,
    calculate_aggregate_keyword_metrics,
    calculate_keyword_metrics,
)
from packages.core.evaluation.llm_relevance import (
    ChunkRelevanceScore,
    LLMRelevanceScorer,
)
from packages.core.evaluation.metrics import RetrievalMetrics, calculate_all_metrics

logger = logging.getLogger(__name__)


class Embedder(Protocol):
    """Protocol for embedding generators (duck typing)."""

    async def embed_query(self, query: str) -> List[float]:
        """Generate embedding for a query."""
        ...


class DBClient(Protocol):
    """Protocol for database clients with hybrid search (duck typing)."""

    async def hybrid_search(
        self,
        query_text: str,
        query_embedding: List[float],
        limit: int,
        similarity_threshold: float,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """Execute hybrid search."""
        ...


@dataclass
class UnbiasedQueryResult:
    """Evaluation result for a single query with LLM-judged relevance.

    Contains both biased (expected_doc_ids based) and unbiased (LLM-judge based)
    metrics for comparison.
    """

    query: str
    intent: QueryIntent
    difficulty: QueryDifficulty
    latency_ms: float

    # Retrieved chunks info
    retrieved_ids: List[str]
    retrieved_count: int

    # LLM-judged relevance
    chunk_scores: List[ChunkRelevanceScore]
    llm_relevant_ids: set[str]  # IDs deemed relevant by LLM (score >= threshold)
    relevance_threshold: float

    # Unbiased metrics (based on LLM judge)
    unbiased_metrics: RetrievalMetrics

    # Biased metrics (based on expected_doc_ids) - for comparison
    biased_metrics: Optional[RetrievalMetrics] = None
    expected_ids: Optional[set[str]] = None

    # Keyword metrics (non-biased by design)
    keyword_metrics: Optional[KeywordMetrics] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        result = {
            "query": self.query,
            "intent": self.intent.value,
            "difficulty": self.difficulty.value,
            "latency_ms": round(self.latency_ms, 2),
            "retrieved_count": self.retrieved_count,
            "llm_relevant_count": len(self.llm_relevant_ids),
            "relevance_threshold": self.relevance_threshold,
            "unbiased_metrics": self.unbiased_metrics.to_dict(),
            "chunk_scores": [s.to_dict() for s in self.chunk_scores[:5]],  # Top 5
        }
        if self.biased_metrics:
            result["biased_metrics"] = self.biased_metrics.to_dict()
        if self.keyword_metrics:
            result["keyword_metrics"] = self.keyword_metrics.to_dict()
        return result


@dataclass
class UnbiasedEvaluationReport:
    """Comprehensive evaluation report with unbiased metrics.

    Includes side-by-side comparison of biased vs unbiased metrics
    to demonstrate the impact of circular evaluation bias.
    """

    dataset_name: str
    total_queries: int
    relevance_threshold: float
    llm_model: str

    # Unbiased metrics (LLM-judge based)
    unbiased_aggregate: RetrievalMetrics

    # Biased metrics (expected_doc_ids based) - for comparison
    biased_aggregate: Optional[RetrievalMetrics] = None

    # Keyword metrics (non-biased reference)
    keyword_aggregate: Optional[KeywordMetrics] = None

    # Breakdowns
    by_intent: Dict[str, RetrievalMetrics] = field(default_factory=dict)
    by_difficulty: Dict[str, RetrievalMetrics] = field(default_factory=dict)

    # Per-query results
    query_results: List[UnbiasedQueryResult] = field(default_factory=list)

    # Metadata
    parameters: Dict[str, Any] = field(default_factory=dict)
    avg_latency_ms: float = 0.0

    # Cost tracking
    total_llm_calls: int = 0
    estimated_cost_usd: float = 0.0

    def summary(self) -> str:
        """Generate human-readable summary with bias comparison."""
        lines = [
            f"=== Unbiased RAG Evaluation: {self.dataset_name} ===",
            f"Total queries: {self.total_queries}",
            f"LLM Judge: {self.llm_model} (threshold={self.relevance_threshold})",
            f"LLM calls: {self.total_llm_calls} (~${self.estimated_cost_usd:.2f})",
            f"Avg latency: {self.avg_latency_ms:.0f}ms",
            "",
            "=" * 60,
            "BIAS COMPARISON",
            "=" * 60,
            "",
        ]

        # Unbiased metrics
        lines.append("UNBIASED Metrics (LLM-as-Judge):")
        lines.append(f"  {self.unbiased_aggregate}")

        # Biased metrics if available
        if self.biased_aggregate:
            lines.append("")
            lines.append("BIASED Metrics (expected_doc_ids):")
            lines.append(f"  {self.biased_aggregate}")

            # Show difference
            lines.append("")
            lines.append("Difference (Biased - Unbiased):")
            diff_mrr = self.biased_aggregate.mrr - self.unbiased_aggregate.mrr
            diff_hit = self.biased_aggregate.hit_rate - self.unbiased_aggregate.hit_rate
            diff_recall = self.biased_aggregate.recall_at_k - self.unbiased_aggregate.recall_at_k
            lines.append(
                f"  MRR: {diff_mrr:+.3f}  Hit@K: {diff_hit:+.3f}  Recall@K: {diff_recall:+.3f}"
            )

            if diff_mrr > 0.1:
                lines.append(
                    "  -> High bias detected! Biased metrics significantly overestimate quality."
                )

        # Keyword metrics as reference
        if self.keyword_aggregate:
            lines.append("")
            lines.append("KEYWORD Metrics (human-defined, non-biased reference):")
            lines.append(f"  {self.keyword_aggregate}")

        lines.append("")
        lines.append("=" * 60)

        # Intent breakdown
        if self.by_intent:
            lines.append("")
            lines.append("By Intent (unbiased):")
            for intent, metrics in sorted(self.by_intent.items()):
                lines.append(f"  {intent}: {metrics}")

        # Difficulty breakdown
        if self.by_difficulty:
            lines.append("")
            lines.append("By Difficulty (unbiased):")
            for diff, metrics in sorted(self.by_difficulty.items()):
                lines.append(f"  {diff}: {metrics}")

        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        result = {
            "dataset_name": self.dataset_name,
            "total_queries": self.total_queries,
            "relevance_threshold": self.relevance_threshold,
            "llm_model": self.llm_model,
            "unbiased_aggregate": self.unbiased_aggregate.to_dict(),
            "by_intent": {k: v.to_dict() for k, v in self.by_intent.items()},
            "by_difficulty": {k: v.to_dict() for k, v in self.by_difficulty.items()},
            "parameters": self.parameters,
            "avg_latency_ms": round(self.avg_latency_ms, 2),
            "total_llm_calls": self.total_llm_calls,
            "estimated_cost_usd": round(self.estimated_cost_usd, 4),
            "query_results": [r.to_dict() for r in self.query_results],
        }
        if self.biased_aggregate:
            result["biased_aggregate"] = self.biased_aggregate.to_dict()
        if self.keyword_aggregate:
            result["keyword_aggregate"] = self.keyword_aggregate.to_dict()
        return result


class UnbiasedRAGEvaluator:
    """Unbiased RAG evaluator using LLM-as-judge for relevance.

    This evaluator avoids circular bias by using an independent LLM
    to assess chunk relevance instead of relying on expected_doc_ids
    that were generated by the same retrieval system.

    Args:
        db_client: Database client with hybrid_search method
        embedder: Embedding generator with embed_query method
        scorer: LLM relevance scorer (or None to create default)
        default_k: Default K for @K metrics (default: 10)
        default_limit: Default search result limit (default: 30)
        relevance_threshold: Score threshold for relevant chunks (default: 0.5)
    """

    # Cost estimates per 1K tokens (input + output) for different models
    COST_PER_1K_TOKENS = {
        "gpt-5.4-mini": 0.00120,  # $0.75/1M input + $4.50/1M output
        "gpt-4o-mini": 0.00030,  # $0.15/1M input + $0.60/1M output
        "gpt-4o": 0.005,  # $2.50/1M input + $10/1M output
        "gpt-4": 0.03,
        "gpt-3.5-turbo": 0.001,
        "claude-3-haiku": 0.0005,
    }

    # Estimated tokens per relevance scoring call
    TOKENS_PER_CALL = 800  # ~500 for chunk + ~200 for prompt + ~100 for response

    def __init__(
        self,
        db_client: DBClient,
        embedder: Embedder,
        scorer: Optional[LLMRelevanceScorer] = None,
        default_k: int = 10,
        default_limit: int = 30,
        relevance_threshold: float = 0.5,
    ):
        self.db_client = db_client
        self.embedder = embedder
        self.scorer = scorer or LLMRelevanceScorer(
            model="gpt-5.4-mini",
            relevance_threshold=relevance_threshold,
        )
        self.default_k = default_k
        self.default_limit = default_limit
        self.relevance_threshold = relevance_threshold

    async def evaluate_query(
        self,
        ground_truth: QueryGroundTruth,
        similarity_threshold: float = 0.25,
        limit: Optional[int] = None,
        k: Optional[int] = None,
        include_biased: bool = True,
        **search_kwargs,
    ) -> UnbiasedQueryResult:
        """Evaluate a single query with LLM-judged relevance.

        Args:
            ground_truth: Query with optional expected_doc_ids for comparison
            similarity_threshold: Minimum similarity for retrieval
            limit: Maximum results to retrieve
            k: K for @K metrics
            include_biased: Whether to compute biased metrics for comparison
            **search_kwargs: Additional arguments for hybrid_search

        Returns:
            UnbiasedQueryResult with LLM-judged metrics
        """
        import time

        limit = limit or self.default_limit
        k = k or self.default_k

        start_time = time.perf_counter()

        # Generate embedding
        query_embedding = await self.embedder.embed_query(ground_truth.query)

        # Execute search
        results = await self.db_client.hybrid_search(
            query_text=ground_truth.query,
            query_embedding=query_embedding,
            limit=limit,
            similarity_threshold=similarity_threshold,
            **search_kwargs,
        )

        # Extract retrieved IDs and content
        retrieved_ids = []
        chunks_for_scoring = []
        content_parts = []

        for r in results:
            chunk_id = r.get("chunk_id") or r.get("document_id") or ""
            if chunk_id:
                retrieved_ids.append(str(chunk_id))
                chunks_for_scoring.append(
                    {
                        "chunk_id": str(chunk_id),
                        "content": r.get("content") or r.get("chunk_content") or "",
                    }
                )
                content_parts.append(chunks_for_scoring[-1]["content"])

        # Score chunks with LLM judge
        chunk_scores = await self.scorer.score_chunks_batch(
            query=ground_truth.query,
            chunks=chunks_for_scoring[:k],  # Only score top K for efficiency
        )

        # Determine LLM-judged relevant IDs
        llm_relevant_ids = {
            score.chunk_id
            for score in chunk_scores
            if score.score >= self.relevance_threshold and score.chunk_id
        }

        latency_ms = (time.perf_counter() - start_time) * 1000

        # Calculate unbiased metrics based on LLM judge
        # Nothing judged relevant (or nothing retrieved) is a miss, not the vacuous perfect score
        # calculate_all_metrics gives an empty relevant set: out-of-scope queries are excluded
        # upstream, so every evaluated query has relevant content in the corpus.
        unbiased_metrics = (
            calculate_all_metrics(retrieved_ids=retrieved_ids, relevant_ids=llm_relevant_ids, k=k)
            if llm_relevant_ids
            else RetrievalMetrics(0, 0, 0, 0, 0, k)
        )

        # Calculate biased metrics for comparison (if expected_doc_ids available)
        biased_metrics = None
        expected_ids = None
        if include_biased and ground_truth.expected_doc_ids:
            expected_ids = ground_truth.expected_doc_ids
            biased_metrics = calculate_all_metrics(
                retrieved_ids=retrieved_ids,
                relevant_ids=expected_ids,
                k=k,
            )

        # Calculate keyword metrics (already non-biased)
        keyword_metrics = None
        if ground_truth.expected_keywords:
            retrieved_content = "\n\n".join(content_parts[:k])
            keyword_metrics = calculate_keyword_metrics(
                content=retrieved_content,
                expected_keywords=ground_truth.expected_keywords,
            )

        return UnbiasedQueryResult(
            query=ground_truth.query,
            intent=ground_truth.intent,
            difficulty=ground_truth.difficulty,
            latency_ms=latency_ms,
            retrieved_ids=retrieved_ids,
            retrieved_count=len(retrieved_ids),
            chunk_scores=chunk_scores,
            llm_relevant_ids=llm_relevant_ids,
            relevance_threshold=self.relevance_threshold,
            unbiased_metrics=unbiased_metrics,
            biased_metrics=biased_metrics,
            expected_ids=expected_ids,
            keyword_metrics=keyword_metrics,
        )

    async def evaluate_dataset(
        self,
        dataset: GroundTruthDataset,
        similarity_threshold: float = 0.25,
        limit: Optional[int] = None,
        k: Optional[int] = None,
        include_out_of_scope: bool = False,
        include_biased: bool = True,
        **search_kwargs,
    ) -> UnbiasedEvaluationReport:
        """Evaluate entire dataset with unbiased LLM-judged relevance.

        Args:
            dataset: Ground truth dataset to evaluate
            similarity_threshold: Minimum similarity for retrieval
            limit: Maximum results per query
            k: K for @K metrics
            include_out_of_scope: Whether to include out-of-scope queries
            include_biased: Whether to include biased metrics for comparison
            **search_kwargs: Additional arguments for hybrid_search

        Returns:
            UnbiasedEvaluationReport with bias comparison
        """
        k = k or self.default_k
        limit = limit or self.default_limit

        # Filter dataset if needed
        eval_dataset = dataset if include_out_of_scope else dataset.exclude_out_of_scope()

        if not eval_dataset.queries:
            logger.warning("Empty dataset after filtering")
            return UnbiasedEvaluationReport(
                dataset_name=dataset.name,
                total_queries=0,
                relevance_threshold=self.relevance_threshold,
                llm_model=self.scorer.model,
                unbiased_aggregate=RetrievalMetrics(0, 0, 0, 0, 0, k),
                parameters={
                    "similarity_threshold": similarity_threshold,
                    "limit": limit,
                    "k": k,
                },
            )

        logger.info(f"Evaluating {len(eval_dataset)} queries with LLM judge")
        results: List[UnbiasedQueryResult] = []

        for ground_truth in eval_dataset:
            result = await self.evaluate_query(
                ground_truth=ground_truth,
                similarity_threshold=similarity_threshold,
                limit=limit,
                k=k,
                include_biased=include_biased,
                **search_kwargs,
            )
            results.append(result)

        # Compute unbiased aggregate metrics
        unbiased_aggregate = self._aggregate_metrics([r.unbiased_metrics for r in results], k)

        # Compute biased aggregate for comparison
        biased_aggregate = None
        if include_biased:
            biased_metrics = [r.biased_metrics for r in results if r.biased_metrics]
            if biased_metrics:
                biased_aggregate = self._aggregate_metrics(biased_metrics, k)

        # Compute keyword aggregate (non-biased reference)
        keyword_results = [r.keyword_metrics for r in results if r.keyword_metrics]
        keyword_aggregate = None
        if keyword_results:
            keyword_aggregate = calculate_aggregate_keyword_metrics(keyword_results)

        # Compute by-intent metrics
        by_intent = {}
        for intent in QueryIntent:
            intent_results = [r for r in results if r.intent == intent]
            if intent_results:
                by_intent[intent.value] = self._aggregate_metrics(
                    [r.unbiased_metrics for r in intent_results], k
                )

        # Compute by-difficulty metrics
        by_difficulty = {}
        for diff in QueryDifficulty:
            diff_results = [r for r in results if r.difficulty == diff]
            if diff_results:
                by_difficulty[diff.value] = self._aggregate_metrics(
                    [r.unbiased_metrics for r in diff_results], k
                )

        # Compute cost and stats
        avg_latency = sum(r.latency_ms for r in results) / len(results) if results else 0
        total_llm_calls = sum(len(r.chunk_scores) for r in results)
        estimated_cost = self._estimate_cost(total_llm_calls)

        return UnbiasedEvaluationReport(
            dataset_name=dataset.name,
            total_queries=len(results),
            relevance_threshold=self.relevance_threshold,
            llm_model=self.scorer.model,
            unbiased_aggregate=unbiased_aggregate,
            biased_aggregate=biased_aggregate,
            keyword_aggregate=keyword_aggregate,
            by_intent=by_intent,
            by_difficulty=by_difficulty,
            query_results=results,
            parameters={
                "similarity_threshold": similarity_threshold,
                "limit": limit,
                "k": k,
                **search_kwargs,
            },
            avg_latency_ms=avg_latency,
            total_llm_calls=total_llm_calls,
            estimated_cost_usd=estimated_cost,
        )

    def _aggregate_metrics(self, metrics_list: List[RetrievalMetrics], k: int) -> RetrievalMetrics:
        """Compute average metrics across multiple results."""
        if not metrics_list:
            return RetrievalMetrics(0, 0, 0, 0, 0, k)

        n = len(metrics_list)
        return RetrievalMetrics(
            precision_at_k=sum(m.precision_at_k for m in metrics_list) / n,
            recall_at_k=sum(m.recall_at_k for m in metrics_list) / n,
            mrr=sum(m.mrr for m in metrics_list) / n,
            ndcg_at_k=sum(m.ndcg_at_k for m in metrics_list) / n,
            hit_rate=sum(m.hit_rate for m in metrics_list) / n,
            k=k,
        )

    def _estimate_cost(self, num_calls: int) -> float:
        """Estimate USD cost for LLM scoring calls."""
        cost_per_1k = self.COST_PER_1K_TOKENS.get(
            self.scorer.model,
            0.001,  # Default to low cost estimate
        )
        total_tokens = num_calls * self.TOKENS_PER_CALL
        return (total_tokens / 1000) * cost_per_1k


def create_unbiased_evaluator(
    db_client: DBClient,
    embedder: Embedder,
    model: str = "gpt-5.4-mini",
    relevance_threshold: float = 0.5,
    **kwargs,
) -> UnbiasedRAGEvaluator:
    """Factory function for unbiased RAG evaluator.

    Args:
        db_client: Database client
        embedder: Embedding generator
        model: LLM model for relevance scoring
        relevance_threshold: Score threshold for relevance
        **kwargs: Additional arguments for UnbiasedRAGEvaluator

    Returns:
        Configured UnbiasedRAGEvaluator instance
    """
    scorer = LLMRelevanceScorer(
        model=model,
        relevance_threshold=relevance_threshold,
    )
    return UnbiasedRAGEvaluator(
        db_client=db_client,
        embedder=embedder,
        scorer=scorer,
        relevance_threshold=relevance_threshold,
        **kwargs,
    )
