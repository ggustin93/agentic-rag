"""RAG Evaluation Framework.

Provides tools for measuring RAG quality using three-tier evaluation:

**Tier 1: Retrieval Metrics** (document-level)
- Precision@K: Relevant items in top K / K
- Recall@K: Relevant items in top K / total relevant
- MRR: 1 / rank of first relevant item
- NDCG@K: Rewards relevant items ranked higher
- Hit Rate: Did any relevant item appear in top K?

**Tier 2: Keyword Metrics** (content-level)
- Keyword Recall: Fraction of expected keywords found in content
- Keyword Hit Rate: Did at least one expected keyword appear?

**Tier 3: Generation Metrics** (response-level, RAGAS-style)
- Faithfulness: Is the answer grounded in retrieved context?
- Answer Relevance: Does the answer address the question?
- Completeness: Does the answer cover key points from context?

**Tier 4: Unbiased Evaluation** (LLM-as-Judge)
- LLMRelevanceScorer: Independent relevance assessment
- UnbiasedRAGEvaluator: Metrics without circular bias

Usage:
    from packages.core.evaluation import RAGEvaluator, GroundTruthDataset

    # Retrieval evaluation
    dataset = GroundTruthDataset.from_json("data/evaluation/ground_truth.json")
    evaluator = RAGEvaluator(db_client, embedder)
    report = await evaluator.evaluate_dataset(dataset)
    print(report.summary())

    # Generation evaluation
    from packages.core.evaluation import GenerationEvaluator
    gen_eval = GenerationEvaluator()
    metrics = await gen_eval.evaluate(question, answer, context)
    print(f"Faithfulness: {metrics.faithfulness}")

    # Keyword evaluation (automatically included if expected_keywords in ground truth)
    print(f"Keyword Recall: {report.aggregate_keyword_metrics.keyword_recall}")

    # Unbiased evaluation (avoids circular bias)
    from packages.core.evaluation import UnbiasedRAGEvaluator, LLMRelevanceScorer
    scorer = LLMRelevanceScorer(model="gpt-5.4-mini")
    unbiased_eval = UnbiasedRAGEvaluator(db_client, embedder, scorer)
    report = await unbiased_eval.evaluate_dataset(dataset)
    print(report.summary())  # Shows biased vs unbiased comparison
"""

from packages.core.evaluation.evaluator import EvaluationReport, RAGEvaluator
from packages.core.evaluation.generation_metrics import (
    GenerationEvaluator,
    GenerationMetrics,
    create_generation_evaluator,
)
from packages.core.evaluation.ground_truth import GroundTruthDataset, QueryGroundTruth
from packages.core.evaluation.keyword_metrics import (
    KeywordMetrics,
    calculate_aggregate_keyword_metrics,
    calculate_keyword_metrics,
    parse_keywords_from_string,
)
from packages.core.evaluation.llm_relevance import (
    ChunkRelevanceScore,
    LLMRelevanceScorer,
    create_llm_relevance_scorer,
)
from packages.core.evaluation.metrics import (
    RetrievalMetrics,
    calculate_hit_rate,
    calculate_mrr,
    calculate_ndcg,
    calculate_precision_at_k,
    calculate_recall_at_k,
)
from packages.core.evaluation.unbiased_evaluator import (
    UnbiasedEvaluationReport,
    UnbiasedQueryResult,
    UnbiasedRAGEvaluator,
    create_unbiased_evaluator,
)

__all__ = [
    # Retrieval Metrics
    "RetrievalMetrics",
    "calculate_precision_at_k",
    "calculate_recall_at_k",
    "calculate_mrr",
    "calculate_ndcg",
    "calculate_hit_rate",
    # Keyword Metrics
    "KeywordMetrics",
    "calculate_keyword_metrics",
    "calculate_aggregate_keyword_metrics",
    "parse_keywords_from_string",
    # Generation Metrics (RAGAS-style)
    "GenerationMetrics",
    "GenerationEvaluator",
    "create_generation_evaluator",
    # LLM Relevance Scoring (unbiased)
    "ChunkRelevanceScore",
    "LLMRelevanceScorer",
    "create_llm_relevance_scorer",
    # Unbiased Evaluation
    "UnbiasedQueryResult",
    "UnbiasedEvaluationReport",
    "UnbiasedRAGEvaluator",
    "create_unbiased_evaluator",
    # Ground Truth
    "QueryGroundTruth",
    "GroundTruthDataset",
    # Evaluator
    "RAGEvaluator",
    "EvaluationReport",
]
