"""Unit tests for unbiased RAG evaluator.

Tests the UnbiasedRAGEvaluator which uses LLM-as-judge for relevance
to avoid circular evaluation bias from auto-generated expected_doc_ids.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest

from packages.core.evaluation.ground_truth import (
    GroundTruthDataset,
    QueryDifficulty,
    QueryGroundTruth,
    QueryIntent,
)
from packages.core.evaluation.llm_relevance import ChunkRelevanceScore, LLMRelevanceScorer
from packages.core.evaluation.metrics import RetrievalMetrics
from packages.core.evaluation.unbiased_evaluator import (
    UnbiasedEvaluationReport,
    UnbiasedQueryResult,
    UnbiasedRAGEvaluator,
    create_unbiased_evaluator,
)


class MockDBClient:
    """Mock database client for testing."""

    def __init__(self, results: list[dict] | None = None):
        self.results = results or []

    async def hybrid_search(self, **kwargs) -> list[dict]:
        return self.results


class MockEmbedder:
    """Mock embedder for testing."""

    async def embed_query(self, query: str) -> list[float]:
        return [0.1] * 384


class TestUnbiasedQueryResult:
    """Tests for UnbiasedQueryResult dataclass."""

    def test_to_dict(self):
        """Should convert result to dictionary."""
        result = UnbiasedQueryResult(
            query="What is authentication?",
            intent=QueryIntent.DEFINITION,
            difficulty=QueryDifficulty.EASY,
            latency_ms=150.5,
            retrieved_ids=["chunk1", "chunk2", "chunk3"],
            retrieved_count=3,
            chunk_scores=[
                ChunkRelevanceScore("chunk1", 0.9),
                ChunkRelevanceScore("chunk2", 0.6),
                ChunkRelevanceScore("chunk3", 0.3),
            ],
            llm_relevant_ids={"chunk1", "chunk2"},
            relevance_threshold=0.5,
            unbiased_metrics=RetrievalMetrics(
                precision_at_k=0.2,
                recall_at_k=1.0,
                mrr=1.0,
                ndcg_at_k=0.8,
                hit_rate=1.0,
                k=10,
            ),
        )

        d = result.to_dict()

        assert d["query"] == "What is authentication?"
        assert d["intent"] == "definition"
        assert d["difficulty"] == "easy"
        assert d["latency_ms"] == 150.5
        assert d["retrieved_count"] == 3
        assert d["llm_relevant_count"] == 2
        assert d["relevance_threshold"] == 0.5
        assert "unbiased_metrics" in d

    def test_to_dict_with_biased_metrics(self):
        """Should include biased metrics when available."""
        result = UnbiasedQueryResult(
            query="test",
            intent=QueryIntent.DEFINITION,
            difficulty=QueryDifficulty.EASY,
            latency_ms=100,
            retrieved_ids=["chunk1"],
            retrieved_count=1,
            chunk_scores=[],
            llm_relevant_ids=set(),
            relevance_threshold=0.5,
            unbiased_metrics=RetrievalMetrics(0.1, 0.1, 0.1, 0.1, 0.1, 10),
            biased_metrics=RetrievalMetrics(0.9, 0.9, 0.9, 0.9, 1.0, 10),
            expected_ids={"chunk1"},
        )

        d = result.to_dict()

        assert "biased_metrics" in d
        assert d["biased_metrics"]["mrr"] == 0.9


class TestUnbiasedEvaluationReport:
    """Tests for UnbiasedEvaluationReport dataclass."""

    def test_summary_basic(self):
        """Should generate basic summary."""
        report = UnbiasedEvaluationReport(
            dataset_name="test_dataset",
            total_queries=10,
            relevance_threshold=0.5,
            llm_model="gpt-5.4-mini",
            unbiased_aggregate=RetrievalMetrics(0.3, 0.5, 0.7, 0.6, 0.8, 10),
            total_llm_calls=100,
            estimated_cost_usd=0.05,
        )

        summary = report.summary()

        assert "test_dataset" in summary
        assert "gpt-5.4-mini" in summary
        assert "UNBIASED" in summary
        assert "MRR=0.700" in summary

    def test_summary_with_bias_comparison(self):
        """Should show bias comparison when both metrics available."""
        report = UnbiasedEvaluationReport(
            dataset_name="test",
            total_queries=10,
            relevance_threshold=0.5,
            llm_model="gpt-5.4-mini",
            unbiased_aggregate=RetrievalMetrics(0.2, 0.4, 0.5, 0.4, 0.6, 10),
            biased_aggregate=RetrievalMetrics(0.9, 0.95, 0.98, 0.95, 1.0, 10),
        )

        summary = report.summary()

        assert "BIASED" in summary
        assert "Difference" in summary
        assert "High bias detected" in summary  # diff_mrr > 0.1

    def test_to_dict(self):
        """Should convert to dictionary for JSON serialization."""
        report = UnbiasedEvaluationReport(
            dataset_name="test",
            total_queries=5,
            relevance_threshold=0.5,
            llm_model="gpt-5.4-mini",
            unbiased_aggregate=RetrievalMetrics(0.3, 0.5, 0.7, 0.6, 0.8, 10),
            parameters={"threshold": 0.25},
        )

        d = report.to_dict()

        assert d["dataset_name"] == "test"
        assert d["total_queries"] == 5
        assert d["relevance_threshold"] == 0.5
        assert d["llm_model"] == "gpt-5.4-mini"
        assert "unbiased_aggregate" in d


class TestUnbiasedRAGEvaluator:
    """Tests for UnbiasedRAGEvaluator."""

    def test_initialization(self):
        """Should initialize with provided components."""
        db_client = MockDBClient()
        embedder = MockEmbedder()
        scorer = LLMRelevanceScorer(model="gpt-4o")

        evaluator = UnbiasedRAGEvaluator(
            db_client=db_client,
            embedder=embedder,
            scorer=scorer,
            default_k=5,
            default_limit=20,
            relevance_threshold=0.6,
        )

        assert evaluator.default_k == 5
        assert evaluator.default_limit == 20
        assert evaluator.relevance_threshold == 0.6
        assert evaluator.scorer.model == "gpt-4o"

    def test_initialization_creates_default_scorer(self):
        """Should create default scorer if none provided."""
        evaluator = UnbiasedRAGEvaluator(
            db_client=MockDBClient(),
            embedder=MockEmbedder(),
        )

        assert evaluator.scorer is not None
        assert evaluator.scorer.model == "gpt-5.4-mini"

    def test_aggregate_metrics(self):
        """Should compute average of metrics."""
        # Create a mock scorer to avoid initialization issues
        mock_scorer = MagicMock(spec=LLMRelevanceScorer)
        mock_scorer.model = "gpt-5.4-mini"
        mock_scorer.relevance_threshold = 0.5

        evaluator = UnbiasedRAGEvaluator(
            db_client=MockDBClient(),
            embedder=MockEmbedder(),
            scorer=mock_scorer,
        )

        metrics_list = [
            RetrievalMetrics(0.2, 0.4, 0.6, 0.5, 1.0, 10),
            RetrievalMetrics(0.4, 0.6, 0.8, 0.7, 1.0, 10),
        ]

        result = evaluator._aggregate_metrics(metrics_list, 10)

        assert abs(result.precision_at_k - 0.3) < 0.001
        assert abs(result.recall_at_k - 0.5) < 0.001
        assert abs(result.mrr - 0.7) < 0.001
        assert abs(result.hit_rate - 1.0) < 0.001

    def test_aggregate_metrics_empty(self):
        """Should return zeros for empty list."""
        mock_scorer = MagicMock(spec=LLMRelevanceScorer)
        mock_scorer.model = "gpt-5.4-mini"
        mock_scorer.relevance_threshold = 0.5

        evaluator = UnbiasedRAGEvaluator(
            db_client=MockDBClient(),
            embedder=MockEmbedder(),
            scorer=mock_scorer,
        )

        result = evaluator._aggregate_metrics([], 10)

        assert result.precision_at_k == 0
        assert result.mrr == 0
        assert result.hit_rate == 0

    def test_estimate_cost(self):
        """Should estimate API cost based on model and calls."""
        mock_scorer = MagicMock(spec=LLMRelevanceScorer)
        mock_scorer.model = "gpt-5.4-mini"
        mock_scorer.relevance_threshold = 0.5

        evaluator = UnbiasedRAGEvaluator(
            db_client=MockDBClient(),
            embedder=MockEmbedder(),
            scorer=mock_scorer,
        )

        cost = evaluator._estimate_cost(1000)

        # Should return some positive cost estimate
        assert cost > 0

    @pytest.mark.asyncio
    async def test_evaluate_query(self):
        """Should evaluate single query with LLM-judged relevance."""
        # Mock search results
        search_results = [
            {"chunk_id": "1", "content": "Relevant content about auth"},
            {"chunk_id": "2", "content": "Less relevant content"},
        ]
        db_client = MockDBClient(results=search_results)
        embedder = MockEmbedder()

        # Mock scorer to return predetermined scores
        mock_scorer = MagicMock(spec=LLMRelevanceScorer)
        mock_scorer.model = "gpt-5.4-mini"
        mock_scorer.relevance_threshold = 0.5
        mock_scorer.score_chunks_batch = AsyncMock(
            return_value=[
                ChunkRelevanceScore("1", 0.9),
                ChunkRelevanceScore("2", 0.3),
            ]
        )

        evaluator = UnbiasedRAGEvaluator(
            db_client=db_client,
            embedder=embedder,
            scorer=mock_scorer,
            relevance_threshold=0.5,
        )

        ground_truth = QueryGroundTruth(
            query="What is authentication?",
            expected_doc_ids={"1", "2"},
            intent=QueryIntent.DEFINITION,
            difficulty=QueryDifficulty.EASY,
        )

        result = await evaluator.evaluate_query(ground_truth)

        assert isinstance(result, UnbiasedQueryResult)
        assert result.query == "What is authentication?"
        assert len(result.retrieved_ids) == 2
        assert "1" in result.llm_relevant_ids
        assert "2" not in result.llm_relevant_ids  # Score 0.3 < threshold 0.5

    @pytest.mark.asyncio
    async def test_nothing_judged_relevant_is_a_miss(self):
        """No chunk judged relevant must score 0, not the vacuous perfect score."""
        mock_scorer = MagicMock(spec=LLMRelevanceScorer)
        mock_scorer.model = "gpt-5.4-mini"
        mock_scorer.score_chunks_batch = AsyncMock(return_value=[ChunkRelevanceScore("1", 0.1)])
        evaluator = UnbiasedRAGEvaluator(
            db_client=MockDBClient(results=[{"chunk_id": "1", "content": "unrelated"}]),
            embedder=MockEmbedder(),
            scorer=mock_scorer,
        )

        result = await evaluator.evaluate_query(QueryGroundTruth(query="q", expected_doc_ids={"9"}))

        assert result.unbiased_metrics.hit_rate == 0
        assert result.unbiased_metrics.mrr == 0

    @pytest.mark.asyncio
    async def test_evaluate_dataset(self):
        """Should evaluate entire dataset."""
        search_results = [
            {"chunk_id": "1", "content": "Content 1"},
        ]
        db_client = MockDBClient(results=search_results)
        embedder = MockEmbedder()

        mock_scorer = MagicMock(spec=LLMRelevanceScorer)
        mock_scorer.model = "gpt-5.4-mini"
        mock_scorer.relevance_threshold = 0.5
        mock_scorer.score_chunks_batch = AsyncMock(return_value=[ChunkRelevanceScore("1", 0.7)])

        evaluator = UnbiasedRAGEvaluator(
            db_client=db_client,
            embedder=embedder,
            scorer=mock_scorer,
        )

        dataset = GroundTruthDataset(
            name="test_dataset",
            version="1.0",
            queries=[
                QueryGroundTruth(
                    query="Query 1",
                    expected_doc_ids={"1"},
                    intent=QueryIntent.DEFINITION,
                    difficulty=QueryDifficulty.EASY,
                ),
                QueryGroundTruth(
                    query="Query 2",
                    expected_doc_ids={"1"},
                    intent=QueryIntent.PROCEDURE,
                    difficulty=QueryDifficulty.MEDIUM,
                ),
            ],
        )

        report = await evaluator.evaluate_dataset(dataset)

        assert isinstance(report, UnbiasedEvaluationReport)
        assert report.total_queries == 2
        assert report.dataset_name == "test_dataset"
        assert len(report.query_results) == 2
        assert "definition" in report.by_intent
        assert "procedure" in report.by_intent

    @pytest.mark.asyncio
    async def test_evaluate_dataset_empty(self):
        """Should handle empty dataset gracefully."""
        mock_scorer = MagicMock(spec=LLMRelevanceScorer)
        mock_scorer.model = "gpt-5.4-mini"
        mock_scorer.relevance_threshold = 0.5

        evaluator = UnbiasedRAGEvaluator(
            db_client=MockDBClient(),
            embedder=MockEmbedder(),
            scorer=mock_scorer,
        )

        dataset = GroundTruthDataset(name="empty", version="1.0", queries=[])

        report = await evaluator.evaluate_dataset(dataset)

        assert report.total_queries == 0
        assert report.unbiased_aggregate.mrr == 0


class TestFactoryFunction:
    """Tests for create_unbiased_evaluator factory."""

    def test_create_with_defaults(self):
        """Should create evaluator with default settings."""
        evaluator = create_unbiased_evaluator(
            db_client=MockDBClient(),
            embedder=MockEmbedder(),
        )

        assert isinstance(evaluator, UnbiasedRAGEvaluator)
        assert evaluator.scorer.model == "gpt-5.4-mini"
        assert evaluator.relevance_threshold == 0.5

    def test_create_with_custom_model(self):
        """Should create evaluator with custom model."""
        evaluator = create_unbiased_evaluator(
            db_client=MockDBClient(),
            embedder=MockEmbedder(),
            model="gpt-4o",
            relevance_threshold=0.6,
        )

        assert evaluator.scorer.model == "gpt-4o"
        assert evaluator.relevance_threshold == 0.6
