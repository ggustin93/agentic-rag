"""Unit tests for RAGEvaluator class.

Tests the evaluation orchestration, report generation, and threshold experiments.
"""

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from packages.core.evaluation.evaluator import RAGEvaluator
from packages.core.evaluation.ground_truth import (
    GroundTruthDataset,
    QueryDifficulty,
    QueryGroundTruth,
    QueryIntent,
)


class TestRAGEvaluator:
    """Tests for RAGEvaluator class."""

    @pytest.fixture
    def mock_embedder(self):
        """Create mock embedder."""
        embedder = MagicMock()
        embedder.embed_query = AsyncMock(return_value=[0.1] * 1536)
        return embedder

    @pytest.fixture
    def mock_db_client(self):
        """Create mock database client."""
        client = MagicMock()
        client.hybrid_search = AsyncMock(
            return_value=[
                {"chunk_id": "chunk-1", "document_id": "doc-1", "similarity": 0.9},
                {"chunk_id": "chunk-2", "document_id": "doc-2", "similarity": 0.8},
                {"chunk_id": "chunk-3", "document_id": "doc-3", "similarity": 0.7},
            ]
        )
        return client

    @pytest.mark.asyncio
    async def test_evaluate_query(self, mock_db_client, mock_embedder):
        """Single query evaluation works."""
        evaluator = RAGEvaluator(mock_db_client, mock_embedder)

        ground_truth = QueryGroundTruth(
            query="Test query?",
            expected_doc_ids={"chunk-1", "chunk-3"},
            intent=QueryIntent.DEFINITION,
            difficulty=QueryDifficulty.EASY,
        )

        result = await evaluator.evaluate_query(ground_truth)

        assert result.query == "Test query?"
        assert result.metrics.hit_rate == 1.0  # chunk-1 found at position 1
        assert result.metrics.mrr == 1.0  # First relevant at position 1
        assert result.latency_ms > 0

    @pytest.mark.asyncio
    async def test_evaluate_dataset(self, mock_db_client, mock_embedder):
        """Dataset evaluation works."""
        evaluator = RAGEvaluator(mock_db_client, mock_embedder)

        dataset = GroundTruthDataset(
            name="test",
            version="1.0",
            queries=[
                QueryGroundTruth(
                    query="Query 1?",
                    expected_doc_ids={"chunk-1"},
                    intent=QueryIntent.DEFINITION,
                    difficulty=QueryDifficulty.EASY,
                ),
                QueryGroundTruth(
                    query="Query 2?",
                    expected_doc_ids={"chunk-2"},
                    intent=QueryIntent.PROCEDURE,
                    difficulty=QueryDifficulty.MEDIUM,
                ),
            ],
        )

        report = await evaluator.evaluate_dataset(dataset)

        assert report.dataset_name == "test"
        assert report.total_queries == 2
        assert len(report.query_results) == 2
        assert "definition" in report.by_intent
        assert "procedure" in report.by_intent
        assert "easy" in report.by_difficulty
        assert "medium" in report.by_difficulty

    @pytest.mark.asyncio
    async def test_evaluate_dataset_excludes_out_of_scope(self, mock_db_client, mock_embedder):
        """Out-of-scope queries are excluded by default."""
        evaluator = RAGEvaluator(mock_db_client, mock_embedder)

        dataset = GroundTruthDataset(
            name="test",
            version="1.0",
            queries=[
                QueryGroundTruth(
                    query="In scope?",
                    expected_doc_ids={"chunk-1"},
                    intent=QueryIntent.DEFINITION,
                ),
                QueryGroundTruth(
                    query="Out of scope?",
                    expected_doc_ids=set(),
                    intent=QueryIntent.OUT_OF_SCOPE,
                ),
            ],
        )

        report = await evaluator.evaluate_dataset(dataset, include_out_of_scope=False)
        assert report.total_queries == 1

        report_with_oos = await evaluator.evaluate_dataset(dataset, include_out_of_scope=True)
        assert report_with_oos.total_queries == 2

    @pytest.mark.asyncio
    async def test_threshold_experiment(self, mock_db_client, mock_embedder):
        """Threshold experiment runs at multiple thresholds."""
        evaluator = RAGEvaluator(mock_db_client, mock_embedder)

        dataset = GroundTruthDataset(
            name="test",
            version="1.0",
            queries=[
                QueryGroundTruth(query="Test?", expected_doc_ids={"chunk-1"}),
            ],
        )

        results = await evaluator.run_threshold_experiment(dataset, thresholds=[0.2, 0.3, 0.4])

        assert len(results) == 3
        assert 0.2 in results
        assert 0.3 in results
        assert 0.4 in results

    @pytest.mark.asyncio
    async def test_report_summary(self, mock_db_client, mock_embedder):
        """Report summary is human-readable."""
        evaluator = RAGEvaluator(mock_db_client, mock_embedder)

        dataset = GroundTruthDataset(
            name="test",
            version="1.0",
            queries=[QueryGroundTruth(query="Test?", expected_doc_ids={"chunk-1"})],
        )

        report = await evaluator.evaluate_dataset(dataset)
        summary = report.summary()

        assert "test" in summary
        assert "Total queries: 1" in summary
        assert "MRR=" in summary

    @pytest.mark.asyncio
    async def test_report_to_dict(self, mock_db_client, mock_embedder):
        """Report can be serialized to dictionary."""
        evaluator = RAGEvaluator(mock_db_client, mock_embedder)

        dataset = GroundTruthDataset(
            name="test",
            version="1.0",
            queries=[QueryGroundTruth(query="Test?", expected_doc_ids={"chunk-1"})],
        )

        report = await evaluator.evaluate_dataset(dataset)
        d = report.to_dict()

        assert d["dataset_name"] == "test"
        assert d["total_queries"] == 1
        assert "aggregate_metrics" in d
        # Should be JSON-serializable
        json.dumps(d)
