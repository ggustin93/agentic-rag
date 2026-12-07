"""Integration smoke tests for RAG Quick Wins implementation.

Validates that all new modules import correctly and work together.
"""

from pathlib import Path

import pytest


class TestModuleImports:
    """Verify all new modules import without errors."""

    def test_evaluation_module_imports(self):
        """Phase 1: Evaluation modules import correctly."""
        from packages.core.evaluation import (
            EvaluationReport,
            GroundTruthDataset,
            QueryGroundTruth,
            RAGEvaluator,
        )
        from packages.core.evaluation.metrics import (
            RetrievalMetrics,
            calculate_all_metrics,
            calculate_hit_rate,
            calculate_mrr,
            calculate_ndcg,
            calculate_precision_at_k,
            calculate_recall_at_k,
        )

        assert GroundTruthDataset is not None
        assert QueryGroundTruth is not None
        assert RAGEvaluator is not None
        assert EvaluationReport is not None
        assert RetrievalMetrics is not None
        assert callable(calculate_precision_at_k)
        assert callable(calculate_recall_at_k)
        assert callable(calculate_mrr)
        assert callable(calculate_ndcg)
        assert callable(calculate_hit_rate)
        assert callable(calculate_all_metrics)

    def test_contextual_retrieval_imports(self):
        """Phase 2: Contextual retrieval modules import correctly."""
        from packages.ingestion.contextual_chunker import (
            ContextualChunker,
            ContextualChunkerConfig,
            create_contextual_chunker,
        )

        assert ContextualChunker is not None
        assert ContextualChunkerConfig is not None
        assert callable(create_contextual_chunker)

    def test_semantic_cache_imports(self):
        """Phase 3: Semantic cache modules import correctly."""
        from packages.utils.semantic_cache import (
            CacheEntry,
            CacheStats,
            SemanticCache,
            create_semantic_cache,
        )

        assert SemanticCache is not None
        assert CacheEntry is not None
        assert CacheStats is not None
        assert callable(create_semantic_cache)

    def test_provider_imports(self):
        """Phase 4: Provider functions import correctly."""
        from packages.utils.providers import (
            get_contextual_retrieval_client,
            get_embedding_client,
            get_embedding_model,
            get_llm_client,
            get_query_expansion_client,
        )

        assert callable(get_llm_client)
        assert callable(get_contextual_retrieval_client)
        assert callable(get_query_expansion_client)
        assert callable(get_embedding_client)
        assert callable(get_embedding_model)

    def test_query_expansion_imports(self):
        """Query expansion module imports correctly."""
        from packages.core.query_expansion import (
            LLMQueryExpander,
            NoOpQueryExpander,
            QueryExpander,
            expand_query,
            get_query_expander,
        )

        assert QueryExpander is not None
        assert NoOpQueryExpander is not None
        assert LLMQueryExpander is not None
        assert callable(get_query_expander)
        assert callable(expand_query)


class TestGroundTruthDataset:
    """Tests for ground truth dataset loading."""

    def test_ground_truth_file_exists(self):
        """Ground truth dataset file exists (user-provided, see data/evaluation/README.md)."""
        dataset_path = Path("data/evaluation/ground_truth.json")
        if not dataset_path.exists():
            pytest.skip("Ground truth file not found (create it per data/evaluation/README.md)")

    def test_ground_truth_dataset_loads(self):
        """Ground truth dataset loads correctly."""
        from packages.core.evaluation import GroundTruthDataset

        dataset_path = Path("data/evaluation/ground_truth.json")
        if not dataset_path.exists():
            pytest.skip("Ground truth file not found")

        dataset = GroundTruthDataset.from_json(dataset_path)

        assert dataset.name
        assert len(dataset.queries) >= 1

    def test_ground_truth_queries_structure(self):
        """Ground truth queries have required fields."""
        from packages.core.evaluation import GroundTruthDataset

        dataset_path = Path("data/evaluation/ground_truth.json")
        if not dataset_path.exists():
            pytest.skip("Ground truth file not found")

        dataset = GroundTruthDataset.from_json(dataset_path)

        for query in dataset.queries[:5]:  # Check first 5
            assert hasattr(query, "query")
            assert hasattr(query, "expected_doc_ids")
            assert hasattr(query, "intent")
            assert len(query.query) > 0


class TestMetricsCalculation:
    """Tests for retrieval metrics calculation."""

    def test_precision_at_k_basic(self):
        """Precision@K calculation works."""
        from packages.core.evaluation.metrics import calculate_precision_at_k

        # 2 relevant in top 4
        retrieved = ["a", "b", "c", "d"]
        relevant = {"a", "c"}

        precision = calculate_precision_at_k(retrieved, relevant, k=4)
        assert precision == 0.5  # 2/4

    def test_recall_at_k_basic(self):
        """Recall@K calculation works."""
        from packages.core.evaluation.metrics import calculate_recall_at_k

        # 2 of 3 relevant items found
        retrieved = ["a", "b", "c"]
        relevant = {"a", "c", "e"}

        recall = calculate_recall_at_k(retrieved, relevant, k=3)
        assert abs(recall - 0.667) < 0.01  # 2/3

    def test_mrr_basic(self):
        """MRR calculation works."""
        from packages.core.evaluation.metrics import calculate_mrr

        # First relevant at position 3
        retrieved = ["a", "b", "c", "d"]
        relevant = {"c", "e"}

        mrr = calculate_mrr(retrieved, relevant)
        assert abs(mrr - 0.333) < 0.01  # 1/3

    def test_hit_rate_basic(self):
        """Hit rate calculation works."""
        from packages.core.evaluation.metrics import calculate_hit_rate

        # Found 'c' in top 3
        retrieved = ["a", "b", "c"]
        relevant = {"c", "e"}

        hit_rate = calculate_hit_rate(retrieved, relevant, k=3)
        assert hit_rate == 1.0

    def test_all_metrics_returns_dataclass(self):
        """calculate_all_metrics returns RetrievalMetrics."""
        from packages.core.evaluation.metrics import RetrievalMetrics, calculate_all_metrics

        retrieved = ["a", "b", "c", "d"]
        relevant = {"a", "c"}

        metrics = calculate_all_metrics(retrieved, relevant, k=4)

        assert isinstance(metrics, RetrievalMetrics)
        assert metrics.k == 4
        assert 0 <= metrics.precision_at_k <= 1
        assert 0 <= metrics.recall_at_k <= 1
        assert 0 <= metrics.mrr <= 1
        assert 0 <= metrics.ndcg_at_k <= 1
        assert 0 <= metrics.hit_rate <= 1


class TestQueryExpanderFactory:
    """Tests for query expander factory."""

    def test_get_query_expander_returns_instance(self):
        """get_query_expander returns a QueryExpander instance."""
        from packages.core.query_expansion import QueryExpander, get_query_expander

        expander = get_query_expander()
        assert isinstance(expander, QueryExpander)

    def test_noop_expander_passthrough(self):
        """NoOpQueryExpander returns query unchanged."""
        import asyncio

        from packages.core.query_expansion import NoOpQueryExpander

        expander = NoOpQueryExpander()
        query = "test query"

        result = asyncio.run(expander.expand(query))
        assert result == query

    def test_noop_expander_instantiation(self):
        """NoOpQueryExpander can be instantiated and used.

        Note: Factory routing based on settings is tested implicitly -
        when QUERY_EXPANSION_ENABLED=false at startup, NoOpQueryExpander is used.
        We can't mock frozen dataclass settings, so we test the class directly.
        """
        import asyncio

        from packages.core.query_expansion import NoOpQueryExpander

        # Verify NoOpQueryExpander works correctly
        expander = NoOpQueryExpander()

        # Should pass through unchanged
        result = asyncio.run(expander.expand("test query with terms"))
        assert result == "test query with terms"

        # Should handle empty strings
        result = asyncio.run(expander.expand(""))
        assert result == ""

        # Should handle French queries
        result = asyncio.run(expander.expand("C'est quoi un permis de construire?"))
        assert result == "C'est quoi un permis de construire?"


class TestConfigIntegration:
    """Tests for configuration integration across modules."""

    def test_config_used_by_semantic_cache(self):
        """SemanticCache uses config values."""
        from unittest.mock import MagicMock

        from packages.config import settings
        from packages.utils.semantic_cache import SemanticCache

        mock_db = MagicMock()
        cache = SemanticCache(mock_db)  # Uses settings defaults

        # Should match settings
        assert cache.enabled == settings.semantic_cache.enabled
        assert cache.similarity_threshold == settings.semantic_cache.similarity_threshold
        assert cache.ttl_hours == settings.semantic_cache.ttl_hours

    def test_config_used_by_contextual_chunker(self):
        """ContextualChunker uses config values."""
        from packages.ingestion.contextual_chunker import ContextualChunkerConfig

        config = ContextualChunkerConfig()

        # Model should come from settings or env
        assert config.model is not None
        assert config.max_tokens == 150  # Default
        assert config.batch_size == 5  # Default
