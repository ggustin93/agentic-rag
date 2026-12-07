"""Unit tests for retrieval metrics (Precision@K, Recall@K, MRR, NDCG, Hit Rate).

Tests the metric calculation algorithms with known inputs and expected outputs.
"""

import math

import pytest

from packages.core.evaluation.metrics import (
    RetrievalMetrics,
    calculate_all_metrics,
    calculate_hit_rate,
    calculate_mrr,
    calculate_ndcg,
    calculate_precision_at_k,
    calculate_recall_at_k,
)


class TestPrecisionAtK:
    """Tests for Precision@K metric."""

    def test_perfect_precision(self):
        """All retrieved items are relevant."""
        retrieved = ["a", "b", "c", "d"]
        relevant = {"a", "b", "c", "d"}
        assert calculate_precision_at_k(retrieved, relevant, k=4) == 1.0

    def test_no_relevant_retrieved(self):
        """No retrieved items are relevant."""
        retrieved = ["a", "b", "c", "d"]
        relevant = {"e", "f"}
        assert calculate_precision_at_k(retrieved, relevant, k=4) == 0.0

    def test_partial_precision(self):
        """Some retrieved items are relevant."""
        retrieved = ["a", "b", "c", "d"]
        relevant = {"a", "c"}
        assert calculate_precision_at_k(retrieved, relevant, k=4) == 0.5

    def test_k_less_than_retrieved(self):
        """K is less than total retrieved."""
        retrieved = ["a", "b", "c", "d"]
        relevant = {"a", "b"}
        assert calculate_precision_at_k(retrieved, relevant, k=2) == 1.0

    def test_k_greater_than_retrieved(self):
        """K is greater than total retrieved."""
        retrieved = ["a", "b"]
        relevant = {"a", "b", "c"}
        # P@4 with only 2 items: 2 relevant / 4 = 0.5
        assert calculate_precision_at_k(retrieved, relevant, k=4) == 0.5

    def test_empty_retrieved(self):
        """No items retrieved."""
        assert calculate_precision_at_k([], {"a", "b"}, k=5) == 0.0

    def test_zero_k(self):
        """K is zero."""
        assert calculate_precision_at_k(["a", "b"], {"a"}, k=0) == 0.0

    def test_accepts_list_for_relevant(self):
        """Relevant IDs can be a list."""
        retrieved = ["a", "b", "c"]
        relevant = ["a", "c"]
        assert calculate_precision_at_k(retrieved, relevant, k=3) == pytest.approx(2 / 3)


class TestRecallAtK:
    """Tests for Recall@K metric."""

    def test_perfect_recall(self):
        """All relevant items are retrieved."""
        retrieved = ["a", "b", "c", "d"]
        relevant = {"a", "c"}
        assert calculate_recall_at_k(retrieved, relevant, k=4) == 1.0

    def test_no_recall(self):
        """No relevant items are retrieved."""
        retrieved = ["x", "y", "z"]
        relevant = {"a", "b"}
        assert calculate_recall_at_k(retrieved, relevant, k=3) == 0.0

    def test_partial_recall(self):
        """Some relevant items are retrieved."""
        retrieved = ["a", "b", "c"]
        relevant = {"a", "c", "e"}
        assert calculate_recall_at_k(retrieved, relevant, k=3) == pytest.approx(2 / 3)

    def test_empty_relevant(self):
        """No relevant items exist (perfect recall by definition)."""
        retrieved = ["a", "b"]
        relevant = set()
        assert calculate_recall_at_k(retrieved, relevant, k=2) == 1.0

    def test_k_limits_search(self):
        """K limits the search window."""
        retrieved = ["a", "b", "c", "d"]
        relevant = {"d"}
        assert calculate_recall_at_k(retrieved, relevant, k=2) == 0.0
        assert calculate_recall_at_k(retrieved, relevant, k=4) == 1.0


class TestMRR:
    """Tests for Mean Reciprocal Rank metric."""

    def test_first_position(self):
        """First relevant item is at position 1."""
        retrieved = ["a", "b", "c"]
        relevant = {"a"}
        assert calculate_mrr(retrieved, relevant) == 1.0

    def test_second_position(self):
        """First relevant item is at position 2."""
        retrieved = ["x", "a", "b"]
        relevant = {"a", "b"}
        assert calculate_mrr(retrieved, relevant) == 0.5

    def test_third_position(self):
        """First relevant item is at position 3."""
        retrieved = ["x", "y", "a"]
        relevant = {"a"}
        assert calculate_mrr(retrieved, relevant) == pytest.approx(1 / 3)

    def test_no_relevant_found(self):
        """No relevant items in retrieved list."""
        retrieved = ["x", "y", "z"]
        relevant = {"a", "b"}
        assert calculate_mrr(retrieved, relevant) == 0.0

    def test_empty_relevant(self):
        """No relevant items defined (perfect score by definition)."""
        retrieved = ["a", "b"]
        assert calculate_mrr(retrieved, set()) == 1.0


class TestNDCG:
    """Tests for NDCG@K metric."""

    def test_perfect_ndcg(self):
        """All relevant items at top positions."""
        retrieved = ["a", "b", "c", "d"]
        relevant = {"a", "b"}
        assert calculate_ndcg(retrieved, relevant, k=4) == 1.0

    def test_worst_ndcg(self):
        """Relevant items at worst positions."""
        retrieved = ["x", "y", "z", "a"]
        relevant = {"a"}
        # DCG = 1/log2(5) ≈ 0.431, IDCG = 1/log2(2) = 1.0
        assert calculate_ndcg(retrieved, relevant, k=4) == pytest.approx(1 / math.log2(5), rel=0.01)

    def test_no_relevant_retrieved(self):
        """No relevant items retrieved."""
        retrieved = ["x", "y", "z"]
        relevant = {"a", "b"}
        assert calculate_ndcg(retrieved, relevant, k=3) == 0.0

    def test_empty_relevant(self):
        """No relevant items defined (perfect score)."""
        retrieved = ["a", "b"]
        assert calculate_ndcg(retrieved, set(), k=2) == 1.0

    def test_k_limits_scope(self):
        """K limits the scope of calculation."""
        retrieved = ["x", "y", "a", "b"]
        relevant = {"a", "b"}
        # At k=2, neither a nor b are in scope
        assert calculate_ndcg(retrieved, relevant, k=2) == 0.0


class TestHitRate:
    """Tests for Hit Rate@K metric."""

    def test_hit(self):
        """At least one relevant item found."""
        retrieved = ["x", "a", "y"]
        relevant = {"a"}
        assert calculate_hit_rate(retrieved, relevant, k=3) == 1.0

    def test_miss(self):
        """No relevant items found."""
        retrieved = ["x", "y", "z"]
        relevant = {"a"}
        assert calculate_hit_rate(retrieved, relevant, k=3) == 0.0

    def test_k_boundary(self):
        """Hit/miss depends on K."""
        retrieved = ["x", "y", "a"]
        relevant = {"a"}
        assert calculate_hit_rate(retrieved, relevant, k=2) == 0.0
        assert calculate_hit_rate(retrieved, relevant, k=3) == 1.0


class TestCalculateAllMetrics:
    """Tests for the convenience function."""

    def test_returns_metrics_object(self):
        """Returns a RetrievalMetrics dataclass."""
        retrieved = ["a", "b", "c"]
        relevant = {"a", "c"}
        metrics = calculate_all_metrics(retrieved, relevant, k=3)

        assert isinstance(metrics, RetrievalMetrics)
        assert metrics.k == 3
        assert 0 <= metrics.precision_at_k <= 1
        assert 0 <= metrics.recall_at_k <= 1
        assert 0 <= metrics.mrr <= 1
        assert 0 <= metrics.ndcg_at_k <= 1
        assert metrics.hit_rate in [0.0, 1.0]

    def test_to_dict(self):
        """Metrics can be serialized to dictionary."""
        metrics = RetrievalMetrics(
            precision_at_k=0.5,
            recall_at_k=0.667,
            mrr=1.0,
            ndcg_at_k=0.8,
            hit_rate=1.0,
            k=3,
        )
        d = metrics.to_dict()

        assert d["precision@3"] == 0.5
        assert d["recall@3"] == 0.667
        assert d["mrr"] == 1.0
        assert d["ndcg@3"] == 0.8
        assert d["hit_rate@3"] == 1.0
