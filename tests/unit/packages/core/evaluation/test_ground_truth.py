"""Unit tests for ground truth dataset management.

Tests QueryGroundTruth and GroundTruthDataset classes.
"""

import tempfile
from pathlib import Path

from packages.core.evaluation.ground_truth import (
    GroundTruthDataset,
    QueryDifficulty,
    QueryGroundTruth,
    QueryIntent,
    create_sample_dataset,
)


class TestQueryGroundTruth:
    """Tests for QueryGroundTruth dataclass."""

    def test_from_dict(self):
        """Create from dictionary."""
        data = {
            "query": "Test query?",
            "expected_doc_ids": ["doc1", "doc2"],
            "intent": "definition",
            "difficulty": "easy",
            "notes": "Test note",
        }
        gt = QueryGroundTruth.from_dict(data)

        assert gt.query == "Test query?"
        assert gt.expected_doc_ids == {"doc1", "doc2"}
        assert gt.intent == QueryIntent.DEFINITION
        assert gt.difficulty == QueryDifficulty.EASY
        assert gt.notes == "Test note"

    def test_to_dict(self):
        """Convert to dictionary."""
        gt = QueryGroundTruth(
            query="Test?",
            expected_doc_ids={"doc1"},
            intent=QueryIntent.PROCEDURE,
            difficulty=QueryDifficulty.HARD,
        )
        d = gt.to_dict()

        assert d["query"] == "Test?"
        assert d["expected_doc_ids"] == ["doc1"]
        assert d["intent"] == "procedure"
        assert d["difficulty"] == "hard"

    def test_defaults(self):
        """Default values are applied."""
        gt = QueryGroundTruth(query="Test?", expected_doc_ids=set())
        assert gt.intent == QueryIntent.DEFINITION
        assert gt.difficulty == QueryDifficulty.MEDIUM
        assert gt.notes is None


class TestGroundTruthDataset:
    """Tests for GroundTruthDataset class."""

    def test_create_sample_dataset(self):
        """Sample dataset creation works."""
        dataset = create_sample_dataset()

        assert len(dataset) > 0
        assert dataset.name
        assert dataset.version

    def test_iteration(self):
        """Dataset is iterable."""
        dataset = create_sample_dataset()
        queries = list(dataset)
        assert len(queries) == len(dataset)

    def test_json_round_trip(self):
        """Dataset survives JSON serialization."""
        dataset = create_sample_dataset()

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            temp_path = Path(f.name)

        try:
            dataset.to_json(temp_path)
            loaded = GroundTruthDataset.from_json(temp_path)

            assert loaded.name == dataset.name
            assert loaded.version == dataset.version
            assert len(loaded) == len(dataset)

            for orig, loaded_q in zip(dataset.queries, loaded.queries):
                assert orig.query == loaded_q.query
                assert orig.intent == loaded_q.intent
                assert orig.difficulty == loaded_q.difficulty
        finally:
            temp_path.unlink()

    def test_filter_by_intent(self):
        """Filtering by intent works."""
        dataset = create_sample_dataset()
        filtered = dataset.filter_by_intent(QueryIntent.DEFINITION)

        assert all(q.intent == QueryIntent.DEFINITION for q in filtered)

    def test_filter_by_difficulty(self):
        """Filtering by difficulty works."""
        dataset = create_sample_dataset()
        filtered = dataset.filter_by_difficulty(QueryDifficulty.EASY)

        assert all(q.difficulty == QueryDifficulty.EASY for q in filtered)

    def test_exclude_out_of_scope(self):
        """Excluding out-of-scope queries works."""
        dataset = create_sample_dataset()
        filtered = dataset.exclude_out_of_scope()

        assert all(q.intent != QueryIntent.OUT_OF_SCOPE for q in filtered)

    def test_statistics(self):
        """Dataset statistics are computed correctly."""
        dataset = create_sample_dataset()
        stats = dataset.get_statistics()

        assert stats["total_queries"] == len(dataset)
        assert "by_intent" in stats
        assert "by_difficulty" in stats
        assert "avg_expected_docs" in stats
