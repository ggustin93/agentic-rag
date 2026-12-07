"""Unit tests for ground truth dataset management.

Tests QueryGroundTruth and GroundTruthDataset classes.
"""

import re
import tempfile
from pathlib import Path

import pytest

from packages.core.evaluation.ground_truth import (
    GroundTruthDataset,
    QueryDifficulty,
    QueryGroundTruth,
    QueryIntent,
    chunk_key,
    create_sample_dataset,
    resolve_chunk_keys,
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


class TestStableChunkKeys:
    """Ground truth survives re-ingestion because it stores source#hash, not chunk UUIDs."""

    def test_chunk_key_ignores_path_and_edge_whitespace(self):
        assert chunk_key("a/b/doc.md", " hello\n") == chunk_key("doc.md", "hello")
        assert chunk_key("doc.md", "hello") != chunk_key("doc.md", "hello!")
        assert chunk_key("doc.md", "hello") != chunk_key("copy.md", "hello")

    def test_resolve_replaces_keys_with_current_ids(self):
        key = chunk_key("doc.md", "text")
        dataset = GroundTruthDataset(
            name="t",
            version="1",
            queries=[QueryGroundTruth(query="q", expected_doc_ids={key, "plain-uuid"})],
        )
        # Same corpus ingested twice gets different UUIDs, the key resolves to the current one
        for new_id in ("uuid-1", "uuid-2"):
            dataset.queries[0].expected_doc_ids = {key, "plain-uuid"}
            resolve_chunk_keys(dataset, [{"id": new_id, "content": "text", "source": "doc.md"}])
            assert dataset.queries[0].expected_doc_ids == {new_id, "plain-uuid"}

    def test_resolve_fails_loudly_on_unknown_key(self):
        dataset = GroundTruthDataset(
            name="t",
            version="1",
            queries=[QueryGroundTruth(query="q", expected_doc_ids={"doc.md#deadbeef00"})],
        )
        with pytest.raises(ValueError, match="deadbeef00"):
            resolve_chunk_keys(dataset, [{"id": "1", "content": "other", "source": "doc.md"}])


ROOT = Path(__file__).resolve().parents[5]
KEY_RE = re.compile(r"^(?P<source>[^#/]+\.md)#[0-9a-f]{10}$")


class TestDemoGroundTruthFile:
    """Sanity checks on the committed demo ground truth (no database needed)."""

    @pytest.fixture(scope="class")
    def dataset(self):
        return GroundTruthDataset.from_json(ROOT / "data/evaluation/demo_ground_truth.json")

    def test_demo_dataset_shape(self, dataset):
        types = {q.query: q.metadata["type"] for q in dataset}
        assert 30 <= len(dataset) <= 40
        assert set(types.values()) == {"single-fact", "multi-hop", "out-of-scope"}
        for q in dataset:
            kind = q.metadata["type"]
            assert (kind == "out-of-scope") == (q.intent == QueryIntent.OUT_OF_SCOPE)
            assert bool(q.expected_doc_ids) == (kind != "out-of-scope")

    def test_keys_have_stable_format_and_existing_source(self, dataset):
        corpus = {p.name for p in (ROOT / "data/examples/output").glob("*.md")}
        for q in dataset:
            for key in q.expected_doc_ids:
                match = KEY_RE.match(key)
                assert match, key
                assert match["source"] in corpus, key

    def test_multi_hop_needs_two_distinct_chunks(self, dataset):
        for q in dataset:
            if q.metadata["type"] == "multi-hop":
                assert len({k.split("#")[1] for k in q.expected_doc_ids}) >= 2, q.query
