"""Ground truth dataset management for RAG evaluation.

Provides data structures and utilities for managing evaluation datasets
with queries and their expected relevant documents/chunks.
"""

import hashlib
import json
import logging
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Set

logger = logging.getLogger(__name__)


class QueryIntent(str, Enum):
    """Classification of query intent for stratified evaluation."""

    DEFINITION = "definition"  # "What is X?"
    PROCEDURE = "procedure"  # "How do I do X?"
    DEADLINE = "deadline"  # "What is the deadline?"
    CONTACT = "contact"  # "Who should I contact for...?"
    LOCATION = "location"  # "Where is...?"
    COMPARISON = "comparison"  # "What is the difference between...?"
    TROUBLESHOOTING = "troubleshooting"  # "Why was my request rejected?"
    OUT_OF_SCOPE = "out_of_scope"  # Questions outside knowledge base


class QueryDifficulty(str, Enum):
    """Difficulty level for stratified evaluation."""

    EASY = "easy"  # Direct keyword match likely
    MEDIUM = "medium"  # Requires semantic understanding
    HARD = "hard"  # Requires multi-hop reasoning or rare vocabulary


@dataclass
class QueryGroundTruth:
    """Ground truth for a single evaluation query.

    Attributes:
        query: The search query text
        expected_doc_ids: Set of document/chunk IDs that are relevant
        expected_keywords: List of keywords expected in retrieved content
        intent: Classification of query intent
        difficulty: Difficulty level of the query
        notes: Optional notes about the query (e.g., why it's hard)
        metadata: Additional metadata for filtering/grouping
    """

    query: str
    expected_doc_ids: Set[str]
    expected_keywords: Optional[List[str]] = None
    intent: QueryIntent = QueryIntent.DEFINITION
    difficulty: QueryDifficulty = QueryDifficulty.MEDIUM
    notes: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "QueryGroundTruth":
        """Create from dictionary (JSON deserialization)."""
        return cls(
            query=data["query"],
            expected_doc_ids=set(data.get("expected_doc_ids", [])),
            expected_keywords=data.get("expected_keywords"),
            intent=QueryIntent(data.get("intent", "definition")),
            difficulty=QueryDifficulty(data.get("difficulty", "medium")),
            notes=data.get("notes"),
            metadata=data.get("metadata", {}),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary (JSON serialization)."""
        result = {
            "query": self.query,
            "expected_doc_ids": sorted(self.expected_doc_ids),
            "intent": self.intent.value,
            "difficulty": self.difficulty.value,
        }
        if self.expected_keywords:
            result["expected_keywords"] = self.expected_keywords
        if self.notes:
            result["notes"] = self.notes
        if self.metadata:
            result["metadata"] = self.metadata
        return result

    @property
    def has_keywords(self) -> bool:
        """Check if this query has expected keywords defined."""
        return bool(self.expected_keywords)


@dataclass
class GroundTruthDataset:
    """Collection of ground truth queries for evaluation.

    Attributes:
        name: Dataset name/identifier
        version: Dataset version string
        description: Human-readable description
        queries: List of ground truth queries
        metadata: Additional dataset metadata
    """

    name: str
    version: str
    queries: List[QueryGroundTruth]
    description: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.queries)

    def __iter__(self) -> Iterator[QueryGroundTruth]:
        return iter(self.queries)

    def __getitem__(self, index: int) -> QueryGroundTruth:
        return self.queries[index]

    @classmethod
    def from_json(cls, path: str | Path) -> "GroundTruthDataset":
        """Load dataset from JSON file.

        Expected JSON format:
        {
            "name": "dataset_name",
            "version": "1.0",
            "description": "Optional description",
            "queries": [
                {
                    "query": "Question text",
                    "expected_doc_ids": ["doc-id-1", "doc-id-2"],
                    "intent": "definition",
                    "difficulty": "easy",
                    "notes": "Optional notes"
                }
            ]
        }
        """
        path = Path(path)
        logger.info(f"Loading ground truth dataset from {path}")

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        queries = [QueryGroundTruth.from_dict(q) for q in data.get("queries", [])]

        return cls(
            name=data.get("name", path.stem),
            version=data.get("version", "1.0"),
            description=data.get("description", ""),
            queries=queries,
            metadata=data.get("metadata", {}),
        )

    def to_json(self, path: str | Path) -> None:
        """Save dataset to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "queries": [q.to_dict() for q in self.queries],
            "metadata": self.metadata,
        }

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        logger.info(f"Saved ground truth dataset to {path}")

    def filter_by_intent(self, intent: QueryIntent) -> "GroundTruthDataset":
        """Return subset filtered by query intent."""
        filtered = [q for q in self.queries if q.intent == intent]
        return GroundTruthDataset(
            name=f"{self.name}_{intent.value}",
            version=self.version,
            description=f"Filtered by intent: {intent.value}",
            queries=filtered,
            metadata={**self.metadata, "filter_intent": intent.value},
        )

    def filter_by_difficulty(self, difficulty: QueryDifficulty) -> "GroundTruthDataset":
        """Return subset filtered by difficulty level."""
        filtered = [q for q in self.queries if q.difficulty == difficulty]
        return GroundTruthDataset(
            name=f"{self.name}_{difficulty.value}",
            version=self.version,
            description=f"Filtered by difficulty: {difficulty.value}",
            queries=filtered,
            metadata={**self.metadata, "filter_difficulty": difficulty.value},
        )

    def exclude_out_of_scope(self) -> "GroundTruthDataset":
        """Return subset excluding out-of-scope queries."""
        filtered = [q for q in self.queries if q.intent != QueryIntent.OUT_OF_SCOPE]
        return GroundTruthDataset(
            name=f"{self.name}_in_scope",
            version=self.version,
            description="Filtered to in-scope queries only",
            queries=filtered,
            metadata={**self.metadata, "exclude_out_of_scope": True},
        )

    def get_statistics(self) -> Dict[str, Any]:
        """Get dataset statistics."""
        intent_counts = {}
        difficulty_counts = {}
        queries_with_keywords = 0
        total_keywords = 0

        for q in self.queries:
            intent_counts[q.intent.value] = intent_counts.get(q.intent.value, 0) + 1
            difficulty_counts[q.difficulty.value] = difficulty_counts.get(q.difficulty.value, 0) + 1
            if q.expected_keywords:
                queries_with_keywords += 1
                total_keywords += len(q.expected_keywords)

        return {
            "total_queries": len(self.queries),
            "by_intent": intent_counts,
            "by_difficulty": difficulty_counts,
            "avg_expected_docs": (
                sum(len(q.expected_doc_ids) for q in self.queries) / len(self.queries)
                if self.queries
                else 0
            ),
            "queries_with_keywords": queries_with_keywords,
            "avg_expected_keywords": (
                total_keywords / queries_with_keywords if queries_with_keywords > 0 else 0
            ),
        }

    def add_query(self, query: QueryGroundTruth) -> None:
        """Add a query to the dataset."""
        self.queries.append(query)

    def summary(self) -> str:
        """Human-readable dataset summary."""
        stats = self.get_statistics()
        lines = [
            f"Dataset: {self.name} v{self.version}",
            f"Description: {self.description}" if self.description else "",
            f"Total queries: {stats['total_queries']}",
            "By intent:",
        ]
        for intent, count in stats["by_intent"].items():
            lines.append(f"  - {intent}: {count}")
        lines.append("By difficulty:")
        for diff, count in stats["by_difficulty"].items():
            lines.append(f"  - {diff}: {count}")
        lines.append(f"Avg expected docs per query: {stats['avg_expected_docs']:.1f}")
        if stats.get("queries_with_keywords", 0) > 0:
            lines.append(
                f"Queries with keywords: {stats['queries_with_keywords']} "
                f"(avg {stats['avg_expected_keywords']:.1f} keywords/query)"
            )
        return "\n".join(filter(None, lines))


def chunk_key(source: str, content: str) -> str:
    """Stable chunk key ``<source file name>#<sha1(content)[:10]>``.

    Chunk UUIDs are regenerated at every ingestion, so ground truth stores this key instead.
    The same document and chunker settings always give the same key. If the text of a chunk
    changes, its key stops resolving (loud failure) instead of silently pointing elsewhere.
    The source name is part of the key because the same text can appear in several documents.
    """
    return f"{Path(source).name}#{hashlib.sha1(content.strip().encode()).hexdigest()[:10]}"


def resolve_chunk_keys(dataset: GroundTruthDataset, chunks: Iterable[Dict[str, Any]]) -> None:
    """Replace stable chunk keys in ``expected_doc_ids`` with the real chunk IDs (in place).

    Args:
        dataset: Dataset whose ``expected_doc_ids`` may hold ``chunk_key`` values (they contain
            ``#``); any other ID is left untouched.
        chunks: Rows of the ingested chunks, each with ``id``, ``content`` and ``source``.

    Raises:
        ValueError: If a key matches no ingested chunk (corpus or chunking changed).
    """
    ids_by_key: Dict[str, Set[str]] = {}
    for c in chunks:
        ids_by_key.setdefault(chunk_key(c["source"], c["content"]), set()).add(str(c["id"]))

    missing = {k for q in dataset for k in q.expected_doc_ids if "#" in k and k not in ids_by_key}
    if missing:
        raise ValueError(f"Ground truth keys match no ingested chunk: {sorted(missing)}")

    for q in dataset:
        q.expected_doc_ids = set().union(
            *(ids_by_key[k] if "#" in k else {k} for k in q.expected_doc_ids)
        )


def create_sample_dataset() -> GroundTruthDataset:
    """Create a sample ground truth dataset based on the demo corpus.

    The demo corpus lives in ``data/examples/output/`` (fictional "NeuralFlow AI"
    documents). Ingest it first, then replace the placeholder document IDs below
    with the real UUIDs from your database. To evaluate your own documents:
    1. Run queries against your indexed documents
    2. Manually verify and annotate relevant chunks
    3. Build the expected_doc_ids from actual database UUIDs

    Returns:
        Sample GroundTruthDataset for testing the evaluation framework
    """
    queries = [
        QueryGroundTruth(
            query="When was NeuralFlow AI founded?",
            expected_doc_ids={"output_company-overview"},  # Replace with actual UUIDs
            intent=QueryIntent.DEFINITION,
            difficulty=QueryDifficulty.EASY,
            expected_keywords=["2023"],
            notes="Direct fact, should match the document title",
        ),
        QueryGroundTruth(
            query="How did Q4 2024 revenue compare with the previous quarter?",
            expected_doc_ids={"output_q4-2024-business-review"},
            intent=QueryIntent.COMPARISON,
            difficulty=QueryDifficulty.MEDIUM,
            expected_keywords=["revenue", "QoQ"],
        ),
        QueryGroundTruth(
            query="How does token-based authentication work in the platform?",
            expected_doc_ids={"output_technical-architecture-guide"},
            intent=QueryIntent.PROCEDURE,
            difficulty=QueryDifficulty.MEDIUM,
            expected_keywords=["JWT"],
        ),
        QueryGroundTruth(
            query="What launch date was agreed for ConversePro in the January 8 meeting?",
            expected_doc_ids={"output_meeting-notes-2025-01-08"},
            intent=QueryIntent.DEADLINE,
            difficulty=QueryDifficulty.EASY,
            expected_keywords=["March 15"],
        ),
        QueryGroundTruth(
            query="Who wrote the notes of the January 8 product strategy meeting?",
            expected_doc_ids={"output_meeting-notes-2025-01-08"},
            intent=QueryIntent.CONTACT,
            difficulty=QueryDifficulty.EASY,
        ),
        QueryGroundTruth(
            query="How do I configure a Kubernetes ingress controller?",
            expected_doc_ids=set(),  # Empty = out of scope
            intent=QueryIntent.OUT_OF_SCOPE,
            difficulty=QueryDifficulty.HARD,
            notes="Technical question outside the demo corpus",
        ),
        QueryGroundTruth(
            query="What is the capital of France?",
            expected_doc_ids=set(),
            intent=QueryIntent.OUT_OF_SCOPE,
            difficulty=QueryDifficulty.EASY,
            notes="General knowledge question, not in the knowledge base",
        ),
    ]

    return GroundTruthDataset(
        name="demo_corpus_evaluation_sample",
        version="1.0",
        description="Sample evaluation dataset for the demo corpus (data/examples/output)",
        queries=queries,
        metadata={
            "language": "en",
            "domain": "demo",
            "created_by": "evaluation_framework",
        },
    )
