from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from packages.config import WeatherToolConfig
from packages.utils.supabase_client import SupabaseRestClient

if TYPE_CHECKING:
    from packages.ingestion.embedder import EmbeddingGenerator

# Alias for backward compatibility - WeatherToolConfig is the canonical version
WeatherConfig = WeatherToolConfig


@dataclass
class RAGContext:
    """RAG agent runtime context with dependency injection.

    All dependencies are initialized once and reused across search operations
    to avoid repeated client/model initialization overhead.

    Note: the cross-encoder reranker is not part of this context; the search tool
    builds it from ``settings.search`` (see packages/core/tools/search_knowledge_base.py).
    """

    db_client: SupabaseRestClient
    embedder: EmbeddingGenerator | None = None
    weather_config: WeatherToolConfig = field(default_factory=WeatherToolConfig)
    # Sources of ALL searches in the turn, deduplicated; list position + 1 is the citation number
    last_search_sources: list = field(default_factory=list)
    source_numbers: dict = field(default_factory=dict, repr=False)
    last_search_keywords: list[str] = field(default_factory=list)
    cited_source_indices: set[int] = field(default_factory=set)
    precomputed_embedding: list[float] | None = None
    precomputed_embedding_query: str | None = None  # the text `precomputed_embedding` encodes

    def register_source(self, key: object, source: dict) -> int:
        """Add a source to the turn's list unless already known; return its citation number.

        A chunk keeps the number it first got, so numbers stay valid across searches.
        """
        if key not in self.source_numbers:
            self.last_search_sources.append(source)
            self.source_numbers[key] = len(self.last_search_sources)
        return self.source_numbers[key]
