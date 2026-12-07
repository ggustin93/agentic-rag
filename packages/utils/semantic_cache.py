"""Semantic Query Cache for RAG responses.

Uses pgvector similarity search to find cached responses for
semantically similar queries, avoiding redundant LLM calls.

Design:
- Uses pgvector (not Redis) - zero additional infrastructure
- Conservative similarity threshold (0.94) to avoid false hits
- TTL-based expiration with automatic cleanup
- Cache invalidation on document re-ingestion

Usage:
    from packages.utils.semantic_cache import SemanticCache

    cache = SemanticCache(db_client, embedder)

    # Check cache before LLM call
    cached = await cache.get(query_embedding)
    if cached:
        return cached.response

    # Store response after LLM call
    await cache.set(query, query_embedding, response, sources)
"""

import json
import logging
from dataclasses import dataclass
from typing import Any

from packages.config import settings

logger = logging.getLogger(__name__)


@dataclass
class CacheEntry:
    """Cached query response."""

    id: str
    query_text: str
    response: dict[str, Any]
    sources: list[dict[str, Any]] | None
    similarity: float
    hit_count: int

    @classmethod
    def from_db_row(cls, row: dict[str, Any]) -> "CacheEntry":
        """Create from database row."""
        return cls(
            id=str(row["id"]),
            query_text=row["query_text"],
            response=row["response"]
            if isinstance(row["response"], dict)
            else json.loads(row["response"]),
            sources=row.get("sources"),
            similarity=row.get("similarity", 1.0),
            hit_count=row.get("hit_count", 0),
        )


@dataclass
class CacheStats:
    """Cache statistics."""

    total_entries: int
    active_entries: int
    expired_entries: int
    total_hits: int
    avg_hits_per_entry: float
    storage_mb: float

    @classmethod
    def from_db_row(cls, row: dict[str, Any]) -> "CacheStats":
        """Create from database row."""
        return cls(
            total_entries=row.get("total_entries", 0),
            active_entries=row.get("active_entries", 0),
            expired_entries=row.get("expired_entries", 0),
            total_hits=row.get("total_hits", 0),
            avg_hits_per_entry=row.get("avg_hits_per_entry", 0.0),
            storage_mb=row.get("storage_estimate_mb", 0.0),
        )


class SemanticCache:
    """Semantic query cache using pgvector similarity search.

    Stores query embeddings and responses in PostgreSQL, using
    vector similarity to find cached responses for similar queries.

    Benefits over traditional caching:
    - Handles paraphrased queries (same meaning, different words)
    - No exact string matching required
    - Uses existing pgvector infrastructure
    - ACID-compliant with database transactions

    Attributes:
        db_client: Database client with RPC access
        similarity_threshold: Minimum similarity for cache hit (default: 0.94)
        ttl_hours: Cache entry TTL in hours (default: 24)
        enabled: Whether caching is enabled
    """

    def __init__(
        self,
        db_client,
        similarity_threshold: float | None = None,
        ttl_hours: int | None = None,
        enabled: bool | None = None,
    ):
        """Initialize semantic cache.

        Args:
            db_client: Supabase client with RPC access
            similarity_threshold: Min similarity for cache hit (from settings if None)
            ttl_hours: Cache TTL in hours (from settings if None)
            enabled: Enable caching (from settings if None)
        """
        self.db_client = db_client

        # Use settings defaults
        self.enabled = enabled if enabled is not None else settings.semantic_cache.enabled
        self.similarity_threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else settings.semantic_cache.similarity_threshold
        )
        self.ttl_hours = ttl_hours if ttl_hours is not None else settings.semantic_cache.ttl_hours

        # Metrics tracking
        self._hits = 0
        self._misses = 0
        self._consecutive_errors = 0
        self._max_consecutive_errors = 3

        if self.enabled:
            logger.info(
                f"SemanticCache initialized: threshold={self.similarity_threshold}, ttl={self.ttl_hours}h"
            )
        else:
            logger.info("SemanticCache disabled")

    async def get(
        self,
        query_embedding: list[float],
        similarity_threshold: float | None = None,
    ) -> CacheEntry | None:
        """Find cached response for semantically similar query.

        Args:
            query_embedding: Query embedding vector
            similarity_threshold: Override default threshold

        Returns:
            CacheEntry if found, None otherwise
        """
        if not self.enabled:
            return None

        threshold = similarity_threshold or self.similarity_threshold

        try:
            # Convert embedding to PostgreSQL vector format
            embedding_str = "[" + ",".join(map(str, query_embedding)) + "]"

            # Call RPC function to find cache entry
            response = self.db_client.client.rpc(
                "find_cache_entry",
                {
                    "query_embedding": embedding_str,
                    "similarity_threshold": threshold,
                },
            ).execute()

            if response.data and len(response.data) > 0:
                entry = CacheEntry.from_db_row(response.data[0])

                # Record hit asynchronously
                self.db_client.client.rpc(
                    "record_cache_hit",
                    {"p_cache_id": entry.id},
                ).execute()

                self._hits += 1
                self._consecutive_errors = 0
                logger.info(
                    f"Cache HIT: similarity={entry.similarity:.3f}, "
                    f"hits={entry.hit_count + 1}, query='{entry.query_text[:50]}...'"
                )
                return entry

            self._misses += 1
            logger.debug("Cache MISS: no similar query found")
            return None

        except Exception as e:
            self._consecutive_errors += 1
            if self._consecutive_errors >= self._max_consecutive_errors:
                logger.warning(
                    f"Cache disabled after {self._consecutive_errors} consecutive failures: {e}"
                )
                self.enabled = False
            else:
                logger.warning(
                    f"Cache lookup failed ({self._consecutive_errors}/{self._max_consecutive_errors}): {e}"
                )
            self._misses += 1
            return None

    async def set(
        self,
        query_text: str,
        query_embedding: list[float],
        response: dict[str, Any],
        sources: list[dict[str, Any]] | None = None,
        ttl_hours: int | None = None,
        model_version: str | None = None,
    ) -> str | None:
        """Store response in cache.

        Args:
            query_text: Original query text
            query_embedding: Query embedding vector
            response: LLM response to cache (dict with 'content', etc.)
            sources: Source documents used (for invalidation)
            ttl_hours: Override default TTL
            model_version: LLM model version for cache invalidation

        Returns:
            Cache entry ID if successful, None on error
        """
        if not self.enabled:
            return None

        ttl = ttl_hours or self.ttl_hours

        try:
            # Convert embedding to PostgreSQL vector format
            embedding_str = "[" + ",".join(map(str, query_embedding)) + "]"

            # Prepare sources for storage (extract document IDs for invalidation)
            sources_json = None
            if sources:
                sources_json = json.dumps(
                    [
                        {
                            "document_id": s.get("document_id") or s.get("path", ""),
                            "title": s.get("title", ""),
                            "similarity": s.get("similarity", 0),
                            "rerank_score": s.get("rerank_score"),
                            "path": s.get("path", ""),
                            "content": s.get("content", ""),
                            "page_number": s.get("page_number"),
                            "page_range": s.get("page_range"),
                            "url": s.get("url"),
                            "metadata": s.get("metadata"),
                        }
                        for s in sources
                    ]
                )

            # Call RPC function to upsert cache entry
            result = self.db_client.client.rpc(
                "upsert_cache_entry",
                {
                    "p_query_text": query_text,
                    "p_query_embedding": embedding_str,
                    "p_response": json.dumps(response),
                    "p_sources": sources_json,
                    "p_ttl_hours": ttl,
                    "p_model_version": model_version,
                    "p_similarity_threshold": self.similarity_threshold,
                },
            ).execute()

            cache_id = result.data if result.data else None
            logger.debug(f"Cache SET: id={cache_id}, query='{query_text[:50]}...'")
            return cache_id

        except Exception as e:
            logger.warning(f"Cache store failed: {e}")
            return None

    async def invalidate_for_document(self, document_id: str) -> int:
        """Invalidate cache entries that used a specific document.

        Call this when documents are re-ingested to prevent stale responses.

        Args:
            document_id: Document UUID to invalidate

        Returns:
            Number of entries invalidated
        """
        if not self.enabled:
            return 0

        try:
            result = self.db_client.client.rpc(
                "invalidate_cache_for_document",
                {"p_document_id": document_id},
            ).execute()

            count = result.data if result.data else 0
            if count > 0:
                logger.info(f"Invalidated {count} cache entries for document {document_id}")
            return count

        except Exception as e:
            logger.warning(f"Cache invalidation failed: {e}")
            return 0

    async def cleanup_expired(self) -> int:
        """Remove expired cache entries.

        Should be called periodically (e.g., daily cron job).

        Returns:
            Number of entries removed
        """
        try:
            result = self.db_client.client.rpc("cleanup_expired_cache", {}).execute()
            count = result.data if result.data else 0
            if count > 0:
                logger.info(f"Cleaned up {count} expired cache entries")
            return count

        except Exception as e:
            logger.warning(f"Cache cleanup failed: {e}")
            return 0

    async def get_stats(self) -> CacheStats | None:
        """Get cache statistics.

        Returns:
            CacheStats or None on error
        """
        try:
            result = self.db_client.client.rpc("get_cache_stats", {}).execute()
            if result.data and len(result.data) > 0:
                return CacheStats.from_db_row(result.data[0])
            return None

        except Exception as e:
            logger.warning(f"Failed to get cache stats: {e}")
            return None

    @property
    def hit_rate(self) -> float:
        """Calculate current session hit rate."""
        total = self._hits + self._misses
        if total == 0:
            return 0.0
        return self._hits / total

    def get_session_stats(self) -> dict[str, Any]:
        """Get session-level cache statistics."""
        return {
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": self.hit_rate,
            "enabled": self.enabled,
            "similarity_threshold": self.similarity_threshold,
            "ttl_hours": self.ttl_hours,
        }


def create_semantic_cache(
    db_client,
    **kwargs,
) -> SemanticCache:
    """Factory function to create semantic cache."""
    return SemanticCache(db_client, **kwargs)
