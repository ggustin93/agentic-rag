"""KISS tests for semantic cache - validates core functionality."""

from unittest.mock import MagicMock

import pytest

from packages.utils.semantic_cache import CacheEntry, CacheStats, SemanticCache


class TestCacheEntryParsing:
    """CacheEntry dataclass parsing tests."""

    def test_cache_entry_from_db_row_complete(self):
        """CacheEntry parses complete DB row correctly."""
        row = {
            "id": "test-uuid-123",
            "query_text": "test query about construction permits",
            "response": {"content": "test response content", "model": "gpt-4"},
            "sources": [{"title": "doc1", "similarity": 0.95}],
            "similarity": 0.96,
            "hit_count": 5,
        }
        entry = CacheEntry.from_db_row(row)

        assert entry.id == "test-uuid-123"
        assert entry.query_text == "test query about construction permits"
        assert entry.response["content"] == "test response content"
        assert entry.sources[0]["title"] == "doc1"
        assert entry.similarity == 0.96
        assert entry.hit_count == 5

    def test_cache_entry_from_db_row_json_string_response(self):
        """CacheEntry parses JSON string response."""
        row = {
            "id": "test-uuid",
            "query_text": "query",
            "response": '{"content": "json string response"}',
            "sources": None,
            "similarity": 0.94,
            "hit_count": 0,
        }
        entry = CacheEntry.from_db_row(row)

        assert entry.response["content"] == "json string response"

    def test_cache_entry_from_db_row_optional_fields(self):
        """CacheEntry handles missing optional fields."""
        row = {
            "id": "test-uuid",
            "query_text": "query",
            "response": {"content": "response"},
            # similarity and hit_count missing
        }
        entry = CacheEntry.from_db_row(row)

        assert entry.similarity == 1.0  # default
        assert entry.hit_count == 0  # default
        assert entry.sources is None


class TestCacheStatsParsing:
    """CacheStats dataclass parsing tests."""

    def test_cache_stats_from_db_row_complete(self):
        """CacheStats parses complete DB row."""
        row = {
            "total_entries": 100,
            "active_entries": 85,
            "expired_entries": 15,
            "total_hits": 500,
            "avg_hits_per_entry": 5.0,
            "storage_estimate_mb": 2.5,
        }
        stats = CacheStats.from_db_row(row)

        assert stats.total_entries == 100
        assert stats.active_entries == 85
        assert stats.expired_entries == 15
        assert stats.total_hits == 500
        assert stats.avg_hits_per_entry == 5.0
        assert stats.storage_mb == 2.5

    def test_cache_stats_from_db_row_defaults(self):
        """CacheStats uses defaults for missing fields."""
        stats = CacheStats.from_db_row({})

        assert stats.total_entries == 0
        assert stats.active_entries == 0
        assert stats.total_hits == 0


class TestSemanticCacheDisabled:
    """Tests for disabled cache behavior."""

    @pytest.mark.asyncio
    async def test_get_returns_none_when_disabled(self):
        """When disabled, get() returns None without DB call."""
        mock_db = MagicMock()
        cache = SemanticCache(mock_db, enabled=False)

        result = await cache.get([0.1] * 1536)

        assert result is None
        mock_db.client.rpc.assert_not_called()

    @pytest.mark.asyncio
    async def test_set_returns_none_when_disabled(self):
        """When disabled, set() returns None without DB call."""
        mock_db = MagicMock()
        cache = SemanticCache(mock_db, enabled=False)

        result = await cache.set(
            query_text="test",
            query_embedding=[0.1] * 1536,
            response={"content": "test"},
        )

        assert result is None
        mock_db.client.rpc.assert_not_called()

    @pytest.mark.asyncio
    async def test_invalidate_returns_zero_when_disabled(self):
        """When disabled, invalidate_for_document() returns 0."""
        mock_db = MagicMock()
        cache = SemanticCache(mock_db, enabled=False)

        result = await cache.invalidate_for_document("doc-123")

        assert result == 0


class TestSessionStatsTracking:
    """Session-level hit/miss tracking tests."""

    def test_initial_session_stats(self):
        """Initial session stats are zeroed."""
        mock_db = MagicMock()
        cache = SemanticCache(mock_db, enabled=False)

        stats = cache.get_session_stats()

        assert stats["hits"] == 0
        assert stats["misses"] == 0
        assert stats["hit_rate"] == 0.0
        assert stats["enabled"] is False

    def test_hit_rate_calculation(self):
        """Hit rate calculates correctly."""
        mock_db = MagicMock()
        cache = SemanticCache(mock_db, enabled=False)

        # Simulate hits and misses
        cache._hits = 3
        cache._misses = 7

        assert cache.hit_rate == 0.3  # 3/10

    def test_session_stats_includes_config(self):
        """Session stats include configuration values."""
        mock_db = MagicMock()
        cache = SemanticCache(
            mock_db,
            enabled=True,
            similarity_threshold=0.95,
            ttl_hours=48,
        )

        stats = cache.get_session_stats()

        assert stats["enabled"] is True
        assert stats["similarity_threshold"] == 0.95
        assert stats["ttl_hours"] == 48


class TestSemanticCacheInit:
    """Initialization and configuration tests."""

    def test_uses_explicit_config_over_settings(self):
        """Explicit config values override settings defaults."""
        mock_db = MagicMock()
        cache = SemanticCache(
            mock_db,
            enabled=True,
            similarity_threshold=0.99,
            ttl_hours=72,
        )

        assert cache.enabled is True
        assert cache.similarity_threshold == 0.99
        assert cache.ttl_hours == 72

    def test_db_client_stored(self):
        """DB client is stored for later use."""
        mock_db = MagicMock()
        cache = SemanticCache(mock_db, enabled=False)

        assert cache.db_client is mock_db
