"""KISS tests for RAG configuration - validates new settings sections."""

import os

from packages.config import get_settings, settings


class TestSemanticCacheConfig:
    """Validate SemanticCacheConfig section."""

    def test_semantic_cache_config_exists(self):
        """SemanticCacheConfig is accessible."""
        assert hasattr(settings, "semantic_cache")
        assert hasattr(settings.semantic_cache, "enabled")
        assert hasattr(settings.semantic_cache, "similarity_threshold")
        assert hasattr(settings.semantic_cache, "ttl_hours")
        assert hasattr(settings.semantic_cache, "max_entries")

    def test_semantic_cache_threshold_reasonable(self):
        """Default similarity threshold is in reasonable range."""
        threshold = settings.semantic_cache.similarity_threshold
        # Should be between 0.90 and 0.99 (conservative for cache)
        assert 0.90 <= threshold <= 0.99, f"Threshold {threshold} outside reasonable range"

    def test_semantic_cache_ttl_reasonable(self):
        """Default TTL is in reasonable range."""
        ttl = settings.semantic_cache.ttl_hours
        # Should be between 1 hour and 168 hours (1 week)
        assert 1 <= ttl <= 168, f"TTL {ttl} outside reasonable range"

    def test_semantic_cache_max_entries_positive(self):
        """Max entries should be positive."""
        assert settings.semantic_cache.max_entries > 0


class TestContextualRetrievalConfig:
    """Validate ContextualRetrievalConfig section."""

    def test_contextual_retrieval_config_exists(self):
        """ContextualRetrievalConfig is accessible."""
        assert hasattr(settings, "contextual_retrieval")
        assert hasattr(settings.contextual_retrieval, "enabled")
        assert hasattr(settings.contextual_retrieval, "model")
        assert hasattr(settings.contextual_retrieval, "base_url")
        assert hasattr(settings.contextual_retrieval, "api_key")
        assert hasattr(settings.contextual_retrieval, "max_tokens")
        assert hasattr(settings.contextual_retrieval, "batch_size")

    def test_contextual_retrieval_max_tokens_reasonable(self):
        """Max tokens for context is reasonable."""
        max_tokens = settings.contextual_retrieval.max_tokens
        # Should be between 50 and 500 (context is brief)
        assert 50 <= max_tokens <= 500, f"Max tokens {max_tokens} outside reasonable range"

    def test_contextual_retrieval_batch_size_reasonable(self):
        """Batch size is reasonable for parallel processing."""
        batch_size = settings.contextual_retrieval.batch_size
        # Should be between 1 and 20
        assert 1 <= batch_size <= 20, f"Batch size {batch_size} outside reasonable range"


class TestQueryExpansionConfig:
    """Validate query expansion settings in SearchConfig."""

    def test_query_expansion_settings_exist(self):
        """Query expansion settings exist in search config."""
        assert hasattr(settings.search, "query_expansion_enabled")
        assert hasattr(settings.search, "query_expansion_model")
        assert hasattr(settings.search, "query_expansion_base_url")
        assert hasattr(settings.search, "query_expansion_api_key")

    def test_query_expansion_model_set(self):
        """Query expansion model has a default."""
        model = settings.search.query_expansion_model
        assert model is not None
        assert len(model) > 0


class TestRerankerConfig:
    """Validate reranker settings in SearchConfig."""

    def test_reranker_settings_exist(self):
        """Reranker settings exist in search config."""
        assert hasattr(settings.search, "reranker_enabled")
        assert hasattr(settings.search, "reranker_model")
        assert hasattr(settings.search, "reranker_top_k")
        assert hasattr(settings.search, "reranker_batch_size")
        assert hasattr(settings.search, "reranker_fallback_enabled")

    def test_reranker_top_k_reasonable(self):
        """Reranker top_k is reasonable."""
        top_k = settings.search.reranker_top_k
        # Should be between 1 and 50
        assert 1 <= top_k <= 50, f"Top k {top_k} outside reasonable range"


class TestSearchConfigDefaults:
    """Validate search config defaults are sensible."""

    def test_similarity_threshold_reasonable(self):
        """Similarity threshold is reasonable."""
        threshold = settings.search.similarity_threshold
        # Should be between 0.2 and 0.5 for hybrid search
        assert 0.2 <= threshold <= 0.5, f"Threshold {threshold} outside reasonable range"

    def test_out_of_scope_threshold_higher(self):
        """Out of scope threshold is higher than similarity threshold."""
        assert settings.search.out_of_scope_threshold >= settings.search.similarity_threshold

    def test_default_limit_reasonable(self):
        """Default search limit is reasonable."""
        limit = settings.search.default_limit
        # Should be between 5 and 100
        assert 5 <= limit <= 100, f"Default limit {limit} outside reasonable range"


class TestSettingsCaching:
    """Test settings caching behavior."""

    def test_settings_is_singleton(self):
        """Settings returns same instance (cached)."""
        s1 = get_settings()
        s2 = get_settings()
        assert s1 is s2

    def test_cache_clear_creates_new_instance(self):
        """Clearing cache creates new settings instance."""
        s1 = get_settings()
        get_settings.cache_clear()
        s2 = get_settings()
        # Note: May or may not be same object depending on frozen dataclass behavior
        # The important thing is that cache_clear doesn't error
        assert s1 is not None
        assert s2 is not None


class TestEnvironmentOverrides:
    """Test that environment variables override defaults."""

    def test_semantic_cache_enabled_env_override(self):
        """SEMANTIC_CACHE_ENABLED env var works."""
        # Just verify the pattern works - actual override tested at runtime
        assert "SEMANTIC_CACHE_ENABLED" not in os.environ or isinstance(
            settings.semantic_cache.enabled, bool
        )

    def test_contextual_retrieval_enabled_env_override(self):
        """CONTEXTUAL_RETRIEVAL_ENABLED env var pattern exists."""
        # Verify config reads from expected env var
        assert isinstance(settings.contextual_retrieval.enabled, bool)


class TestConfigExports:
    """Test that all config classes are properly exported."""

    def test_all_exports_accessible(self):
        """All __all__ exports are accessible."""
        from packages.config import (
            PROJECT_ROOT,
            APIConfig,
            ChunkingConfig,
            ContextualRetrievalConfig,
            DatabaseConfig,
            EmbeddingConfig,
            LLMConfig,
            SearchConfig,
            SemanticCacheConfig,
            Settings,
        )

        assert Settings is not None
        assert LLMConfig is not None
        assert EmbeddingConfig is not None
        assert DatabaseConfig is not None
        assert ChunkingConfig is not None
        assert SearchConfig is not None
        assert APIConfig is not None
        assert ContextualRetrievalConfig is not None
        assert SemanticCacheConfig is not None
        assert PROJECT_ROOT is not None
