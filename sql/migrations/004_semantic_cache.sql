-- Migration: Add semantic query cache for RAG
-- Uses pgvector for similarity-based cache lookups to avoid
-- redundant LLM calls for semantically similar queries.
--
-- Expected hit rate: 25-35% for typical RAG workloads
-- Storage: ~61MB for 10,000 entries (6KB vectors + responses)
--
-- Run this migration against your Supabase database

BEGIN;

-- Create query cache table
CREATE TABLE IF NOT EXISTS query_cache (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    query_text TEXT NOT NULL,
    query_embedding vector(1536) NOT NULL,
    response JSONB NOT NULL,
    sources JSONB,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    expires_at TIMESTAMPTZ NOT NULL,
    hit_count INTEGER DEFAULT 0,
    last_hit_at TIMESTAMPTZ,

    -- Metadata for cache management
    model_version TEXT,
    similarity_threshold FLOAT,

    -- Upsert constraint on embedding (prevent duplicates)
    CONSTRAINT unique_query_embedding UNIQUE (query_embedding)
);

-- Create HNSW index for fast similarity search on cache
-- Using same parameters as chunks table for consistency
CREATE INDEX IF NOT EXISTS idx_query_cache_embedding ON query_cache
USING hnsw (query_embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 100);

-- Index for TTL-based cleanup
CREATE INDEX IF NOT EXISTS idx_query_cache_expires ON query_cache (expires_at);

-- Index for hit count analysis
CREATE INDEX IF NOT EXISTS idx_query_cache_hit_count ON query_cache (hit_count DESC);

-- Add comments
COMMENT ON TABLE query_cache IS 'Semantic query cache for RAG responses. Uses pgvector similarity search.';
COMMENT ON COLUMN query_cache.query_text IS 'Original query text for debugging/logging';
COMMENT ON COLUMN query_cache.query_embedding IS 'Query embedding vector for similarity search';
COMMENT ON COLUMN query_cache.response IS 'Cached LLM response as JSON';
COMMENT ON COLUMN query_cache.sources IS 'Source documents used in response (for invalidation)';
COMMENT ON COLUMN query_cache.hit_count IS 'Number of cache hits for analytics';

-- Function to find cache entry by semantic similarity
CREATE OR REPLACE FUNCTION find_cache_entry(
    query_embedding vector(1536),
    similarity_threshold float DEFAULT 0.94,
    ef_search int DEFAULT 100
)
RETURNS TABLE (
    id UUID,
    query_text TEXT,
    response JSONB,
    sources JSONB,
    similarity FLOAT,
    hit_count INTEGER
)
LANGUAGE plpgsql
AS $$
BEGIN
    -- Set HNSW ef_search for this query
    PERFORM set_hnsw_ef_search(ef_search);

    RETURN QUERY
    SELECT
        qc.id,
        qc.query_text,
        qc.response,
        qc.sources,
        (1 - (qc.query_embedding <=> find_cache_entry.query_embedding))::float AS similarity,
        qc.hit_count
    FROM query_cache qc
    WHERE qc.expires_at > NOW()
      AND (1 - (qc.query_embedding <=> find_cache_entry.query_embedding)) >= find_cache_entry.similarity_threshold
    ORDER BY qc.query_embedding <=> find_cache_entry.query_embedding
    LIMIT 1;
END;
$$;

-- Function to insert or update cache entry
CREATE OR REPLACE FUNCTION upsert_cache_entry(
    p_query_text TEXT,
    p_query_embedding vector(1536),
    p_response JSONB,
    p_sources JSONB,
    p_ttl_hours INT DEFAULT 24,
    p_model_version TEXT DEFAULT NULL,
    p_similarity_threshold FLOAT DEFAULT 0.94
)
RETURNS UUID
LANGUAGE plpgsql
AS $$
DECLARE
    v_id UUID;
BEGIN
    INSERT INTO query_cache (
        query_text,
        query_embedding,
        response,
        sources,
        expires_at,
        model_version,
        similarity_threshold
    )
    VALUES (
        p_query_text,
        p_query_embedding,
        p_response,
        p_sources,
        NOW() + (p_ttl_hours || ' hours')::interval,
        p_model_version,
        p_similarity_threshold
    )
    ON CONFLICT (query_embedding)
    DO UPDATE SET
        query_text = EXCLUDED.query_text,
        response = EXCLUDED.response,
        sources = EXCLUDED.sources,
        expires_at = NOW() + (p_ttl_hours || ' hours')::interval,
        model_version = EXCLUDED.model_version
    RETURNING id INTO v_id;

    RETURN v_id;
END;
$$;

-- Function to record cache hit
CREATE OR REPLACE FUNCTION record_cache_hit(p_cache_id UUID)
RETURNS VOID
LANGUAGE plpgsql
AS $$
BEGIN
    UPDATE query_cache
    SET hit_count = hit_count + 1,
        last_hit_at = NOW()
    WHERE id = p_cache_id;
END;
$$;

-- Function to invalidate cache entries for a document
-- Called when documents are re-ingested
CREATE OR REPLACE FUNCTION invalidate_cache_for_document(p_document_id UUID)
RETURNS INTEGER
LANGUAGE plpgsql
AS $$
DECLARE
    v_count INTEGER;
BEGIN
    DELETE FROM query_cache
    WHERE sources @> jsonb_build_array(jsonb_build_object('document_id', p_document_id::text));

    GET DIAGNOSTICS v_count = ROW_COUNT;
    RETURN v_count;
END;
$$;

-- Function to cleanup expired cache entries
CREATE OR REPLACE FUNCTION cleanup_expired_cache()
RETURNS INTEGER
LANGUAGE plpgsql
AS $$
DECLARE
    v_count INTEGER;
BEGIN
    DELETE FROM query_cache
    WHERE expires_at < NOW();

    GET DIAGNOSTICS v_count = ROW_COUNT;
    RETURN v_count;
END;
$$;

-- Function to get cache statistics
CREATE OR REPLACE FUNCTION get_cache_stats()
RETURNS TABLE (
    total_entries BIGINT,
    active_entries BIGINT,
    expired_entries BIGINT,
    total_hits BIGINT,
    avg_hits_per_entry FLOAT,
    oldest_entry TIMESTAMPTZ,
    newest_entry TIMESTAMPTZ,
    storage_estimate_mb FLOAT
)
LANGUAGE plpgsql
AS $$
BEGIN
    RETURN QUERY
    SELECT
        COUNT(*)::BIGINT AS total_entries,
        COUNT(*) FILTER (WHERE expires_at > NOW())::BIGINT AS active_entries,
        COUNT(*) FILTER (WHERE expires_at <= NOW())::BIGINT AS expired_entries,
        COALESCE(SUM(hit_count), 0)::BIGINT AS total_hits,
        COALESCE(AVG(hit_count), 0)::FLOAT AS avg_hits_per_entry,
        MIN(created_at) AS oldest_entry,
        MAX(created_at) AS newest_entry,
        (pg_total_relation_size('query_cache') / 1024.0 / 1024.0)::FLOAT AS storage_estimate_mb
    FROM query_cache;
END;
$$;

COMMIT;

-- Verification queries (run after migration):
-- SELECT * FROM get_cache_stats();
-- SELECT indexname FROM pg_indexes WHERE tablename = 'query_cache';
