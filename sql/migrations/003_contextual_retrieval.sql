-- Migration: Add contextual retrieval support
-- Adds context column for storing LLM-generated context per chunk
-- And contextualized_content for combined FTS search
--
-- Based on Anthropic's contextual retrieval paper showing +35% retrieval accuracy
-- Conservative estimate for French: +20-25%
--
-- Run this migration against your Supabase database

BEGIN;

-- Add columns for contextual retrieval
-- context: LLM-generated context situating the chunk in the document
-- contextualized_content: Combined context + content for enhanced FTS
ALTER TABLE chunks
ADD COLUMN IF NOT EXISTS context TEXT,
ADD COLUMN IF NOT EXISTS contextualized_content TEXT;

-- Create GIN index for French FTS on contextualized content
-- This enables fast full-text search on the enriched content
CREATE INDEX IF NOT EXISTS idx_chunks_contextualized_fts
ON chunks USING gin(to_tsvector('french', COALESCE(contextualized_content, content)));

-- Add comment documenting the columns
COMMENT ON COLUMN chunks.context IS 'LLM-generated context situating this chunk within the document (Anthropic contextual retrieval)';
COMMENT ON COLUMN chunks.contextualized_content IS 'Combined context + original content for enhanced FTS matching';

-- Update hybrid_search function to use contextualized_content for FTS when available
-- Falls back to content if contextualized_content is NULL
CREATE OR REPLACE FUNCTION hybrid_search(
  query_text text,
  query_embedding vector(1536),
  match_count int DEFAULT 20,
  similarity_threshold float DEFAULT 0.0,
  rrf_k int DEFAULT 60,
  exclude_toc boolean DEFAULT TRUE,
  max_per_doc int DEFAULT 3,
  ef_search int DEFAULT 100
)
RETURNS TABLE (
  chunk_id uuid,
  document_id uuid,
  content text,
  similarity float,
  metadata jsonb,
  document_title text,
  document_source text,
  document_metadata jsonb,
  score float
)
LANGUAGE plpgsql
AS $$
BEGIN
  -- Set HNSW ef_search parameter for this query
  PERFORM set_hnsw_ef_search(ef_search);

  RETURN QUERY
  WITH full_text AS (
    SELECT c.id,
           c.document_id as doc_id,
           ROW_NUMBER() OVER(ORDER BY ts_rank_cd(
             to_tsvector('french', COALESCE(c.contextualized_content, c.content)),
             websearch_to_tsquery('french', query_text)
           ) DESC) as rank
    FROM chunks c
    WHERE to_tsvector('french', COALESCE(c.contextualized_content, c.content)) @@ websearch_to_tsquery('french', query_text)
      AND (NOT exclude_toc OR COALESCE(c.is_toc, FALSE) = FALSE)
    LIMIT match_count * 3
  ),
  semantic AS (
    SELECT c.id,
           c.document_id as doc_id,
           ROW_NUMBER() OVER(ORDER BY c.embedding <=> query_embedding) as rank
    FROM chunks c
    WHERE c.embedding IS NOT NULL
      AND (1 - (c.embedding <=> query_embedding)) >= similarity_threshold
      AND (NOT exclude_toc OR COALESCE(c.is_toc, FALSE) = FALSE)
    ORDER BY c.embedding <=> query_embedding
    LIMIT match_count * 3
  ),
  -- Combine and score results
  combined AS (
    SELECT
      c.id AS chunk_id,
      c.document_id,
      c.content,
      (1 - (c.embedding <=> query_embedding))::float AS similarity,
      c.metadata,
      d.title AS document_title,
      d.source AS document_source,
      d.metadata AS document_metadata,
      (COALESCE(1.0 / (rrf_k + f.rank), 0.0) + COALESCE(1.0 / (rrf_k + s.rank), 0.0))::float AS score
    FROM chunks c
    JOIN documents d ON c.document_id = d.id
    LEFT JOIN full_text f ON c.id = f.id
    LEFT JOIN semantic s ON c.id = s.id
    WHERE f.id IS NOT NULL OR s.id IS NOT NULL
  ),
  -- Limit chunks per document for diversity
  ranked AS (
    SELECT *,
           ROW_NUMBER() OVER(PARTITION BY combined.document_id ORDER BY combined.score DESC) as doc_rank
    FROM combined
  )
  SELECT
    ranked.chunk_id,
    ranked.document_id,
    ranked.content,
    ranked.similarity,
    ranked.metadata,
    ranked.document_title,
    ranked.document_source,
    ranked.document_metadata,
    ranked.score
  FROM ranked
  WHERE ranked.doc_rank <= max_per_doc
  ORDER BY ranked.score DESC
  LIMIT match_count;
END;
$$;

COMMIT;

-- Verification queries (run after migration):
-- SELECT column_name, data_type FROM information_schema.columns WHERE table_name = 'chunks' AND column_name IN ('context', 'contextualized_content');
-- SELECT indexname FROM pg_indexes WHERE tablename = 'chunks' AND indexname LIKE '%contextualized%';
