-- Migration: Add is_image_description column for AI-generated image descriptions
-- These chunks should be treated with lower confidence in search results

-- Add column to chunks table
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS is_image_description BOOLEAN DEFAULT FALSE;

-- Add comment explaining the purpose
COMMENT ON COLUMN chunks.is_image_description IS 'True if chunk contains AI-generated image description (VLM output). These should have lower weight in search results due to potential hallucinations.';

-- Create index for filtering
CREATE INDEX IF NOT EXISTS idx_chunks_is_image_description ON chunks (is_image_description) WHERE is_image_description = TRUE;

-- Update hybrid_search function to optionally exclude or penalize image descriptions
CREATE OR REPLACE FUNCTION hybrid_search(
    query_text TEXT,
    query_embedding vector(1536),
    match_count INT DEFAULT 10,
    full_text_weight FLOAT DEFAULT 0.5,
    semantic_weight FLOAT DEFAULT 0.5,
    rrf_k INT DEFAULT 50,
    exclude_toc BOOLEAN DEFAULT TRUE,
    exclude_image_descriptions BOOLEAN DEFAULT FALSE,  -- New parameter
    image_description_penalty FLOAT DEFAULT 0.3  -- Score penalty for image descriptions (0-1)
)
RETURNS TABLE (
    chunk_id UUID,
    document_id UUID,
    content TEXT,
    chunk_metadata JSONB,
    document_title TEXT,
    document_source TEXT,
    similarity FLOAT,
    fts_rank FLOAT,
    combined_score FLOAT,
    is_toc BOOLEAN,
    is_image_description BOOLEAN
) AS $$
WITH semantic_results AS (
    SELECT
        c.id,
        c.document_id,
        c.content,
        c.metadata,
        c.is_toc,
        COALESCE(c.is_image_description, FALSE) as is_image_description,
        1 - (c.embedding <=> query_embedding) AS similarity,
        ROW_NUMBER() OVER (ORDER BY c.embedding <=> query_embedding) AS rank
    FROM chunks c
    WHERE c.embedding IS NOT NULL
      AND (NOT exclude_toc OR COALESCE(c.is_toc, FALSE) = FALSE)
      AND (NOT exclude_image_descriptions OR COALESCE(c.is_image_description, FALSE) = FALSE)
    ORDER BY c.embedding <=> query_embedding
    LIMIT match_count * 3
),
fts_results AS (
    SELECT
        c.id,
        c.document_id,
        c.content,
        c.metadata,
        c.is_toc,
        COALESCE(c.is_image_description, FALSE) as is_image_description,
        ts_rank_cd(
            to_tsvector('french', COALESCE(c.contextualized_content, c.content)),
            websearch_to_tsquery('french', query_text)
        ) AS fts_rank,
        ROW_NUMBER() OVER (ORDER BY ts_rank_cd(
            to_tsvector('french', COALESCE(c.contextualized_content, c.content)),
            websearch_to_tsquery('french', query_text)
        ) DESC) AS rank
    FROM chunks c
    WHERE to_tsvector('french', COALESCE(c.contextualized_content, c.content)) @@ websearch_to_tsquery('french', query_text)
      AND (NOT exclude_toc OR COALESCE(c.is_toc, FALSE) = FALSE)
      AND (NOT exclude_image_descriptions OR COALESCE(c.is_image_description, FALSE) = FALSE)
    ORDER BY fts_rank DESC
    LIMIT match_count * 3
),
combined AS (
    SELECT
        COALESCE(s.id, f.id) AS id,
        COALESCE(s.document_id, f.document_id) AS document_id,
        COALESCE(s.content, f.content) AS content,
        COALESCE(s.metadata, f.metadata) AS metadata,
        COALESCE(s.is_toc, f.is_toc, FALSE) AS is_toc,
        COALESCE(s.is_image_description, f.is_image_description, FALSE) AS is_image_description,
        COALESCE(s.similarity, 0) AS similarity,
        COALESCE(f.fts_rank, 0) AS fts_rank,
        -- RRF score with optional penalty for image descriptions
        (
            (semantic_weight * (1.0 / (rrf_k + COALESCE(s.rank, 1000)))) +
            (full_text_weight * (1.0 / (rrf_k + COALESCE(f.rank, 1000))))
        ) * CASE
            WHEN COALESCE(s.is_image_description, f.is_image_description, FALSE) = TRUE
            THEN (1.0 - image_description_penalty)
            ELSE 1.0
        END AS combined_score
    FROM semantic_results s
    FULL OUTER JOIN fts_results f ON s.id = f.id
)
SELECT
    c.id AS chunk_id,
    c.document_id,
    c.content,
    c.metadata AS chunk_metadata,
    d.title AS document_title,
    d.source AS document_source,
    c.similarity,
    c.fts_rank,
    c.combined_score,
    c.is_toc,
    c.is_image_description
FROM combined c
JOIN documents d ON c.document_id = d.id
ORDER BY c.combined_score DESC
LIMIT match_count;
$$ LANGUAGE sql STABLE;
