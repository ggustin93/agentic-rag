-- Migration: make the full-text arm of hybrid_search work for natural-language questions
--
--  * OR matching: the tsquery is built from the query's lexemes (stopwords removed by the
--    text-search config) joined with OR, ranked by ts_rank_cd. The previous websearch_to_tsquery
--    ANDed every word, so a full question matched no chunk and the fused ranking was the vector
--    arm alone.
--  * fts_config: text-search configuration, default 'french' (unchanged behaviour). Set it to the
--    language of the corpus ('english', ...). It is a runtime parameter, but the GIN indexes on
--    chunks are built for one configuration (see the note at the end of this file).
--  * search_mode: 'hybrid' (default, RRF of both arms), 'vector' or 'fts' (one arm only, for
--    ablations).
--  * The full-text arm now keeps its best-ranked rows (the old LIMIT had no ORDER BY, so it kept
--    arbitrary matches), and is not subject to similarity_threshold: a lexical match is not
--    discarded because its cosine similarity is low. The threshold only filters the vector arm.
--  * rrf_k default 50, as in the application config (RRF_K) and SupabaseRestClient.
--
-- The signature changes, so the previous 8-argument version (migration 006) is dropped explicitly:
-- keeping both would make PostgREST fail with an ambiguous-function error.

BEGIN;

DROP FUNCTION IF EXISTS hybrid_search(text, vector, int, float, int, boolean, int, int);

CREATE OR REPLACE FUNCTION hybrid_search(
  query_text text,
  query_embedding vector(1536),
  match_count int DEFAULT 20,
  similarity_threshold float DEFAULT 0.0,
  rrf_k int DEFAULT 50,
  exclude_toc boolean DEFAULT TRUE,
  max_per_doc int DEFAULT 3,
  ef_search int DEFAULT 100,
  fts_config text DEFAULT 'french',
  search_mode text DEFAULT 'hybrid'
)
RETURNS TABLE (
  chunk_id uuid,
  document_id uuid,
  content text,
  context text,
  contextualized_content text,
  similarity float,
  metadata jsonb,
  document_title text,
  document_source text,
  document_metadata jsonb,
  score float
)
LANGUAGE plpgsql
AS $$
DECLARE
  cfg regconfig := fts_config::regconfig;
  -- plainto_tsquery stems and drops stopwords and yields 'a' & 'b'; swap AND for OR.
  -- Lexemes are quoted and never contain " & ", so the replace is safe. The cast (not
  -- to_tsquery) keeps the lexemes as they are: stemming them twice turns 'agre' into 'agr',
  -- which no longer matches the indexed 'agre'.
  fts_query tsquery :=
    replace(plainto_tsquery(fts_config::regconfig, query_text)::text, ' & ', ' | ')::tsquery;
BEGIN
  IF search_mode NOT IN ('hybrid', 'vector', 'fts') THEN
    RAISE EXCEPTION 'search_mode must be hybrid, vector or fts, got %', search_mode;
  END IF;

  -- Set HNSW ef_search parameter for this query
  PERFORM set_hnsw_ef_search(ef_search);

  RETURN QUERY
  WITH full_text AS (
    SELECT ft.id, ft.rank
    FROM (
      SELECT c.id,
             ROW_NUMBER() OVER(ORDER BY ts_rank_cd(
               to_tsvector(cfg, COALESCE(c.contextualized_content, c.content)), fts_query
             ) DESC, c.id) as rank
      FROM chunks c
      WHERE search_mode <> 'vector'
        AND to_tsvector(cfg, COALESCE(c.contextualized_content, c.content)) @@ fts_query
        AND (NOT exclude_toc OR COALESCE(c.is_toc, FALSE) = FALSE)
    ) ft
    WHERE ft.rank <= match_count * 3
  ),
  semantic AS (
    SELECT c.id,
           ROW_NUMBER() OVER(ORDER BY c.embedding <=> query_embedding) as rank
    FROM chunks c
    WHERE search_mode <> 'fts'
      AND c.embedding IS NOT NULL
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
      c.context,
      c.contextualized_content,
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
           ROW_NUMBER() OVER(
             PARTITION BY combined.document_id
             ORDER BY combined.score DESC, combined.similarity DESC NULLS LAST, combined.chunk_id
           ) as doc_rank
    FROM combined
  )
  SELECT
    ranked.chunk_id,
    ranked.document_id,
    ranked.content,
    ranked.context,
    ranked.contextualized_content,
    ranked.similarity,
    ranked.metadata,
    ranked.document_title,
    ranked.document_source,
    ranked.document_metadata,
    ranked.score
  FROM ranked
  WHERE ranked.doc_rank <= max_per_doc
  -- Fused scores tie often (rank r in one arm only scores the same in either arm): break ties by
  -- cosine similarity, then by id, so the order is the same on every call.
  ORDER BY ranked.score DESC, ranked.similarity DESC NULLS LAST, ranked.chunk_id
  LIMIT match_count;
END;
$$;

COMMIT;

-- Full-text index and language
-- The GIN indexes idx_chunks_content_fts (schema.sql) and idx_chunks_contextualized_fts (003) are
-- expression indexes on to_tsvector('french', ...). Postgres can only use an expression index when
-- the query uses the same configuration, so for fts_config <> 'french' the full-text arm scans the
-- table and recomputes the tsvector per row: fine up to a few thousand chunks (the demo corpus has
-- 41). For a larger corpus in another language, add an index matching the function's expression:
--
--   CREATE INDEX idx_chunks_fts_english ON chunks
--     USING gin (to_tsvector('english', COALESCE(contextualized_content, content)));
--
-- and drop the French ones if unused. Documents and queries must use the same configuration.
