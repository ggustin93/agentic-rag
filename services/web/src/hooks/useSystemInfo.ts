'use client';

import { useEffect, useState, useRef, useCallback } from 'react';

export interface SystemConfig {
  llm: { model: string; provider: string };
  embeddings: { model: string; dimensions: number };
  chunking: { chunk_size: number; chunk_overlap: number };
  retrieval?: {
    query_expansion_enabled: boolean;
    query_expansion_model: string;
    title_rerank_enabled: boolean;
    title_rerank_boost: number;
    rrf_k: number;
    similarity_threshold: number;
    reranker_enabled: boolean;
    reranker_model: string;
    reranker_top_k: number;
  };
}

export interface Document {
  filename: string;
  path: string;
  size: number;
  type: string;
  ingested_at: string;
}

export interface WebSource {
  url: string;
  title: string;
  pages_count: number;
  scraped_at: string;
}

interface SystemInfoState {
  config: SystemConfig | null;
  documents: Document[];
  webSources: WebSource[];
  loading: boolean;
  error: string | null;
}

const STALE_MS = 5 * 60 * 1000; // 5 minutes

/**
 * Fetches system info only when `enabled` is true.
 * Caches results for 5 minutes to avoid redundant fetches.
 */
export function useSystemInfo(enabled: boolean): SystemInfoState {
  const [state, setState] = useState<SystemInfoState>({
    config: null,
    documents: [],
    webSources: [],
    loading: false,
    error: null,
  });

  const lastFetchedAt = useRef<number>(0);
  const hasFetched = useRef(false);

  const fetchData = useCallback(async () => {
    const apiUrl = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000/api/v1';

    setState(prev => ({ ...prev, loading: true, error: null }));

    try {
      const [configRes, docsRes, sourcesRes] = await Promise.all([
        fetch(`${apiUrl}/system/config`),
        fetch(`${apiUrl}/system/documents`),
        fetch(`${apiUrl}/system/sources`),
      ]);

      const config = configRes.ok ? await configRes.json() : null;
      const docsData = docsRes.ok ? await docsRes.json() : { documents: [] };
      const sourcesData = sourcesRes.ok ? await sourcesRes.json() : { sources: [] };

      setState({
        config,
        documents: docsData.documents || [],
        webSources: sourcesData.sources || [],
        loading: false,
        error: null,
      });

      lastFetchedAt.current = Date.now();
      hasFetched.current = true;
    } catch (e) {
      setState(prev => ({
        ...prev,
        loading: false,
        error: e instanceof Error ? e.message : 'Failed to fetch system info',
      }));
    }
  }, []);

  useEffect(() => {
    if (!enabled) return;

    const isFresh = hasFetched.current && Date.now() - lastFetchedAt.current < STALE_MS;
    if (isFresh) return;

    fetchData();
  }, [enabled, fetchData]);

  return state;
}
