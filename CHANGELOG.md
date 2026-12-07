# Changelog

All notable changes to this project are documented here.

Format based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
adhering to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0] - 2026-12-07

First public release.

### Added

- **Ingestion**: Docling-based reading of PDF, Office, HTML, Markdown, text and audio files; token-aware
  hybrid chunking; optional LLM contextual retrieval; optional image descriptions; embeddings stored in
  Supabase pgvector (`sql/schema.sql` and `sql/migrations/`).
- **Retrieval**: hybrid search (pgvector similarity + PostgreSQL full-text) fused with Reciprocal Rank
  Fusion, title boost, optional LLM query expansion, optional cross-encoder reranking, off by default (FlashRank, BGE or
  Jina), out-of-scope detection and an optional semantic cache.
- **Agents**: PydanticAI agents (`rag`, `weather`) with `@mention` routing, a tool registry and an
  agent factory; per-agent model and temperature overrides; OpenAI-compatible providers (OpenAI,
  Mistral, OpenRouter, Ollama).
- **API** (FastAPI): streaming chat over Server-Sent Events, agent, document, system and health
  endpoints under `/api/v1`.
- **Web UI** (Next.js 15): streaming chat, source citations, document viewer with source
  highlighting, agent selector and settings.
- **Evaluation framework** (`packages/core/evaluation`): retrieval metrics (Precision, Recall, MRR,
  NDCG, Hit Rate), keyword metrics, RAGAS-style generation metrics and an LLM-as-judge evaluator, with
  `scripts/run_evaluation.py` and `scripts/annotate_ground_truth.py`.
- **Optional web scraper** (Crawl4AI, `scraper` extra) writing Markdown for ingestion.
- **Tooling**: Makefile, Docker Compose stack, GitHub Actions CI and image build workflow, pre-commit
  hooks (Ruff), fictional demo corpus in `data/examples/output/`.
