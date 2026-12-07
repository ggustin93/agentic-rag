# Evaluation Data

Ground truth datasets and evaluation results for RAG quality measurement.

## Reproducible demo evaluation

`demo_ground_truth.json` holds 39 hand-labelled queries over the demo corpus
(`data/examples/output/`, 6 fictional "NeuralFlow AI" documents, 53 chunks). Anyone can reproduce
the numbers against a disposable local Supabase, no hosted project and no real data:

```bash
# Prerequisites: Docker, the Supabase CLI, psql, make, `make install`, and OPENAI_API_KEY in .env
make demo-db        # supabase start, reset, apply sql/schema.sql + migrations, ingest the demo corpus
make eval-demo      # IR metrics + LLM-as-judge, results in data/evaluation/eval_demo*.json
make demo-db-stop   # teardown: supabase stop --no-backup (deletes the local database)
```

Both targets set `DATABASE_URL`, `SUPABASE_URL` and `SUPABASE_SERVICE_KEY` to the local stack on the
command line, which overrides `.env`: they cannot reach another database. `make demo-db` resets the
local database every time, so it is safe to re-run. The first `supabase start` pulls Docker images.
`supabase/config.toml` only keeps Postgres, the REST API and auth (which provides the local keys).

**Cost.** Ingestion embeds 53 chunks (`text-embedding-3-small`, well under one cent). `eval-demo`
embeds 39 queries twice (negligible) and the judge scores the top-k chunks of each of the 34
in-scope queries with `gpt-5.4-mini`: about 100 calls, estimated at 0.1 USD or less. Total runtime is about one
minute.

**Query types.** Each query has `metadata.type`: `single-fact` (22, answer in one chunk),
`multi-hop` (12, answer spread over at least 2 chunks, often 2 documents) and `out-of-scope` (5, no
expected chunk). Out-of-scope queries are skipped by the retrieval and judge metrics (pass
`--include-out-of-scope` to run_evaluation.py to retrieve for them anyway); they are kept for
answer-level tests. `output_simple.md` is a byte-identical copy of
`output_technical-architecture-guide.md`, so queries on that content expect both copies.

**Stable chunk keys.** Chunk IDs are UUIDs generated at each ingestion, so they change whenever the
corpus is re-ingested. The ground truth therefore stores `expected_doc_ids` as
`<source file name>#<sha1(chunk content.strip())[:10]>` (`chunk_key()` in
`packages/core/evaluation/ground_truth.py`). `run_evaluation.py` resolves the keys to the real chunk
IDs of the database it queries (`resolve_chunk_keys()`) before evaluating; IDs without a `#` are
used as is. The key stays valid as long as the chunk text is the same (same files, same chunker
settings). If the text changes, resolution fails with the list of unknown keys instead of silently
scoring against the wrong chunk: re-label those queries. To list the keys of the ingested chunks:

```bash
.venv/bin/python - <<'PY'
from packages.utils.supabase_client import SupabaseRestClient
from packages.core.evaluation.ground_truth import chunk_key
rows = SupabaseRestClient().client.table("chunks").select("content,chunk_index,documents(source)").execute().data
for r in sorted(rows, key=lambda r: (r["documents"]["source"], r["chunk_index"])):
    print(chunk_key(r["documents"]["source"], r["content"]), r["chunk_index"])
PY
```

**Reading the numbers.** The default retrieval parameters are used (`SEARCH_SIMILARITY_THRESHOLD`
0.50, limit 8, k=10, no reranker). The IR metrics are measured against the hand-labelled chunks. The
judge metrics ask an LLM which retrieved chunks are relevant; a query with no chunk judged relevant
counts as a miss. Judge recall is relative to what was retrieved, so it only equals Hit@K: use
P@K, MRR, NDCG and Hit@K. To see the effect of the threshold:
`run_evaluation.py --dataset data/evaluation/demo_ground_truth.json --experiment`.

Reference run (default settings, retrieval only, no reranker, 34 in-scope queries):

| Metric | IR (hand labels) | LLM judge |
|--------|------------------|-----------|
| Hit@10 | 0.529 | 0.676 |
| MRR | 0.478 | 0.555 |
| NDCG@10 | 0.393 | 0.575 |
| Recall@10 | 0.387 | n/a (see above) |
| Precision@10 | 0.076 | 0.124 |

By type (IR): single-fact Hit@10 0.50 and MRR 0.44, multi-hop Hit@10 0.58 and Recall@10 0.32.
Results can move by a few points between runs (query embeddings and judge are not deterministic).

## Your own documents

Create a dataset for your own documents with the same format. A small placeholder example can be
generated with:

```bash
python -m packages.core.evaluation.evaluator   # writes data/evaluation/sample_ground_truth.json
cp data/evaluation/sample_ground_truth.json data/evaluation/ground_truth.json
python scripts/annotate_ground_truth.py --status   # then replace placeholder IDs with real chunk IDs
```

## Files

| File | Description |
|------|-------------|
| `demo_ground_truth.json` | 39 labelled queries on the demo corpus (stable chunk keys), used by `make eval-demo` |
| `ground_truth.json` | Annotated queries with expected_doc_ids for your own documents (you create it) |
| `baseline.json` | Baseline metrics for comparison (`run_evaluation.py --baseline`) |
| `sample_ground_truth.json` | Placeholder example generated from the demo corpus |
| `eval_*.json` | Timestamped evaluation snapshots, including `eval_demo*.json` (git-ignored) |

## Ground Truth Format

```json
{
  "name": "demo_corpus_evaluation_v1",
  "version": "1.0.0",
  "queries": [
    {
      "query": "When was NeuralFlow AI founded?",
      "expected_doc_ids": ["chunk-uuid-1", "chunk-uuid-2"],
      "expected_keywords": ["2023", "founded"],
      "intent": "definition",
      "difficulty": "easy"
    }
  ]
}
```

## Title Boost vs Highlight Keywords

Keyword extraction is split in two (see `packages/core/tools/search_knowledge_base.py`):

- `_get_keywords_for_title_boost()` keeps domain terms for accurate retrieval
- `_get_keywords_for_highlighting()` also filters the `highlight` list of `config/stopwords.json`
  (domain terms that appear in almost every document) for a cleaner UI

```python
# Query: "Procedure for a project dossier", "dossier" being in the highlight stopwords
title_keywords = ['procedure', 'dossier']  # kept for title boost
highlight_keywords = []                     # filtered for the UI
```

## Evaluation Commands

```bash
# Standard retrieval evaluation
python scripts/run_evaluation.py --verbose

# LLM-as-Judge (unbiased, recommended)
python scripts/run_evaluation.py --llm-judge --max-queries 10

# Save with timestamp
python scripts/run_evaluation.py --output data/evaluation/eval_$(date +%Y%m%d_%H%M%S).json
```

## Metrics Reference

| Metric | Target | Description |
|--------|--------|-------------|
| **MRR** | > 0.7 | Mean Reciprocal Rank - position of first relevant result |
| **Hit@10** | > 0.8 | At least one relevant result in top 10 |
| **P@10** | > 0.3 | Precision - % of top 10 that are relevant |
| **R@10** | > 0.7 | Recall - % of relevant docs found in top 10 |
| **Keyword Recall** | > 0.7 | % of expected keywords found in results |

See `packages/core/evaluation/README.md` for full documentation.
