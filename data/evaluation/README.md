# Evaluation Data

Ground truth datasets and evaluation results for RAG quality measurement.

## Reproducible demo evaluation

`demo_ground_truth.json` holds 39 hand-labelled queries over the demo corpus
(`data/examples/output/`, 5 fictional "NeuralFlow AI" documents, 41 chunks). Anyone can reproduce
the numbers against a disposable local Supabase, no hosted project and no real data:

```bash
# Prerequisites: Docker, the Supabase CLI, psql, make, uv, `make install`, and OPENAI_API_KEY in .env
make demo-db        # supabase start, reset, apply sql/schema.sql + migrations, ingest the demo corpus
make eval-demo      # IR metrics + LLM-as-judge, results in data/evaluation/eval_demo*.json
make demo-db-stop   # teardown: supabase stop --no-backup (deletes the local database)
```

Both targets set `DATABASE_URL`, `SUPABASE_URL` and `SUPABASE_SERVICE_KEY` to the local stack on the
command line, which overrides `.env`: they cannot reach another database. They also pin the settings
that change the numbers to their defaults (similarity threshold, limit, embedding model, chunking,
title rerank, contextual retrieval, reranker), so a stray value in `.env` cannot shift the results.
`make demo-db` resets the local database every time, so it is safe to re-run. The first
`supabase start` pulls Docker images. `supabase/config.toml` only keeps Postgres, the REST API and
auth (which provides the local keys).

**Cost.** Ingestion embeds 41 chunks (`text-embedding-3-small`, well under one cent). `eval-demo`
embeds 39 queries twice (negligible) and the judge scores every retrieved chunk of the 34 in-scope
queries with `gpt-5.4-mini`: 85 calls in the reference run, about 0.08 USD. Runtime is about 30
seconds for `demo-db` (after the first start) and one minute for `eval-demo`.

**Query types.** Each query has `metadata.type`: `single-fact` (22, the answer is in one chunk),
`multi-hop` (12, the question has two parts stated in different chunks, so no single chunk answers
it) and `out-of-scope` (5, no expected chunk). Out-of-scope queries are not part of the retrieval
and judge numbers below: the IR metrics would score them a vacuous 1.0 (empty relevant set), and
`--llm-judge` ignores `--include-out-of-scope` altogether, so do not pass that flag to reproduce
these numbers. Whether the system refuses such queries is measured at answer level, in later work,
not here.

**Labelling rule.** A chunk is relevant to a query if its own text states the answer value the
query asks for, so that a reader could copy the answer from it (the value, not just the topic).
Every such chunk is labelled, including the same fact repeated in another document and the overlap
shared by two neighbouring chunks. A truncated fragment, a different value for a similar quantity
(for example employee retention for a customer retention question) and a value that must be
computed from several table cells do not count. For a single-fact query the chunk must contain the
whole answer; for a multi-hop query a chunk is relevant if it states the answer to at least one of
the parts, and the query is written so that the parts do not co-occur in any one chunk. The
dataset was labelled by a single annotator and not cross-checked: treat the labels as careful but
not independently verified.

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

### Reference run

Default retrieval parameters (`SEARCH_SIMILARITY_THRESHOLD` 0.50, limit 8, k=10), straight call of
the SQL `hybrid_search` function: no reranker, no query expansion, no title rerank, at most 3 chunks
per document. n = 34 in-scope queries. Hit@10 comes with a 95% Wilson interval; the other metrics
are means over the same 34 queries.

| Metric | IR (hand labels) | LLM judge |
|--------|------------------|-----------|
| Hit@10 [95% CI] | 0.56 [0.39, 0.71] | 0.65 [0.48, 0.79] |
| MRR | 0.49 | 0.51 |
| NDCG@10 | 0.42 | 0.54 |
| Recall@10 | 0.43 | n/a (see below) |
| Precision@10 | 0.08 | 0.11 |

Precision@10 is low by construction: at most 8 chunks are returned and most queries have one or two
relevant chunks. Judge recall is relative to what was retrieved, so it equals Hit@10: use Hit@10,
MRR, NDCG and Precision. Results move by a few points between runs (query embeddings and the judge
are not deterministic).

By type (Hit@10 with 95% Wilson interval): single-fact n=22, IR 0.50 [0.31, 0.69], judge 0.55
[0.35, 0.73]; multi-hop n=12, IR 0.67 [0.39, 0.86], judge 0.83 [0.55, 0.95]. The intervals overlap
widely: with 22 and 12 queries this data does not show that one type is easier than the other.

**Caveats, read before quoting the numbers.**

- **Most misses are a threshold effect, not a ranking effect.** 11 of the 34 in-scope queries
  retrieve nothing at the default threshold 0.50 (no chunk is similar enough), and they account for
  11 of the 15 IR misses and 11 of the 12 judge misses. On the 23 queries that retrieve something,
  Hit@10 is 0.83 [0.63, 0.93] (IR) and 0.96 [0.79, 0.99] (judge); that subset is selected after the
  fact and is only an illustration. Lowering the threshold recovers most of them. One row of
  `run_evaluation.py --dataset data/evaluation/demo_ground_truth.json --experiment` (IR labels):

  | Threshold | Hit@10 [95% CI] | MRR | NDCG@10 | Recall@10 | Precision@10 |
  |-----------|-----------------|-----|---------|-----------|--------------|
  | 0.50 (default) | 0.56 [0.39, 0.71] | 0.49 | 0.42 | 0.43 | 0.08 |
  | 0.30 | 0.88 [0.73, 0.95] | 0.76 | 0.66 | 0.70 | 0.13 |

  (0.20 gives Hit@10 0.91.) The default is not changed here: the same value also drives the
  out-of-scope refusal (`OUT_OF_SCOPE_THRESHOLD`), so it trades recall against refusing questions the
  corpus cannot answer.
- **The full-text arm contributes nothing on these queries.** The full-text index and query use the
  PostgreSQL `'french'` text-search configuration, and the corpus and queries are English. Checked
  with `psql`, using the same predicate as `hybrid_search`
  (`to_tsvector('french', content) @@ websearch_to_tsquery('french', query)`): 0 of the 34 in-scope
  queries match any chunk, so the fused ranking is the vector arm alone. The configuration is only
  part of the reason: `websearch_to_tsquery` ANDs every word, so a full-sentence question rarely
  matches; with the `'english'` configuration 4 of 34 queries match one chunk or more, while a
  single keyword such as `founded` matches 3 chunks under both. These numbers therefore measure
  essentially the vector arm, not the hybrid behaviour.
- **Two queries cannot reach recall 1.0:** each has 4 labelled chunks in the same document and
  `hybrid_search` returns at most 3 chunks per document.
- **Neither column is ground truth.** The IR column depends on one annotator's labels, which were
  not cross-checked. The judge is lenient: it scored an action-items table with no date as relevant
  for a launch-date question, so it inflates Hit@10 and Precision and its failures are not
  independent of the retrieval it grades. Compare them as two imperfect views, not as a range that
  contains the true value.
- n = 34 gives wide intervals (about plus or minus 0.15 on Hit@10). Differences of a few points
  between runs, settings or query types are not meaningful.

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
| `demo_ground_truth.json` | 39 labelled queries on the demo corpus (stable chunk keys, labelling rule above), used by `make eval-demo` |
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
