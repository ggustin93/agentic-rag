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
make eval-ablation  # ablation + threshold sweep + out-of-scope leakage with bootstrap CIs (no LLM)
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
queries with `gpt-5.4-mini`: 272 calls at the default threshold 0.30, about 0.26 USD (85 calls and 0.08 USD at the earlier
threshold 0.50). Runtime is about 30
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

### Current results (defaults since the 0.30 change)

`make demo-db && make eval-demo && make eval-ablation` on a database rebuilt from scratch, with the
current defaults: `SEARCH_SIMILARITY_THRESHOLD` 0.30, limit 8, k=10, at most 5 chunks per document,
English full-text configuration (migration 007), reranker off. n = 34 in-scope queries, one run.

`make eval-demo` (the SQL function `hybrid_search` called directly; the agent's search tool adds
query expansion and a title boost on top, which these retrieval numbers do not cover):

| Metric | IR (hand labels) | LLM judge |
|--------|------------------|-----------|
| Hit@10 | 1.00 | 0.97 |
| MRR | 0.78 | 0.77 |
| NDCG@10 | 0.74 | 0.81 |
| Recall@10 | 0.86 | n/a |
| Precision@10 | 0.16 | 0.20 |

LLM judge per retrieval arm (`--llm-judge --search-mode vector`, file `eval_demo_judge_vector.json`):
vector-only Hit@10 0.94, MRR 0.73, NDCG@10 0.77, against hybrid 0.97 / 0.77 / 0.81. One run each, no
interval: read it as consistent with the hand-label table, not as a separate result.

`make eval-ablation` (mean [95% bootstrap CI]):

| Configuration | Hit@10 | MRR | NDCG@10 | Recall@10 |
|---|---|---|---|---|
| vector-only | 0.94 [0.85, 1.00] | 0.77 [0.65, 0.88] | 0.71 [0.60, 0.82] | 0.80 [0.69, 0.90] |
| full-text-only | 1.00 [1.00, 1.00] | 0.66 [0.53, 0.78] | 0.63 [0.53, 0.72] | 0.81 [0.72, 0.89] |
| hybrid RRF | 1.00 [1.00, 1.00] | 0.78 [0.67, 0.88] | 0.74 [0.65, 0.83] | 0.86 [0.78, 0.93] |
| hybrid + reranker (opt-in) | 1.00 [1.00, 1.00] | 0.58 [0.47, 0.69] | 0.60 [0.52, 0.68] | 0.86 [0.78, 0.93] |
| random chunks (chance) | 0.35 [0.31, 0.40] | 0.13 [0.11, 0.15] | 0.12 [0.11, 0.13] | 0.20 [0.19, 0.21] |

Paired difference against vector-only: hybrid RRF Hit@10 +0.06 [+0.00, +0.15], MRR +0.01 [-0.08,
+0.10], NDCG@10 +0.03 [-0.05, +0.10], Recall@10 +0.06 [-0.01, +0.15]. Hybrid + reranker against
hybrid RRF: MRR -0.20 [-0.33, -0.07], NDCG@10 -0.14 [-0.23, -0.06]. By type, hybrid RRF: single-fact
(n=22) Hit@10 1.00, MRR 0.78 [0.65, 0.90]; multi-hop (n=12) Hit@10 1.00, MRR 0.77 [0.58, 0.94]; the
two types are not separated.

How to read it:

- **At 0.30, hybrid and vector-only are not separated.** Every paired interval contains or touches
  0. The large hybrid gain reported below was measured at the previous default 0.50, where the
  vector arm returned nothing for 11 of the 34 queries and the full-text arm rescued them. Lowering
  the threshold removed most of that gap. What hybrid still buys on this corpus is robustness to
  the threshold, not a better ranking.
- **The reranker still hurts ranking**, which is why it is now off by default.
- **0.30 was chosen on these same 34 queries**, with no held-out set; expect lower numbers on new
  queries. Chance level is Hit@10 0.35 (8 chunks returned out of 41).
- These runs include a fix to migration 007 found in review: the query words were stemmed twice
  (`agreed` became `agr` and no longer matched the indexed `agre`). Before the fix, full-text-only
  Hit@10 was 0.91 and hybrid 0.97 at 0.30. The history sections below predate the fix.
- The hand-label numbers above also include a deterministic tie-break in the final ordering of
  `hybrid_search` (fused scores tie often; ties are now broken by cosine similarity, then by id).
  It moved hybrid MRR from 0.75 to 0.78. The LLM-judge columns and the answer-level runs were
  measured just before it and were not repeated.
- "Hit@10" is computed on the 8 chunks returned (limit 8), so it is a Hit@8.
- The result files of these runs are committed next to this file (`eval_demo*.json`), each with the
  command and the date.

### Answer level: single-shot against the multi-step loop

`run_evaluation.py --dataset data/evaluation/demo_ground_truth.json --eval-responses --max-queries 39
--runs 3 [--single-shot]` with the `make eval-ablation` environment (`make -n eval-ablation` prints
it). Agent and judge `gpt-5.4-mini`, defaults as above. Files: `eval_demo_answers_multi_step.json`
and `eval_demo_answers_single_shot.json`, 3 runs each, no error record. Mean over queries (runs
averaged first), 95% bootstrap interval:

| Mode | Queries | Faithfulness | Relevance | Completeness | Keyword recall | Searches per answer |
|---|---|---|---|---|---|---|
| single-shot (one search) | all in-scope (34) | 0.93 [0.85, 0.99] | 0.93 [0.85, 1.00] | 0.92 [0.82, 0.99] | 0.86 [0.74, 0.95] | 0.97 |
| multi-step loop (default) | all in-scope (34) | 0.95 [0.92, 0.98] | 0.99 [0.97, 1.00] | 0.95 [0.92, 0.98] | 0.90 [0.80, 0.97] | 1.08 |
| single-shot | multi-hop (12) | 0.92 [0.81, 0.99] | 0.81 [0.60, 0.99] | 0.77 [0.54, 0.96] | 0.74 [0.50, 0.93] | 0.92 |
| multi-step loop | multi-hop (12) | 0.90 [0.82, 0.97] | 0.97 [0.93, 1.00] | 0.88 [0.80, 0.95] | 0.90 [0.77, 1.00] | 1.28 |

Paired, loop minus single-shot, 34 queries: mean judge score +0.04 [-0.01, +0.09], completeness
+0.03 [-0.03, +0.11], relevance +0.06 [-0.01, +0.14], faithfulness +0.02 [-0.04, +0.11], keyword
recall +0.04 [-0.03, +0.12]. Multi-hop only (n=12): mean judge score +0.08 [-0.03, +0.21],
completeness +0.11 [-0.06, +0.30], keyword recall +0.16 [+0.00, +0.36]. No interval excludes 0.

- Hit over the union of everything retrieved in the turn (any labelled chunk): 1.00 with the loop,
  0.97 [0.91, 1.00] single-shot. The single-shot misses are the answers whose only search was
  refused by the cap, not a retrieval difference.
- The cap artefact: in single-shot mode 16 of 102 in-scope answers hit the cap (a parallel batch of
  two searches is refused whole) and 3 ran no search. Without those 3 records the paired difference
  on the mean judge score is +0.02 [-0.02, +0.06].
- Searches per answer (all 39 queries): loop 1.08 [1.01, 1.18] (multi-hop 1.28 [1.06, 1.53]),
  single-shot 0.97. Latency: 2.8 s [2.6, 3.1] with the loop, 2.9 s [2.7, 3.0] single-shot. Input
  tokens per answer: 2,587 against 2,457. Cost in USD is not reported: no price was passed
  (`--price-per-1m`).
- Refusals: in-scope answers declined 1 of 102 (loop) and 8 of 102 (single-shot); out-of-scope
  declined 15 of 15 in both.

The sections below are kept as the history of how these defaults were reached. They were measured
at threshold 0.50.

### Reference run (history: first release, threshold 0.50)

Retrieval parameters of the first release (`SEARCH_SIMILARITY_THRESHOLD` 0.50, limit 8, k=10), straight call of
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
  | 0.50 (previous default) | 0.56 [0.39, 0.71] | 0.49 | 0.42 | 0.43 | 0.08 |
  | 0.30 | 0.88 [0.73, 0.95] | 0.76 | 0.66 | 0.70 | 0.13 |

  (0.20 gives Hit@10 0.91.) Both this threshold and the out-of-scope gate
  (`OUT_OF_SCOPE_THRESHOLD`) have since been lowered to 0.30.
- **The full-text arm contributed nothing in this run** (fixed since by migration 007, which
  OR-matches the query words and takes `FTS_LANGUAGE`). The full-text index and query used the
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

### Ablation, threshold sweep and out-of-scope leakage at 0.50 (`make eval-ablation`)

`make eval-ablation` (after `make demo-db`) runs the same 34 in-scope queries through each
retrieval configuration and writes `data/evaluation/eval_demo_ablation.json`. No LLM call, 5 to
10 minutes (the local cross-encoder dominates), embeddings under one cent. Method and what the
intervals mean: `packages/core/evaluation/README.md`. In short: every cell is a mean over the 34
queries with a 95% percentile bootstrap interval over queries (10,000 resamples, seed 0), and every
difference is a **paired** bootstrap difference (same resampled queries). Results below: threshold
0.50, limit 8, k=10, 5 chunks per document at most (`MAX_CHUNKS_PER_DOCUMENT`, now pinned in the
Makefile), English full-text configuration (migration 007), one run, one annotator, no held-out
queries. Intervals cover query sampling only.

**Why the numbers moved from the reference run above.** The reference run used the SQL default of 3
chunks per document. The client now passes `MAX_CHUNKS_PER_DOCUMENT` (default 5): with 3 the
vector-only row reproduces the reference (Hit@10 0.56 [0.38, 0.74], MRR 0.49, NDCG@10 0.42,
Recall@10 0.43); with 5 it is 0.62. Both are shown; do not mix them.

| Configuration (5 chunks/doc) | Hit@10 | MRR | NDCG@10 | Recall@10 |
|---|---|---|---|---|
| vector-only | 0.62 [0.44, 0.76] | 0.50 [0.34, 0.66] | 0.44 [0.30, 0.58] | 0.46 [0.32, 0.61] |
| full-text-only | 0.94 [0.85, 1.00] | 0.66 [0.53, 0.79] | 0.61 [0.51, 0.71] | 0.76 [0.66, 0.86] |
| hybrid RRF | 0.97 [0.91, 1.00] | 0.76 [0.64, 0.87] | 0.69 [0.59, 0.78] | 0.79 [0.70, 0.89] |
| hybrid + reranker | 0.97 [0.91, 1.00] | 0.53 [0.41, 0.65] | 0.53 [0.46, 0.61] | 0.79 [0.70, 0.89] |
| random chunks (chance) | 0.35 [0.31, 0.40] | 0.13 [0.11, 0.15] | 0.12 [0.11, 0.13] | 0.20 [0.19, 0.21] |

Paired difference against vector-only:

| Configuration | Hit@10 | MRR | NDCG@10 | Recall@10 |
|---|---|---|---|---|
| full-text-only | +0.32 [+0.15, +0.50] | +0.16 [-0.04, +0.36] | +0.17 [+0.01, +0.33] | +0.30 [+0.16, +0.45] |
| hybrid RRF | +0.35 [+0.21, +0.53] | +0.26 [+0.11, +0.41] | +0.25 [+0.13, +0.38] | +0.33 [+0.20, +0.47] |
| hybrid + reranker | +0.35 [+0.21, +0.53] | +0.03 [-0.15, +0.20] | +0.09 [-0.04, +0.23] | +0.33 [+0.20, +0.47] |
| hybrid + reranker vs hybrid RRF | +0.00 [+0.00, +0.00] | -0.23 [-0.37, -0.10] | -0.16 [-0.23, -0.08] | +0.00 [+0.00, +0.00] |

With 3 chunks per document (the reference setting): vector-only 0.56 / 0.49 / 0.42 / 0.43, hybrid
RRF 0.88 [0.76, 0.97] / 0.75 / 0.66 / 0.73, hybrid + reranker 0.88 / 0.49 / 0.50 / 0.73 (same
column order); hybrid minus vector-only is +0.32 [+0.18, +0.47] on Hit@10 and +0.26 [+0.12, +0.41]
on MRR.

How to read it:

- **Hybrid beats vector-only, and the gain is large and paired-significant** on all four metrics,
  at the default threshold 0.50. This is consistent with the full-text arm rescuing the 11 queries whose
  best chunk is below 0.50 cosine similarity (it is not subject to the threshold); I did not isolate
  that per query. Hybrid
  versus full-text-only is not separated on Hit@10 (0.97 vs 0.94, each within the other's interval)
  and I did not compute that paired difference; do not read this as "the vector arm adds nothing".
- **Chance level matters on this corpus.** 8 chunks out of 41 are returned, so random retrieval
  already gets Hit@10 0.35. Hit@10 of 0.94 to 0.97 (33 or 32 of 34) is far above that, but it is
  less impressive than "0.97" sounds, and the headroom between configurations is mostly in MRR and
  NDCG. A larger corpus would make the same retrieval look worse.
- **The reranker does not help here, it hurts ranking.** Same retrieved set (Hit@10 and Recall@10
  are identical by construction: it only reorders 8 chunks), but MRR -0.23 [-0.37, -0.10] and
  NDCG@10 -0.16 [-0.23, -0.08] against hybrid without it (the point estimates are lower in both
  query types and at all 9 thresholds; the paired interval is only computed at 0.50). The reranker is the multilingual FlashRank model of the application defaults on
  English text. In a spot check of 12 queries many candidates scored 0.99 to 1.00, so the order among
  the top candidates is close to arbitrary; this is an observation, not a diagnosis. It is a
  result for this corpus and this model only.
- **By type** (n shown, intervals wide): hybrid RRF single-fact n=22 Hit@10 0.95 [0.86, 1.00] MRR
  0.75 [0.60, 0.89]; multi-hop n=12 Hit@10 1.00 [1.00, 1.00] MRR 0.78 [0.60, 0.96]. Vector-only:
  single-fact 0.50 [0.27, 0.73], multi-hop 0.83 [0.58, 1.00]. The two types are not separated by
  the data (intervals overlap in every row, including vector-only single-fact 0.50 vs multi-hop
  0.83). The per-type tables of every row are in the JSON and the console output.

**Threshold sweep** (Hit@10 / MRR, 95% CI; chunks per in-scope query in the last column):

| Threshold | vector-only Hit@10 | vector-only MRR | hybrid Hit@10 | hybrid MRR | vector chunks/query |
|---|---|---|---|---|---|
| 0.20 | 0.97 [0.91, 1.00] | 0.77 [0.66, 0.88] | 0.97 [0.91, 1.00] | 0.76 [0.65, 0.86] | 7.7 |
| 0.30 | 0.94 [0.85, 1.00] | 0.77 [0.65, 0.88] | 1.00 [1.00, 1.00] | 0.75 [0.64, 0.85] | 6.6 |
| 0.35 | 0.88 [0.76, 0.97] | 0.73 [0.59, 0.85] | 0.97 [0.91, 1.00] | 0.78 [0.67, 0.88] | 5.6 |
| 0.40 | 0.82 [0.68, 0.94] | 0.67 [0.53, 0.80] | 0.97 [0.91, 1.00] | 0.79 [0.68, 0.90] | 4.6 |
| 0.50 (previous default) | 0.62 [0.44, 0.76] | 0.50 [0.34, 0.66] | 0.97 [0.91, 1.00] | 0.76 [0.64, 0.87] | 2.9 |
| 0.60 | 0.26 [0.12, 0.41] | 0.23 [0.10, 0.37] | 0.91 [0.79, 1.00] | 0.71 [0.59, 0.83] | 1.0 |

(0.25, 0.45 and 0.55, NDCG and Recall: JSON and console output.) Paired differences against 0.50:
vector-only at 0.30 is +0.32 [+0.18, +0.47] Hit@10, +0.27 [+0.13, +0.41] MRR; at 0.40 +0.21
[+0.09, +0.35]; at 0.60 -0.35 [-0.53, -0.21]. For hybrid the threshold barely matters between 0.20
and 0.50: every paired interval for MRR and NDCG contains 0, those for Hit@10 and Recall contain or just
touch 0 (largest: Recall at 0.30 +0.05 [-0.01, +0.13]); only 0.55 and above lose a little (Recall
-0.04 [-0.09, -0.01]). Lowering the threshold from 0.50 helps the vector arm a lot and hybrid not
measurably, consistent with the full-text arm already supplying the candidates the vector arm
misses at 0.50.

**The cost side: out-of-scope leakage.** For the 5 out-of-scope queries, the chunks that would be
handed to the LLM (limit 8) and their highest cosine similarity:

| Threshold | vector-only: queries with chunks / chunks passed | hybrid: queries with chunks / chunks passed | max similarity |
|---|---|---|---|
| 0.20 | 3/5, 21 | 3/5, 22 | 0.63 |
| 0.25 | 3/5, 15 | 3/5, 21 | 0.63 |
| 0.30 | 2/5, 9 | 3/5, 16 | 0.63 |
| 0.35 | 1/5, 8 | 3/5, 15 | 0.63 |
| 0.40 | 1/5, 7 | 3/5, 15 | 0.63 |
| 0.50 (previous default) | 1/5, 5 | 3/5, 15 | 0.63 |
| 0.60 | 1/5, 1 | 3/5, 15 | 0.63 |

Two facts the Hit@10 sweep hides. First, in hybrid mode the threshold does not limit what reaches
the LLM: the full-text arm passes about 15 chunks for 3 of the 5 out-of-scope queries at every
threshold, because lexical matches are kept whatever their cosine similarity. Refusal then has to
come from the out-of-scope gate, not from the retrieval threshold. Second, no similarity cut
separates the out-of-scope queries from the in-scope ones: the best chunk's cosine similarity
(no threshold) is 0.13, 0.18, 0.26, 0.34 and 0.63 for the five out-of-scope queries (the 0.63 one
asks for the stock price of the company named in the corpus) and ranges from 0.34 to 0.72
(median 0.56) for the 34 in-scope queries; 11 of 34 in-scope queries are below 0.50. A gate at
0.50 on this score would refuse 4 of 5 out-of-scope queries and 11 of 34 answerable ones (32%); a
gate at 0.30 would refuse 3 of 5 and none of the 34. The 0.63 query is retrieved at any threshold up to
0.60.

**Recommended `SEARCH_SIMILARITY_THRESHOLD`: 0.30 (adopted; the default was 0.50).** Reasons, in order of
weight: (1) for the vector arm 0.50 is clearly too high (paired Hit@10 +0.32 [+0.18, +0.47] for
0.30); (2) 0.30 is the highest swept value at which every one of the 34 in-scope queries still has a
vector candidate (lowest best-chunk similarity: 0.34) and it loses little against 0.25 and 0.20
(Hit@10 -0.03 [-0.09, +0.00]) while passing 0.5 fewer chunks per in-scope query and 6 fewer
out-of-scope chunks (vector-only, 9 vs 15); (3) for hybrid, 0.30 is statistically
indistinguishable from 0.50 on quality, so it costs nothing there. It should be moved together with
the out-of-scope gate (`OUT_OF_SCOPE_THRESHOLD`, 0.50 and documented as "equal to the search
threshold"): at 0.50 that gate refuses 11 of the 34 answerable queries whatever the search
threshold is. **Caveat that limits all of this: the threshold was chosen on the same 34 queries it
is evaluated on, with no held-out set.** The direction (well below 0.50) is supported by a paired
interval far from 0; the exact value inside 0.25 to 0.35 is not (0.30 vs 0.35 on vector-only Hit@10
is +0.06 [+0.00, +0.15]), and the 0.04 margin between 0.30 and the lowest in-scope best-chunk
similarity is a sample minimum that new queries will probably undercut. Expect the true Hit@10 at
0.30 to be lower than the swept value; validate on queries written after this choice (and by a
second annotator) before trusting it.

**Reproduce.** `make eval-ablation` is the default (limit 8, 5 chunks per document). For the
3-chunk reference setting, run the same command line with `MAX_CHUNKS_PER_DOCUMENT=3` and another
`--output` (`make -n eval-ablation` prints it). The Makefile pins `RERANKER_ENABLED=false`; `--rerank`
of the standard mode and the reranker row of the ablation turn it on for that run, with the model
named by `RERANKER_MODEL`.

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
| `eval_*.json` | Timestamped evaluation snapshots, other than `eval_demo*.json` (git-ignored); the `eval_demo*.json` results of the demo benchmark are committed |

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
