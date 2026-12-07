# RAG Evaluation Framework

Evaluation framework for RAG systems: retrieval metrics, generation metrics and unbiased
(LLM-as-judge) evaluation.

## Dataset

`data/evaluation/demo_ground_truth.json` (39 queries: single-fact, multi-hop, out-of-scope) covers the
demo corpus (`data/examples/output/`). `make demo-db && make eval-demo` ingests the corpus into a
disposable local Supabase and runs the IR and LLM-judge evaluations on it; setup, cost and teardown
are in `data/evaluation/README.md`. For your own documents, create your own ground truth (same file).

Read the caveats in `data/evaluation/README.md` before quoting its numbers: single annotator, n = 34,
a lenient LLM judge, and a full-text arm that matches nothing on the English demo corpus (the SQL
uses the `'french'` configuration), so the demo numbers measure essentially the vector arm. Out-of-scope
queries are skipped by the IR and judge metrics (the IR metrics would score an empty relevant set 1.0;
`--llm-judge` ignores `--include-out-of-scope`); refusal is measured at answer level, not here.

Ground truth may reference chunks by a stable key, `<source file name>#<sha1(content)[:10]>`
(`chunk_key()`), instead of a chunk UUID, since UUIDs change at every ingestion.
`resolve_chunk_keys(dataset, chunks)` swaps the keys for the current chunk IDs; `run_evaluation.py`
does it automatically.

> **Technical note**: since migration 006, the reranker uses `contextualized_content` instead of the
> raw `content`, so embeddings, full-text search and reranking all work on the same enriched text.
>
> **TOC filtering**: chunks with 5 or more internal markdown links (`](#section)`) are automatically
> flagged `is_toc=True` and excluded by default (`exclude_toc=True`, applied at 3 levels: SQL, Python,
> config).

## Architecture

```
packages/core/evaluation/
├── __init__.py              # Public exports
├── metrics.py               # IR metrics (Precision, Recall, MRR, NDCG, Hit Rate)
├── bootstrap.py             # Percentile bootstrap over queries, plain and paired (numpy only)
├── ablation.py              # Ablation, threshold sweep, out-of-scope leakage (--ablation)
├── generation_metrics.py    # RAGAS-style metrics (Faithfulness, Relevance, Completeness)
├── keyword_metrics.py       # Keyword metrics (Recall, Hit Rate)
├── llm_relevance.py         # LLM-as-judge scoring
├── unbiased_evaluator.py    # Unbiased evaluation
├── evaluator.py             # RAGEvaluator - orchestration
├── ground_truth.py          # Test dataset management
└── README.md                # This file

data/evaluation/
└── ground_truth.json        # Queries annotated with expected_doc_ids (you create it)

scripts/
├── run_evaluation.py        # CLI to run evaluations
└── annotate_ground_truth.py # Interactive annotation tool
```

## Quick Start

```bash
# Standard retrieval evaluation (biased IR metrics)
python scripts/run_evaluation.py --verbose

# Unbiased evaluation with LLM-as-judge (recommended)
python scripts/run_evaluation.py --llm-judge --max-queries 10

# Generation evaluation (RAGAS-style)
python scripts/run_evaluation.py --eval-responses --max-queries 10

# Multi-threshold experiment
python scripts/run_evaluation.py --experiment --thresholds "0.25,0.30,0.35"

# Ablation + threshold sweep + out-of-scope leakage, with bootstrap intervals (demo corpus)
make eval-ablation
```

## Ablation, threshold sweep and out-of-scope leakage

`make eval-ablation` (`run_evaluation.py --ablation`) answers three questions on the same queries
with no LLM call (query embeddings are computed once and reused; the reranker runs locally):

1. **Which retrieval arm matters?** Four configurations at the working threshold: vector-only,
   full-text-only, hybrid RRF and hybrid + reranker (FlashRank), through
   `hybrid_search(..., search_mode="vector" | "fts" | "hybrid")` (migration 007). A fifth row, random
   chunks, gives the chance level: with 41 chunks and 8 returned, a lot of Hit@10 comes for free.
   If the SQL function does not accept `search_mode` yet, the command stops with a `PENDING` message
   and does not fall back silently (`SupabaseRestClient.hybrid_search` itself falls back to vector
   search on any RPC error, which would make every row identical).
2. **What does the similarity threshold buy?** The sweep 0.20 to 0.60 (step 0.05) per configuration,
   with the paired difference against the working threshold. The full-text arm is not subject to
   the threshold (007), so full-text-only is run once.
3. **What does a low threshold cost?** For the out-of-scope queries (no relevant chunk exists), how
   many queries still get chunks, how many chunks are passed to the LLM and their highest cosine
   similarity, per threshold and per configuration. Also the best-chunk similarity of every query
   with no threshold, which shows where an out-of-scope gate can cut. Raw retrieval, before any
   reranking.

**Intervals.** Every mean (Hit@10, MRR, NDCG@10, Recall@10; Precision@10 is in the JSON) has a 95%
percentile bootstrap interval over queries: 10,000 resamples of the query indices, seeded (`bootstrap.py`,
numpy only). Differences are **paired**: the same resampled indices are applied to both
configurations, which removes the query-to-query variance they share. With n = 34 an unpaired
comparison is useless (intervals of plus or minus 0.15 overlap for almost any pair); a paired
interval that excludes 0 is the only statement of the form "A beats B" the data supports. The
by-type breakdown (`metadata.type`: single-fact n=22, multi-hop n=12) resamples within each type,
so its intervals are wider. The bootstrap interval of a proportion such as Hit@10 is not the Wilson
interval quoted elsewhere in the docs and can differ by a few hundredths, and a percentile
bootstrap is unreliable when a metric sits at 0 or 1 for almost every query (e.g. 33 of 34 hits
gives [0.91, 1.00]).

**What the numbers cannot support.** One annotator, one corpus of 5 documents, 34 queries; the
threshold and the configurations are compared on the same queries they were looked at on (no
held-out set), so the best row of a sweep is optimistic. The interval covers query sampling only,
not label noise, and not the non-determinism of query embeddings between runs. Multiple
comparisons are not corrected: 8 thresholds times 3 configurations are shown, read isolated
"significant" differences with that in mind.

**Cost.** Embeddings for 39 queries (under one cent), nothing else is paid. Runtime is dominated
by the local cross-encoder, about 1 to 3 seconds per query on CPU: roughly 5 to 10 minutes for the full
sweep, since the reranker runs at all 9 thresholds. Results are written to
`data/evaluation/eval_demo_ablation.json` (git-ignored) including the per-query values behind the
sweep, so any other paired comparison can be recomputed with `bootstrap.paired_bootstrap_ci`.

## The Circular Bias Problem

### Context

Annotating the ground truth with the retrieval system itself creates a circular bias:

```
Problem:
┌─────────────────────────────────────────────────────────────┐
│  RAG system  ──generates──►  expected_doc_ids               │
│       │                           │                         │
│       └──── is evaluated against ─┘                         │
│                                                             │
│  Result: MRR=0.985, Hit Rate=1.0                            │
│  → Measures CONSISTENCY, not actual quality                 │
└─────────────────────────────────────────────────────────────┘
```

**Symptoms of the bias**:
- MRR close to 1.0 (too good to be true)
- Hit Rate = 1.0 on every run
- Metrics that do not reflect the quality users perceive

### The Solution: LLM-as-Judge

Use an independent LLM to judge relevance:

```
Solution:
┌─────────────────────────────────────────────────────────────┐
│  RAG system  ──retrieves──►  chunks                         │
│                                 │                           │
│                    LLM judge (gpt-5.4-mini)                  │
│                                 │                           │
│                      score 0.0-1.0 per chunk                │
│                                 │                           │
│  IR metrics based on LLM relevance (threshold 0.5)          │
└─────────────────────────────────────────────────────────────┘
```

Biased and unbiased metrics can diverge in either direction. When the manual `expected_doc_ids`
are stricter than the LLM judgment, the biased scores are lower: the judge recognizes relevant
chunks the human annotation missed. Always compare both, and read keyword metrics (human-defined,
no LLM call) as a third signal.

## Metrics

### Tier 1: Retrieval Metrics (IR)

Measure the quality of document retrieval.

| Metric | Formula | Interpretation |
|--------|---------|----------------|
| **Precision@K** | `relevant ∩ retrieved[:K] / K` | Share of relevant results |
| **Recall@K** | `relevant ∩ retrieved[:K] / relevant` | Share of relevant docs found |
| **MRR** | `1 / rank_of_first_relevant` | Position of the first good result |
| **NDCG@K** | `DCG / IDCG` | Ranking quality |
| **Hit Rate@K** | `1 if a relevant doc is in the top K, else 0` | Binary success |

**Target values**:
- MRR > 0.7: good
- Hit Rate > 0.8: acceptable
- Precision@5 > 0.5: good

### Tier 2: Generation Metrics (RAGAS-style)

Measure the quality of generated answers with an LLM judge.

| Metric | What it measures | Target |
|--------|------------------|--------|
| **Faithfulness** | Answer grounded in the context (no hallucination) | > 0.8 |
| **Answer Relevance** | Answer addresses the question asked | > 0.8 |
| **Completeness** | Answer covers the key points of the context | > 0.7 |

### Tier 3: Keyword Metrics (Unbiased)

Metrics based on manually defined keywords.

| Metric | What it measures | Target |
|--------|------------------|--------|
| **Keyword Recall** | Fraction of expected keywords found | > 0.7 |
| **Keyword Hit Rate** | At least one expected keyword present? | > 0.9 |

**Advantages**:
- Defined by a human (unbiased)
- Fast to compute (no LLM call)
- Complementary to the IR metrics

### Tier 4: Unbiased Evaluation (LLM-as-Judge)

Uses an independent LLM to score the relevance of each chunk.

| Component | Description |
|-----------|-------------|
| **LLMRelevanceScorer** | Scores each chunk from 0.0 to 1.0 |
| **relevance_threshold** | Relevance cut-off (default: 0.5) |
| **UnbiasedRAGEvaluator** | Orchestration and biased vs unbiased comparison |

**Estimated cost**: about $0.05 for 10 queries with gpt-5.4-mini.

## Programmatic Usage

### Retrieval Evaluation (Biased)

```python
from packages.core.evaluation import RAGEvaluator, GroundTruthDataset

# Load the dataset
dataset = GroundTruthDataset.from_json("data/evaluation/ground_truth.json")

# Create the evaluator
evaluator = RAGEvaluator(db_client, embedder, default_k=10)

# Run the evaluation
report = await evaluator.evaluate_dataset(
    dataset=dataset,
    similarity_threshold=0.30,
    limit=30,
    k=10,
)

# Print the results
print(report.summary())
print(f"MRR: {report.aggregate_metrics.mrr:.3f}")
print(f"Hit Rate: {report.aggregate_metrics.hit_rate:.3f}")
```

### Unbiased Evaluation (Recommended)

```python
from packages.core.evaluation import (
    UnbiasedRAGEvaluator,
    LLMRelevanceScorer,
    GroundTruthDataset,
)

# Load the dataset
dataset = GroundTruthDataset.from_json("data/evaluation/ground_truth.json")

# Create the LLM scorer
scorer = LLMRelevanceScorer(
    model="gpt-5.4-mini",
    relevance_threshold=0.5,
    include_reasoning=False,  # Faster without explanations
)

# Create the unbiased evaluator
evaluator = UnbiasedRAGEvaluator(
    db_client=db_client,
    embedder=embedder,
    scorer=scorer,
    default_k=10,
)

# Run the evaluation
report = await evaluator.evaluate_dataset(
    dataset=dataset,
    include_biased=True,  # Include biased metrics for comparison
)

# Compare biased vs unbiased
print(f"Biased MRR: {report.biased_aggregate.mrr:.3f}")
print(f"Unbiased MRR: {report.unbiased_aggregate.mrr:.3f}")
print(f"Bias difference: {report.biased_aggregate.mrr - report.unbiased_aggregate.mrr:+.3f}")

# Inspect relevance scores per chunk
for result in report.query_results[:3]:
    print(f"\nQuery: {result.query}")
    for score in result.chunk_scores[:5]:
        print(f"  {score.chunk_id}: {score.score:.2f} ({'relevant' if score.is_relevant else 'not relevant'})")
```

### Generation Evaluation

```python
from packages.core.evaluation import GenerationEvaluator

# Create the evaluator (gpt-5.4-mini by default)
gen_evaluator = GenerationEvaluator(model="gpt-5.4-mini")

# Evaluate an answer
metrics = await gen_evaluator.evaluate(
    question="When was NeuralFlow AI founded?",
    answer="NeuralFlow AI was founded in January 2023...",
    context="NeuralFlow AI is an AI automation agency founded in 2023..."
)

print(f"Faithfulness: {metrics.faithfulness:.2f}")
print(f"Relevance: {metrics.answer_relevance:.2f}")
print(f"Completeness: {metrics.completeness:.2f}")
print(f"Average: {metrics.average:.2f}")
```

### Keyword Metrics

```python
from packages.core.evaluation.keyword_metrics import (
    KeywordMetrics,
    calculate_keyword_metrics,
)

# Compute keyword metrics
metrics = calculate_keyword_metrics(
    content="OAuth authentication requires an API key and Bearer token",
    expected_keywords=["API key", "OAuth", "Bearer token", "authentication"],
)

print(f"Keyword Recall: {metrics.keyword_recall:.2f}")  # 4/4 = 1.0
print(f"Keyword Hit Rate: {metrics.keyword_hit_rate:.2f}")  # 1.0
print(f"Keywords found: {metrics.keywords_found}")
print(f"Keywords missing: {metrics.keywords_missing}")
```

### Batch Evaluation

```python
evaluations = [
    ("Question 1?", "Answer 1", "Context 1"),
    ("Question 2?", "Answer 2", "Context 2"),
]

results = await gen_evaluator.evaluate_batch(evaluations)
for metrics in results:
    print(metrics)
```

## Ground Truth Management

### Dataset Format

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
      "difficulty": "easy",
      "notes": "Frequently asked question"
    }
  ]
}
```

### Annotating the Ground Truth

```bash
# Check the status
python scripts/annotate_ground_truth.py --status

# Interactive annotation
python scripts/annotate_ground_truth.py

# Auto-annotation (bootstrap) - beware of the circular bias!
python scripts/annotate_ground_truth.py --auto --threshold 0.5
```

### Intent Types

| Intent | Description | Example |
|--------|-------------|---------|
| `definition` | "What is X?" | "When was the company founded?" |
| `procedure` | "How do I do X?" | "How does JWT authentication work?" |
| `comparison` | "What is the difference between X and Y?" | "What is the difference between Q3 and Q4?" |
| `deadline` | Questions about deadlines | "Which launch date was chosen?" |
| `contact` | Contact information | "Who wrote the meeting notes?" |
| `out_of_scope` | Subtle edge cases (robustness) | See below |

### Out-of-Scope: Subtle Edge Cases

`out_of_scope` queries test the RAG's ability to **recognize its limits**:

| Query | Why it is subtle |
|-------|------------------|
| "How do I configure a Kubernetes ingress?" | Technical topic close to the corpus but absent from it |
| "What was the company's revenue in 2019?" | Worded like the real questions, but the period is not covered |
| "Who is the CEO of NeuralFlow AI?" | Entity from the corpus, information absent |

> **Best practice**: trivial edge cases (weather, restaurants) are too easy to filter out.
> Subtle edge cases really test domain understanding.

## CLI Reference

```bash
python scripts/run_evaluation.py [OPTIONS]

Main options:
  --dataset PATH          Path to ground_truth.json
  --threshold FLOAT       Similarity threshold (default: from settings)
  --limit INT             Max results per query (default: from settings)
  --k INT                 K for the @K metrics (default: 10)

Unbiased evaluation (LLM-as-judge):
  --llm-judge             Enable unbiased evaluation with LLM-as-judge
  --relevance-threshold   LLM relevance threshold (default: 0.5)

Experimentation:
  --experiment            Test several thresholds
  --thresholds STR        Threshold list, e.g. "0.25,0.30,0.35"
  --ablation              Vector / full-text / hybrid / + reranker, threshold sweep 0.20-0.60,
                          out-of-scope leakage, bootstrap CIs (uses --threshold, --limit, --k)

Generation evaluation:
  --eval-responses        Enable generation evaluation (RAGAS-style)
  --max-queries INT       Query limit for --eval-responses (default: 10)
  --eval-model STR        Model used for the evaluation (default: gpt-5.4-mini)

Output:
  --output PATH           Save the results as JSON
  --baseline              Save as the comparison baseline
  --verbose               Show per-query details

Filters:
  --intent STR            Filter by intent (can be repeated)
  --include-out-of-scope  Include out-of-scope queries
```

## Recommended Workflow

### 1. Establish an Unbiased Baseline

```bash
# Full evaluation with LLM-as-judge (recommended)
python scripts/run_evaluation.py --llm-judge --verbose --baseline
```

### 2. Compare Biased vs Unbiased

```bash
# See the bias difference
python scripts/run_evaluation.py --llm-judge --verbose
```

### 3. After Changes

```bash
# Compare to the baseline
python scripts/run_evaluation.py --verbose

# Output:
# === Comparison to Baseline ===
# Metric       Baseline   Current    Change
# MRR          0.650      0.720      +0.070 ↑
```

### 4. Threshold Tuning

```bash
python scripts/run_evaluation.py --experiment --thresholds "0.20,0.25,0.30,0.35,0.40"
```

### 5. Full Evaluation (Retrieval + Generation)

```bash
# Retrieval with LLM-judge
python scripts/run_evaluation.py --llm-judge --verbose --output retrieval_results.json

# Generation
python scripts/run_evaluation.py --eval-responses --max-queries 20 --output generation_results.json
```

## Cost and Performance

### LLM Cost Estimate

| Model | Cost per 10 queries | Cost per 100 queries |
|-------|---------------------|----------------------|
| gpt-5.4-mini | ~$0.05 | ~$0.55 |
| gpt-4o | ~$0.50 | ~$5.00 |

*Based on 10 chunks scored per query, ~800 tokens per call. Estimates only; check current pricing.*

### Optimizations

- The scorer caches results to avoid re-scoring the same query+chunk pairs
- `include_reasoning=False` reduces response tokens
- Lowering `k` reduces the number of chunks scored per query

## Tests

```bash
# All evaluation tests
python -m pytest tests/unit/packages/core/evaluation/ -v

# Keyword metrics tests
python -m pytest tests/unit/packages/core/evaluation/test_keyword_metrics.py -v

# LLM relevance tests
python -m pytest tests/unit/packages/core/evaluation/test_llm_relevance.py -v

# Unbiased evaluator tests
python -m pytest tests/unit/packages/core/evaluation/test_unbiased_evaluator.py -v

# Bootstrap and ablation tests
python -m pytest tests/unit/packages/core/evaluation/test_bootstrap.py tests/unit/packages/core/evaluation/test_ablation.py -v
```

## References

- [RAGAS](https://docs.ragas.io/) - RAG evaluation framework
- [IR Metrics](https://en.wikipedia.org/wiki/Evaluation_measures_(information_retrieval)) - Standard IR metrics
- [Judging LLM-as-a-Judge](https://arxiv.org/abs/2306.05685) - Meta-evaluation of LLM judges
