# Evaluation Data

Ground truth datasets and evaluation results for RAG quality measurement.

No dataset is shipped with the repository: create one for your own documents. A small
example built on the demo corpus (`data/examples/output/`, fictional "NeuralFlow AI"
documents) can be generated with:

```bash
python -m packages.core.evaluation.evaluator   # writes data/evaluation/sample_ground_truth.json
cp data/evaluation/sample_ground_truth.json data/evaluation/ground_truth.json
python scripts/annotate_ground_truth.py --status   # then replace placeholder IDs with real chunk IDs
```

## Files

| File | Description |
|------|-------------|
| `ground_truth.json` | Annotated queries with expected_doc_ids (you create it) |
| `baseline.json` | Baseline metrics for comparison (`run_evaluation.py --baseline`) |
| `sample_ground_truth.json` | Example generated from the demo corpus |
| `eval_*.json` | Timestamped evaluation snapshots (git-ignored) |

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
