"""Retrieval ablation, similarity-threshold sweep and out-of-scope leakage (no LLM calls).

Every number is a per-query value averaged over the same in-scope queries, with a percentile
bootstrap interval over queries (`bootstrap.py`) and a paired interval for the difference against
a reference run on the same queries. Embeddings are computed once per query and reused.
"""

import inspect
import json
import sys
from collections.abc import Awaitable, Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from packages.config import settings
from packages.core.evaluation.bootstrap import N_RESAMPLES, SEED, bootstrap_ci, paired_bootstrap_ci
from packages.core.evaluation.ground_truth import (
    GroundTruthDataset,
    QueryGroundTruth,
    QueryIntent,
)
from packages.core.evaluation.metrics import calculate_all_metrics
from packages.core.reranker import RerankerConfig, rerank_results

METRICS = ("hit_rate", "mrr", "ndcg", "recall", "precision")
SHOWN = ("hit_rate", "mrr", "ndcg", "recall")  # printed; precision is in the JSON
SWEEP = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
# (name, search_mode, rerank). The first row is the baseline of every paired difference.
CONFIGS = [
    ("vector-only", "vector", False),
    ("full-text-only", "fts", False),
    ("hybrid RRF", "hybrid", False),
    ("hybrid + reranker", "hybrid", True),
]

CONFIG_NAMES = [c[0] for c in CONFIGS]


class CachedEmbedder:
    """Embed each query once, whatever the number of configurations and thresholds."""

    def __init__(self, embedder: Any) -> None:
        self._embedder, self._cache = embedder, {}

    async def embed_query(self, query: str) -> list[float]:
        if query not in self._cache:
            self._cache[query] = await self._embedder.embed_query(query)
        return self._cache[query]


async def search_mode_unsupported(db: Any) -> str | None:
    """None if the client and the SQL function both accept `search_mode`, else the reason."""
    if "search_mode" not in inspect.signature(db.hybrid_search).parameters:
        return "SupabaseRestClient.hybrid_search has no search_mode parameter yet"
    try:  # the client swallows RPC errors (falls back to vector), so probe the RPC directly
        db.client.rpc(
            "hybrid_search",
            {
                "query_text": "probe",
                "query_embedding": "[" + ",".join(["1"] + ["0"] * 1535) + "]",
                "match_count": 1,
                "search_mode": "vector",
            },
        ).execute()
    except Exception as e:
        return f"the hybrid_search SQL function does not accept search_mode yet ({str(e)[:80]})"
    return None


def summarize(arrays: dict[str, Any], ref: dict[str, Any] | None = None) -> dict:
    """{metric: {mean, ci, [diff, diff_ci]}}; diff is paired against `ref` (same queries)."""
    out = {}
    for m, v in arrays.items():
        mean, lo, hi = bootstrap_ci(v)
        out[m] = {"mean": mean, "ci": [lo, hi]}
        if ref is not None:
            d, dlo, dhi = paired_bootstrap_ci(v, ref[m])
            out[m].update(diff=d, diff_ci=[dlo, dhi])
    return out


def by_type(arrays: dict, ref: dict | None, types: np.ndarray) -> dict:
    """Same summary per metadata.type, each with its n (own resamples: same seed, same n)."""
    res = {}
    for t in sorted(set(types)):
        mask = types == t
        sub = {m: np.asarray(v)[mask] for m, v in arrays.items()}
        sub_ref = {m: np.asarray(v)[mask] for m, v in ref.items()} if ref else None
        res[t] = {"n": int(mask.sum()), **summarize(sub, sub_ref)}
    return res


def leakage(oos: list[dict]) -> dict:
    """Cost side for out-of-scope queries: chunks that would reach the LLM, and their max similarity."""
    sims = [o["max_similarity"] for o in oos if o["n_chunks"]]
    return {
        "n_queries": len(oos),
        "queries_with_chunks": sum(1 for o in oos if o["n_chunks"]),
        "total_chunks": sum(o["n_chunks"] for o in oos),
        "max_similarity": max(sims) if sims else None,
    }


async def _search(
    db: Any,
    emb: CachedEmbedder,
    query: str,
    threshold: float,
    limit: int,
    mode: str,
    max_per_doc: int | None,
    cache: dict,
) -> list[dict]:
    key = (query, threshold, mode)
    if key not in cache:
        cache[key] = await db.hybrid_search(
            query_text=query,
            query_embedding=await emb.embed_query(query),
            limit=limit,
            similarity_threshold=threshold,
            max_per_doc=max_per_doc,
            search_mode=mode,
        )
    return cache[key]


def _scores(retrieved: list[str], q: QueryGroundTruth, k: int) -> tuple[float, ...]:
    m = calculate_all_metrics(retrieved, q.expected_doc_ids, k)
    return m.hit_rate, m.mrr, m.ndcg_at_k, m.recall_at_k, m.precision_at_k


def random_baseline(
    ids: list[str], scope: list[QueryGroundTruth], limit: int, k: int, draws: int = 200
) -> dict:
    """Chance level: expected metrics when `limit` chunks are drawn at random from the corpus.

    The demo corpus has 41 chunks and 8 are returned, so a lot of Hit@10 comes for free: read every
    row against this one. Ignores the per-document cap (it only makes chance slightly lower).
    """
    rng = np.random.default_rng(SEED)
    out = {m: [] for m in METRICS}
    for q in scope:
        sims = [_scores(list(rng.choice(ids, limit, replace=False)), q, k) for _ in range(draws)]
        for m, v in zip(METRICS, np.mean(sims, axis=0)):
            out[m].append(v)
    return {m: np.array(v) for m, v in out.items()}


async def _run(
    search: Callable[[str, float, str], Awaitable[list[dict]]],
    scope: list[QueryGroundTruth],
    oos: list[QueryGroundTruth],
    *,
    threshold: float,
    k: int,
    mode: str,
    rerank: bool,
    rcfg: RerankerConfig,
) -> dict:
    """Per-query metric arrays for the in-scope queries and leakage rows for the out-of-scope ones."""
    arrays: dict[str, list[float]] = {m: [] for m in METRICS}
    n_chunks = []
    for q in scope:
        rows = await search(q.query, threshold, mode)
        if rerank:
            rows = await rerank_results(q.query, rows, rcfg)
        n_chunks.append(len(rows))
        for name, val in zip(METRICS, _scores([str(r["chunk_id"]) for r in rows], q, k)):
            arrays[name].append(val)
    oos_rows = []
    for q in oos:
        rows = await search(q.query, threshold, mode)
        sims = [float(r.get("similarity") or 0) for r in rows]
        oos_rows.append(
            {"query": q.query, "n_chunks": len(rows), "max_similarity": max(sims) if sims else None}
        )
    return {
        "arrays": {m: np.array(v) for m, v in arrays.items()},
        "mean_chunks": float(np.mean(n_chunks)),
        "oos": oos_rows,
    }


def _f(s: dict) -> str:
    return f"{s['mean']:.2f} [{s['ci'][0]:.2f}, {s['ci'][1]:.2f}]"


def _d(s: dict) -> str:
    return f"{s['diff']:+.2f} [{s['diff_ci'][0]:+.2f}, {s['diff_ci'][1]:+.2f}]"


def _label(m: str, k: int) -> str:
    return {"hit_rate": f"Hit@{k}", "mrr": "MRR", "ndcg": f"NDCG@{k}", "recall": f"Recall@{k}"}[m]


def _table(title: str, rows: list[tuple[str, dict]], k: int, diff: bool = False) -> None:
    print(f"\n{title}")
    print("| " + " | ".join(["Row"] + [_label(m, k) for m in SHOWN]) + " |")
    print("|" + "---|" * (len(SHOWN) + 1))
    for name, s in rows:
        fn = _d if diff else _f
        cells = [fn(s[m]) if (not diff or "diff" in s[m]) else "-" for m in SHOWN]
        print("| " + " | ".join([name] + cells) + " |")


async def run_ablation(
    db: Any,
    embedder: Any,
    dataset: GroundTruthDataset,
    *,
    threshold: float,
    limit: int,
    k: int,
    max_per_doc: int | None = None,
    reranker_config: RerankerConfig | None = None,
    output: str | None = None,
) -> dict:
    """Run the ablation, the threshold sweep and the leakage analysis; print and optionally save."""
    reason = await search_mode_unsupported(db)
    if reason:
        print(f"\nPENDING: the ablation needs per-arm search ({reason}).")
        print("Apply sql/migrations/007_hybrid_search_fts_modes.sql, then re-run.")
        return {"pending": reason}

    emb = CachedEmbedder(embedder)
    scope = dataset.exclude_out_of_scope().queries
    oos = [q for q in dataset if q.intent == QueryIntent.OUT_OF_SCOPE]
    types = np.array([q.metadata.get("type", "unknown") for q in scope])
    rcfg = reranker_config or RerankerConfig(enabled=True, top_k=k, threshold=0.0)
    max_per_doc = max_per_doc or settings.search.max_chunks_per_document
    cache: dict = {}

    async def search(query: str, t: float, mode: str) -> list[dict]:
        return await _search(db, emb, query, t, limit, mode, max_per_doc, cache)

    thresholds = sorted(set(SWEEP) | {threshold})
    runs: dict[str, dict[float, dict]] = {}
    for name, mode, rerank in CONFIGS:
        # the full-text arm ignores the similarity threshold (007), so one run covers the sweep
        for t in thresholds if mode != "fts" else [threshold]:
            runs.setdefault(name, {})[t] = await _run(
                search, scope, oos, threshold=t, k=k, mode=mode, rerank=rerank, rcfg=rcfg
            )
    names = list(CONFIG_NAMES)
    kinds = ", ".join(f"{t}: {(types == t).sum()}" for t in sorted(set(types)))
    print(
        f"\nn = {len(scope)} in-scope queries ({kinds}), {len(oos)} out-of-scope; threshold "
        f"{threshold}, limit {limit}, k {k}, max {max_per_doc} chunks/doc; 95% percentile "
        f"bootstrap over queries ({N_RESAMPLES} resamples, seed {SEED})."
    )

    # 1. Ablation at the working threshold, paired against the first configuration
    rows_ = db.client.table("chunks").select("id").execute().data  # one page: demo-sized corpus
    chance = "random chunks (chance level)"
    arrays = {n: runs[n][threshold]["arrays"] for n in names}
    arrays[chance] = random_baseline([r["id"] for r in rows_], scope, limit, k)
    base = arrays[names[0]]
    ablation = {}
    for name, arr in arrays.items():
        ref = None if name == names[0] else base
        ablation[name] = {**summarize(arr, ref), "by_type": by_type(arr, ref, types)}
    # the reranker's own effect: same retrieval, with and without it
    rr = "hybrid + reranker"
    rr_vs_hybrid = summarize(runs[rr][threshold]["arrays"], runs["hybrid RRF"][threshold]["arrays"])
    _table(
        f"Ablation at threshold {threshold} (mean [95% CI])",
        [(n, ablation[n]) for n in ablation],
        k,
    )
    _table(
        f"Paired difference vs {names[0]} (mean [95% CI])",
        [(n, ablation[n]) for n in list(arrays)[1:]],
        k,
        diff=True,
    )
    _table(
        "Paired difference, hybrid + reranker vs hybrid RRF (mean [95% CI])",
        [(rr, rr_vs_hybrid)],
        k,
        diff=True,
    )
    for name in arrays:
        _table(
            f"By type, {name} (mean [95% CI])",
            [(f"{t} (n={s['n']})", s) for t, s in ablation[name]["by_type"].items()],
            k,
        )

    # 2. Threshold sweep per configuration, paired against the same configuration at `threshold`
    sweep: dict[str, dict] = {}
    for name in [n for n in names if len(runs[n]) > 1]:
        ref_arr = runs[name][threshold]["arrays"]
        sweep[name] = {}
        for t in thresholds:
            r = runs[name][t]
            ref = None if t == threshold else ref_arr
            sweep[name][f"{t:.2f}"] = {
                **summarize(r["arrays"], ref),
                "mean_chunks": r["mean_chunks"],
                "per_query": {m: [round(float(x), 4) for x in v] for m, v in r["arrays"].items()},
            }
        rows = [
            (f"{t} (chunks/query {sweep[name][t]['mean_chunks']:.1f})", sweep[name][t])
            for t in sweep[name]
        ]
        _table(f"Threshold sweep, {name} (mean [95% CI])", rows, k)
        _table(
            f"Threshold sweep, {name}: paired difference vs threshold {threshold}",
            [(t, s) for t, s in sweep[name].items() if t != f"{threshold:.2f}"],
            k,
            diff=True,
        )

    # 3. Out-of-scope leakage: raw retrieval, before any reranking (full-text arm: no sweep)
    leak = {
        name: {f"{t:.2f}": leakage(r["oos"]) for t, r in runs[name].items()}
        for name in names
        if name != rr
    }
    for name, by_t in leak.items():
        print(f"\nOut-of-scope leakage, {name} ({len(oos)} queries, limit {limit})")
        print("| Threshold | OOS queries with chunks | OOS chunks passed | Max similarity |")
        print("|---|---|---|---|")
        for t, lk in by_t.items():
            ms = "-" if lk["max_similarity"] is None else f"{lk['max_similarity']:.2f}"
            print(
                f"| {t} | {lk['queries_with_chunks']}/{lk['n_queries']} | {lk['total_chunks']} | {ms} |"
            )

    top1 = {}  # similarity of the best chunk with no threshold: where an out-of-scope gate can cut
    for q in dataset:
        rows = await search(q.query, 0.0, "vector")
        top1[q.query] = max((float(r.get("similarity") or 0) for r in rows), default=None)
    in_top1 = np.array([top1[q.query] for q in scope], dtype=float)
    oos_top1 = sorted(top1[q.query] for q in oos)
    print(
        "\nBest-chunk cosine similarity per query, no threshold: out-of-scope "
        + ", ".join(f"{s:.2f}" for s in oos_top1)
        + f"; in-scope min {in_top1.min():.2f}, median {np.median(in_top1):.2f}, "
        f"max {in_top1.max():.2f}; in-scope below {threshold:.2f}: {(in_top1 < threshold).sum()}/{len(in_top1)}"
    )

    result = {
        "dataset": dataset.name,
        "n_in_scope": len(scope),
        "n_by_type": {t: int((types == t).sum()) for t in sorted(set(types))},
        "n_out_of_scope": len(oos),
        "date": datetime.now().isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
        "parameters": {
            "embedding_model": settings.embedding.model,
            "reranker_model": rcfg.model or settings.search.reranker_model or "backend default",
            "threshold": threshold,
            "limit": limit,
            "k": k,
            "max_per_doc": max_per_doc,
            "fts_language": settings.search.fts_language,
            "reranker": settings.search.reranker_type,
            "n_resamples": N_RESAMPLES,
            "seed": SEED,
        },
        "ablation": ablation,
        "reranker_vs_hybrid_paired": rr_vs_hybrid,
        "threshold_sweep": sweep,
        "out_of_scope_leakage": leak,
        "out_of_scope_per_query": {
            name: {f"{t:.2f}": r["oos"] for t, r in runs[name].items()} for name in names
        },
        "best_chunk_similarity_no_threshold": top1,
    }
    if output:
        Path(output).write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
        print(f"\nResults saved to {output}")
    return result
