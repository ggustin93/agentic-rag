"""Unit tests for the pure parts of the ablation (summaries, per-type split, leakage, probe)."""

import numpy as np

from packages.core.evaluation.ablation import (
    CachedEmbedder,
    by_type,
    leakage,
    random_baseline,
    search_mode_unsupported,
    summarize,
)

ARR = {"hit_rate": np.array([1.0, 0.0, 1.0, 1.0]), "mrr": np.array([1.0, 0.0, 0.5, 0.25])}


def test_summarize_without_reference_has_no_diff():
    s = summarize(ARR)
    assert s["hit_rate"]["mean"] == 0.75 and "diff" not in s["hit_rate"]
    assert s["hit_rate"]["ci"][0] <= 0.75 <= s["hit_rate"]["ci"][1]


def test_summarize_against_itself_is_exactly_zero():
    d = summarize(ARR, ARR)["mrr"]
    assert d["diff"] == 0.0 and d["diff_ci"] == [0.0, 0.0]


def test_by_type_reports_n_and_splits_queries():
    res = by_type(ARR, None, np.array(["a", "a", "b", "b"]))
    assert res["a"]["n"] == 2 and res["a"]["hit_rate"]["mean"] == 0.5
    assert res["b"]["n"] == 2 and res["b"]["hit_rate"]["mean"] == 1.0


def test_leakage_counts_chunks_and_max_similarity():
    oos = [
        {"n_chunks": 0, "max_similarity": None},
        {"n_chunks": 3, "max_similarity": 0.41},
        {"n_chunks": 2, "max_similarity": 0.55},
    ]
    assert leakage(oos) == {
        "n_queries": 3,
        "queries_with_chunks": 2,
        "total_chunks": 5,
        "max_similarity": 0.55,
    }
    assert leakage([{"n_chunks": 0, "max_similarity": None}])["max_similarity"] is None


async def test_cached_embedder_embeds_each_query_once():
    calls = []

    class E:
        async def embed_query(self, q):
            calls.append(q)
            return [0.0]

    emb = CachedEmbedder(E())
    await emb.embed_query("x")
    await emb.embed_query("x")
    assert calls == ["x"]


async def test_probe_reports_missing_client_parameter():
    class Old:
        async def hybrid_search(self, query_text, query_embedding, limit):
            return []

    assert "no search_mode" in await search_mode_unsupported(Old())


def test_random_baseline_is_chance_level_and_seeded():
    class Q:
        expected_doc_ids = {"a"}

    ids = [str(i) for i in range(10)] + ["a"]  # 11 chunks, 1 relevant, 5 drawn
    r = random_baseline(ids, [Q()], limit=5, k=10)
    assert 0.35 < r["hit_rate"][0] < 0.55  # exact expectation is 5/11 = 0.45
    assert r["recall"][0] == r["hit_rate"][0]  # one relevant chunk
    assert (random_baseline(ids, [Q()], 5, 10)["mrr"] == r["mrr"]).all()
    assert random_baseline(ids, [Q()], limit=11, k=11)["hit_rate"][0] == 1.0  # everything drawn
