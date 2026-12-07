"""Relevance decisions that combine cosine similarity and cross-encoder scores.

The two scores have different scales: cosine similarity of query and passage embeddings is
typically 0.3-0.7 for a relevant passage, while the cross-encoder (FlashRank) score is in [0, 1]
but nearly bimodal (about 0.001 or 0.999). A threshold written for one is never applied to the
other: each score is compared with its own threshold, and a passage or a search is rejected only
when every available score rejects it. A full-text-only hit has a low cosine similarity but may
still be judged relevant by the cross-encoder.
"""

HIGH_SIMILARITY = 0.75  # cosine
LOW_SIMILARITY = 0.55  # cosine


def is_out_of_scope(
    results: list[dict], *, threshold: float, min_similarity: float, reranked: bool
) -> bool:
    """True if no passage of the search looks relevant.

    reranked: the results carry a cross-encoder `rerank_score`. Then the search is out of scope
    only if the best rerank score is below `threshold` AND the best cosine similarity is below
    `min_similarity`. Without a reranker the best cosine similarity is compared with `threshold`.
    """
    max_sim = max((r.get("similarity") or 0 for r in results), default=0)
    if not reranked:
        return max_sim < threshold
    max_rerank = max((r.get("rerank_score") or 0 for r in results), default=0)
    return max_rerank < threshold and max_sim < min_similarity


def confidence_marker(
    similarity: float, rerank_score: float | None, rerank_threshold: float
) -> str:
    """Marker shown to the LLM next to a passage: HIGH, blank or LOW CONFIDENCE.

    LOW only when the cosine similarity is low and the cross-encoder (if any) does not vouch for
    the passage either.
    """
    if similarity >= HIGH_SIMILARITY:
        return " - HIGH"
    if similarity >= LOW_SIMILARITY or (
        rerank_score is not None and rerank_score >= rerank_threshold
    ):
        return ""
    return " - LOW CONFIDENCE"


def is_low_confidence_answer(sources: list[dict], rerank_threshold: float) -> bool:
    """True if the best cosine similarity is low and no cross-encoder score vouches for a source."""
    max_sim = max((s.get("similarity") or 0 for s in sources), default=0)
    best_rerank = max((s.get("rerank_score") or 0 for s in sources), default=0)
    return max_sim < LOW_SIMILARITY and best_rerank < rerank_threshold
