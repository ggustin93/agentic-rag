"""Cosine similarity and cross-encoder scores are never compared with each other's thresholds."""

import pytest

from packages.core.confidence import (
    confidence_marker,
    is_low_confidence_answer,
    is_out_of_scope,
)


def _rows(*pairs: tuple[float, float | None]) -> list[dict]:
    return [{"similarity": s, "rerank_score": r} for s, r in pairs]


def test_without_reranker_the_best_cosine_is_compared_with_the_threshold():
    rows = _rows((0.44, None), (0.2, None))
    assert is_out_of_scope(rows, threshold=0.45, min_similarity=0.3, reranked=False)
    assert not is_out_of_scope(rows, threshold=0.44, min_similarity=0.3, reranked=False)


def test_with_reranker_a_single_vouching_score_is_enough():
    # best rerank passes (another row), best cosine fails
    assert not is_out_of_scope(
        _rows((0.1, 0.9), (0.2, 0.0)), threshold=0.5, min_similarity=0.3, reranked=True
    )
    # best cosine passes, best rerank fails
    assert not is_out_of_scope(_rows((0.6, 0.01)), threshold=0.5, min_similarity=0.3, reranked=True)
    assert is_out_of_scope(_rows((0.2, 0.01)), threshold=0.5, min_similarity=0.3, reranked=True)


@pytest.mark.parametrize(
    ("similarity", "rerank_score", "marker"),
    [
        (0.8, 0.0, " - HIGH"),
        (0.6, None, ""),
        (0.4, None, " - LOW CONFIDENCE"),
        (0.4, 0.2, " - LOW CONFIDENCE"),
        (0.4, 0.95, ""),  # a full-text hit vouched for by the cross-encoder
    ],
)
def test_confidence_marker(similarity, rerank_score, marker):
    assert confidence_marker(similarity, rerank_score, 0.5) == marker


def test_low_confidence_answer_needs_every_source_to_be_weak():
    assert is_low_confidence_answer([{"similarity": 0.4}, {"similarity": 0.5}], 0.5)
    assert not is_low_confidence_answer([{"similarity": 0.4, "rerank_score": 0.9}], 0.5)
    assert not is_low_confidence_answer([{"similarity": 0.6}], 0.5)


def test_out_of_scope_tolerates_null_similarity():
    # a full-text-only hit on a chunk without embedding has similarity NULL
    assert is_out_of_scope(
        [{"similarity": None}], threshold=0.3, min_similarity=0.2, reranked=False
    )
