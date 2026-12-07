"""Keyword-based evaluation metrics for RAG retrieval.

Measures keyword presence in retrieved content against expected keywords
from ground truth datasets (e.g., the expected_keywords column in golden datasets).

These metrics complement traditional IR metrics by measuring whether
semantically important terms appear in retrieved content.

Usage:
    from packages.core.evaluation.keyword_metrics import (
        KeywordMetrics,
        calculate_keyword_metrics,
    )

    metrics = calculate_keyword_metrics(
        content="OAuth authentication requires an API key and Bearer token",
        expected_keywords=["API key", "OAuth", "Bearer token", "authentication"],
    )
    print(f"Keyword Recall: {metrics.keyword_recall:.2f}")
    print(f"Keyword Precision: {metrics.keyword_precision:.2f}")
"""

import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Set

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class KeywordMetrics:
    """Keyword-based retrieval metrics.

    Attributes:
        keyword_recall: Fraction of expected keywords found in content (0-1)
        keyword_precision: Fraction of expected keywords that were relevant (always 1.0 by definition)
        keyword_hit_rate: Binary - did at least one expected keyword appear? (0 or 1)
        keywords_found: Set of expected keywords that were found
        keywords_missing: Set of expected keywords that were not found
        total_expected: Total number of expected keywords
    """

    keyword_recall: float
    keyword_precision: float
    keyword_hit_rate: float
    keywords_found: Set[str]
    keywords_missing: Set[str]
    total_expected: int

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "keyword_recall": round(self.keyword_recall, 3),
            "keyword_precision": round(self.keyword_precision, 3),
            "keyword_hit_rate": round(self.keyword_hit_rate, 3),
            "keywords_found": sorted(list(self.keywords_found)),
            "keywords_missing": sorted(list(self.keywords_missing)),
            "total_expected": self.total_expected,
        }

    def __str__(self) -> str:
        found_count = len(self.keywords_found)
        return (
            f"KeywordRecall={self.keyword_recall:.2f} "
            f"({found_count}/{self.total_expected}) "
            f"Hit={self.keyword_hit_rate:.0f}"
        )


def _normalize_text(text: str, case_sensitive: bool = False) -> str:
    """Normalize text for keyword matching.

    Args:
        text: Text to normalize
        case_sensitive: Whether to preserve case

    Returns:
        Normalized text
    """
    if not case_sensitive:
        text = text.lower()
    return text


def _keyword_in_content(
    keyword: str,
    content: str,
    case_sensitive: bool = False,
    word_boundary: bool = False,
) -> bool:
    """Check if a keyword appears in content.

    Args:
        keyword: Keyword to search for
        content: Content to search in
        case_sensitive: Whether matching is case-sensitive
        word_boundary: Whether to require word boundaries

    Returns:
        True if keyword found in content
    """
    normalized_keyword = _normalize_text(keyword, case_sensitive)
    normalized_content = _normalize_text(content, case_sensitive)

    if word_boundary:
        # Use word boundary regex for more precise matching
        # This prevents "API" from matching "RAPID"
        pattern = r"\b" + re.escape(normalized_keyword) + r"\b"
        return bool(re.search(pattern, normalized_content))
    else:
        # Simple substring matching
        return normalized_keyword in normalized_content


def calculate_keyword_metrics(
    content: str,
    expected_keywords: List[str],
    case_sensitive: bool = False,
    word_boundary: bool = True,
) -> KeywordMetrics:
    """Calculate keyword-based metrics for retrieved content.

    Args:
        content: Retrieved content (typically concatenated chunk text)
        expected_keywords: List of keywords expected to be present
        case_sensitive: Whether matching is case-sensitive (default: False)
        word_boundary: Whether to require word boundaries (default: True)

    Returns:
        KeywordMetrics with recall, precision, and hit rate

    Example:
        metrics = calculate_keyword_metrics(
            content="To authenticate, use an API key with Bearer token",
            expected_keywords=["API key", "OAuth", "Bearer token"],
        )
        # keyword_recall = 2/3 = 0.67 (found "API key" and "Bearer token")
        # keyword_hit_rate = 1.0 (at least one keyword found)
    """
    if not expected_keywords:
        logger.debug("No expected keywords provided")
        return KeywordMetrics(
            keyword_recall=1.0,  # Trivially satisfied
            keyword_precision=1.0,
            keyword_hit_rate=1.0,
            keywords_found=set(),
            keywords_missing=set(),
            total_expected=0,
        )

    if not content:
        logger.debug("Empty content provided")
        return KeywordMetrics(
            keyword_recall=0.0,
            keyword_precision=0.0,
            keyword_hit_rate=0.0,
            keywords_found=set(),
            keywords_missing=set(expected_keywords),
            total_expected=len(expected_keywords),
        )

    # Check each keyword
    found_keywords: Set[str] = set()
    missing_keywords: Set[str] = set()

    for keyword in expected_keywords:
        if _keyword_in_content(keyword, content, case_sensitive, word_boundary):
            found_keywords.add(keyword)
        else:
            missing_keywords.add(keyword)

    # Calculate metrics
    total = len(expected_keywords)
    found_count = len(found_keywords)

    keyword_recall = found_count / total if total > 0 else 1.0
    # Precision is always 1.0 for expected keywords (by definition, expected = relevant)
    keyword_precision = 1.0 if found_count > 0 else 0.0
    keyword_hit_rate = 1.0 if found_count > 0 else 0.0

    return KeywordMetrics(
        keyword_recall=keyword_recall,
        keyword_precision=keyword_precision,
        keyword_hit_rate=keyword_hit_rate,
        keywords_found=found_keywords,
        keywords_missing=missing_keywords,
        total_expected=total,
    )


def calculate_aggregate_keyword_metrics(
    individual_metrics: List[KeywordMetrics],
) -> KeywordMetrics:
    """Calculate aggregate keyword metrics across multiple queries.

    Args:
        individual_metrics: List of KeywordMetrics from individual queries

    Returns:
        Aggregated KeywordMetrics (averaged values)
    """
    if not individual_metrics:
        return KeywordMetrics(
            keyword_recall=0.0,
            keyword_precision=0.0,
            keyword_hit_rate=0.0,
            keywords_found=set(),
            keywords_missing=set(),
            total_expected=0,
        )

    n = len(individual_metrics)

    # Aggregate averages
    avg_recall = sum(m.keyword_recall for m in individual_metrics) / n
    avg_precision = sum(m.keyword_precision for m in individual_metrics) / n
    avg_hit_rate = sum(m.keyword_hit_rate for m in individual_metrics) / n

    # Aggregate sets (union across all queries)
    all_found = set()
    all_missing = set()
    total_expected = 0

    for m in individual_metrics:
        all_found.update(m.keywords_found)
        all_missing.update(m.keywords_missing)
        total_expected += m.total_expected

    return KeywordMetrics(
        keyword_recall=avg_recall,
        keyword_precision=avg_precision,
        keyword_hit_rate=avg_hit_rate,
        keywords_found=all_found,
        keywords_missing=all_missing,
        total_expected=total_expected,
    )


def parse_keywords_from_string(keywords_str: str) -> List[str]:
    """Parse keywords from string representation (e.g., from CSV).

    Handles formats like:
    - "['keyword1', 'keyword2']" (Python list repr)
    - "keyword1, keyword2" (comma-separated)
    - "keyword1|keyword2" (pipe-separated)

    Args:
        keywords_str: String representation of keywords

    Returns:
        List of parsed keywords
    """
    if not keywords_str or keywords_str.strip() in ("", "[]", "None", "null"):
        return []

    # Try to parse as Python literal (for CSV with list format)
    if keywords_str.startswith("["):
        try:
            import ast

            parsed = ast.literal_eval(keywords_str)
            if isinstance(parsed, list):
                return [str(k).strip() for k in parsed if k]
        except (ValueError, SyntaxError):
            pass

    # Fall back to comma-separated
    if "," in keywords_str:
        return [k.strip() for k in keywords_str.split(",") if k.strip()]

    # Try pipe-separated
    if "|" in keywords_str:
        return [k.strip() for k in keywords_str.split("|") if k.strip()]

    # Single keyword
    return [keywords_str.strip()] if keywords_str.strip() else []
