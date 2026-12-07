"""Unit tests for keyword evaluation metrics."""

from packages.core.evaluation.keyword_metrics import (
    KeywordMetrics,
    calculate_aggregate_keyword_metrics,
    calculate_keyword_metrics,
    parse_keywords_from_string,
)


class TestKeywordMetrics:
    """Tests for KeywordMetrics dataclass."""

    def test_to_dict(self):
        """Test dictionary conversion."""
        metrics = KeywordMetrics(
            keyword_recall=0.667,
            keyword_precision=1.0,
            keyword_hit_rate=1.0,
            keywords_found={"API key", "OAuth"},
            keywords_missing={"JWT"},
            total_expected=3,
        )

        result = metrics.to_dict()

        assert result["keyword_recall"] == 0.667
        assert result["keyword_precision"] == 1.0
        assert result["keyword_hit_rate"] == 1.0
        assert set(result["keywords_found"]) == {"API key", "OAuth"}
        assert result["keywords_missing"] == ["JWT"]
        assert result["total_expected"] == 3

    def test_str_representation(self):
        """Test string representation."""
        metrics = KeywordMetrics(
            keyword_recall=0.75,
            keyword_precision=1.0,
            keyword_hit_rate=1.0,
            keywords_found={"a", "b", "c"},
            keywords_missing={"d"},
            total_expected=4,
        )

        str_repr = str(metrics)

        assert "0.75" in str_repr
        assert "3/4" in str_repr


class TestCalculateKeywordMetrics:
    """Tests for calculate_keyword_metrics function."""

    def test_all_keywords_found(self):
        """Test when all expected keywords are found."""
        content = "To authenticate, use an API key with Bearer token via OAuth"
        expected = ["API key", "Bearer token", "OAuth"]

        metrics = calculate_keyword_metrics(content, expected)

        assert metrics.keyword_recall == 1.0
        assert metrics.keyword_hit_rate == 1.0
        assert len(metrics.keywords_found) == 3
        assert len(metrics.keywords_missing) == 0

    def test_some_keywords_found(self):
        """Test when some keywords are found."""
        content = "Use an API key for authentication"
        expected = ["API key", "OAuth", "Bearer token", "JWT"]

        metrics = calculate_keyword_metrics(content, expected)

        assert metrics.keyword_recall == 0.25  # 1 out of 4
        assert metrics.keyword_hit_rate == 1.0
        assert metrics.keywords_found == {"API key"}
        assert metrics.keywords_missing == {"OAuth", "Bearer token", "JWT"}

    def test_no_keywords_found(self):
        """Test when no keywords are found."""
        content = "This is unrelated content about weather"
        expected = ["API key", "OAuth"]

        metrics = calculate_keyword_metrics(content, expected)

        assert metrics.keyword_recall == 0.0
        assert metrics.keyword_hit_rate == 0.0
        assert len(metrics.keywords_found) == 0
        assert len(metrics.keywords_missing) == 2

    def test_empty_content(self):
        """Test with empty content."""
        metrics = calculate_keyword_metrics("", ["API key", "OAuth"])

        assert metrics.keyword_recall == 0.0
        assert metrics.keyword_hit_rate == 0.0

    def test_empty_keywords(self):
        """Test with no expected keywords."""
        metrics = calculate_keyword_metrics("Some content", [])

        assert metrics.keyword_recall == 1.0  # Trivially satisfied
        assert metrics.keyword_hit_rate == 1.0
        assert metrics.total_expected == 0

    def test_case_insensitive_default(self):
        """Test that matching is case-insensitive by default."""
        content = "Use an api key for authentication"
        expected = ["API Key"]

        metrics = calculate_keyword_metrics(content, expected)

        assert metrics.keyword_recall == 1.0
        assert "API Key" in metrics.keywords_found

    def test_case_sensitive_option(self):
        """Test case-sensitive matching."""
        content = "Use an api key for authentication"
        expected = ["API Key"]

        metrics = calculate_keyword_metrics(content, expected, case_sensitive=True)

        assert metrics.keyword_recall == 0.0
        assert "API Key" in metrics.keywords_missing

    def test_word_boundary_matching(self):
        """Test that word boundary matching prevents partial matches."""
        content = "RAPID processing and APIKEY generation"
        expected = ["API"]

        # With word boundary (default)
        metrics = calculate_keyword_metrics(content, expected, word_boundary=True)
        assert metrics.keyword_recall == 0.0  # "API" shouldn't match "RAPID" or "APIKEY"

        # Without word boundary
        metrics_no_boundary = calculate_keyword_metrics(content, expected, word_boundary=False)
        assert metrics_no_boundary.keyword_recall == 1.0  # Will match substring

    def test_multi_word_keywords(self):
        """Test matching of multi-word keywords."""
        content = "Bearer token authentication with API key"
        expected = ["Bearer token", "API key"]

        metrics = calculate_keyword_metrics(content, expected)

        assert metrics.keyword_recall == 1.0
        assert metrics.keywords_found == {"Bearer token", "API key"}

    def test_special_characters_in_keywords(self):
        """Test keywords with special regex characters."""
        content = "Error code 400 (Bad Request)"
        expected = ["400", "(Bad Request)"]

        metrics = calculate_keyword_metrics(content, expected)

        assert "400" in metrics.keywords_found


class TestCalculateAggregateKeywordMetrics:
    """Tests for aggregate keyword metrics calculation."""

    def test_aggregate_single_query(self):
        """Test aggregation with single query."""
        individual = [
            KeywordMetrics(
                keyword_recall=0.5,
                keyword_precision=1.0,
                keyword_hit_rate=1.0,
                keywords_found={"a"},
                keywords_missing={"b"},
                total_expected=2,
            )
        ]

        aggregate = calculate_aggregate_keyword_metrics(individual)

        assert aggregate.keyword_recall == 0.5
        assert aggregate.keyword_hit_rate == 1.0

    def test_aggregate_multiple_queries(self):
        """Test aggregation across multiple queries."""
        individual = [
            KeywordMetrics(
                keyword_recall=1.0,
                keyword_precision=1.0,
                keyword_hit_rate=1.0,
                keywords_found={"a", "b"},
                keywords_missing=set(),
                total_expected=2,
            ),
            KeywordMetrics(
                keyword_recall=0.5,
                keyword_precision=1.0,
                keyword_hit_rate=1.0,
                keywords_found={"c"},
                keywords_missing={"d"},
                total_expected=2,
            ),
        ]

        aggregate = calculate_aggregate_keyword_metrics(individual)

        assert aggregate.keyword_recall == 0.75  # (1.0 + 0.5) / 2
        assert aggregate.keyword_hit_rate == 1.0
        assert aggregate.keywords_found == {"a", "b", "c"}
        assert aggregate.keywords_missing == {"d"}
        assert aggregate.total_expected == 4

    def test_aggregate_empty_list(self):
        """Test aggregation with empty list."""
        aggregate = calculate_aggregate_keyword_metrics([])

        assert aggregate.keyword_recall == 0.0
        assert aggregate.keyword_hit_rate == 0.0


class TestParseKeywordsFromString:
    """Tests for keyword string parsing."""

    def test_parse_python_list(self):
        """Test parsing Python list representation."""
        result = parse_keywords_from_string("['API key', 'OAuth', 'Bearer token']")

        assert result == ["API key", "OAuth", "Bearer token"]

    def test_parse_comma_separated(self):
        """Test parsing comma-separated string."""
        result = parse_keywords_from_string("API key, OAuth, Bearer token")

        assert result == ["API key", "OAuth", "Bearer token"]

    def test_parse_pipe_separated(self):
        """Test parsing pipe-separated string."""
        result = parse_keywords_from_string("API key|OAuth|Bearer token")

        assert result == ["API key", "OAuth", "Bearer token"]

    def test_parse_single_keyword(self):
        """Test parsing single keyword."""
        result = parse_keywords_from_string("API key")

        assert result == ["API key"]

    def test_parse_empty_string(self):
        """Test parsing empty string."""
        assert parse_keywords_from_string("") == []
        assert parse_keywords_from_string("[]") == []
        assert parse_keywords_from_string("None") == []
        assert parse_keywords_from_string("null") == []

    def test_parse_with_whitespace(self):
        """Test that whitespace is trimmed."""
        result = parse_keywords_from_string("  API key  ,  OAuth  ")

        assert result == ["API key", "OAuth"]

    def test_parse_handles_numeric_strings(self):
        """Test parsing keywords with numbers."""
        result = parse_keywords_from_string("['400', '401', '403']")

        assert result == ["400", "401", "403"]
