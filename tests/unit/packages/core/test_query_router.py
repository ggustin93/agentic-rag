"""Tests for smart query routing based on complexity classification."""

from packages.core.query_router import classify_query_complexity


class TestClassifyQueryComplexity:
    """Test query complexity classification."""

    # --- Simple queries ---

    def test_short_factual_question(self):
        assert classify_query_complexity("C'est quoi un embedding ?") == "simple"

    def test_short_greeting(self):
        assert classify_query_complexity("Bonjour") == "simple"

    def test_short_definition(self):
        assert classify_query_complexity("Définition d'un chunk") == "simple"

    def test_simple_what_is(self):
        assert classify_query_complexity("Qu'est-ce qu'un index vectoriel ?") == "simple"

    # --- Complex queries ---

    def test_multi_indicator_analysis(self):
        msg = "Analyse les implications de ce choix d'architecture et compare les options"
        assert classify_query_complexity(msg) == "complex"

    def test_comparison_query(self):
        msg = "Compare les différences entre l'option A et l'option B pour une procédure complète"
        assert classify_query_complexity(msg) == "complex"

    def test_multi_step_procedure(self):
        msg = "Quelles sont les étapes de la procédure complète pour migrer la base ?"
        assert classify_query_complexity(msg) == "complex"

    def test_why_question_with_analysis(self):
        msg = "Pourquoi faut-il une analyse avant de soumettre le dossier ?"
        assert classify_query_complexity(msg) == "complex"

    def test_english_comparison_query(self):
        msg = "Compare the options and explain the difference between A and B"
        assert classify_query_complexity(msg) == "complex"

    def test_english_step_by_step_query(self):
        assert classify_query_complexity("Explain why, step by step") == "complex"

    def test_english_pros_and_cons_query(self):
        msg = "What are the pros and cons of this choice, and why?"
        assert classify_query_complexity(msg) == "complex"

    def test_english_simple_question(self):
        assert classify_query_complexity("What is an embedding?") == "simple"

    # --- Edge cases ---

    def test_single_complex_indicator_short_message(self):
        """One indicator + short message = simple (threshold is 2)."""
        assert classify_query_complexity("analyse rapide") == "simple"

    def test_long_message_no_indicators(self):
        """Long message without indicators = simple."""
        msg = "a " * 60  # > 100 chars but no indicators
        assert classify_query_complexity(msg) == "simple"

    def test_empty_message(self):
        assert classify_query_complexity("") == "simple"
