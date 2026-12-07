"""Smart query routing based on complexity classification.

Routes simple factual queries to the agent's default model (LLM_MODEL) and complex
multi-step queries to LLM_COMPLEX_MODEL. Indicators are matched in French and English.
"""

import logging

logger = logging.getLogger(__name__)

# Indicators of complex queries requiring the complex model (French, then English)
COMPLEX_INDICATORS = [
    "analyse",
    "compare",
    "différence",
    "procédure complète",
    "étapes",
    "pourquoi",
    "comment faire pour",
    "avantages et inconvénients",
    "implications",
    "analyze",
    "analysis",
    "difference between",
    "complete procedure",
    "steps",
    "why",
    "how to",
    "pros and cons",
    "explain why",
    "step by step",
]


def classify_query_complexity(message: str) -> str:
    """Classify query as 'simple' or 'complex'.

    Returns 'simple' for factual lookups, 'complex' for multi-step reasoning.

    Args:
        message: The user's query text.

    Returns:
        'simple' or 'complex'
    """
    msg_lower = message.lower()
    complex_score = sum(1 for kw in COMPLEX_INDICATORS if kw in msg_lower)

    # Short factual questions = simple
    if complex_score == 0 and len(message) < 100:
        return "simple"
    if complex_score >= 2:
        return "complex"

    return "simple"  # Default: cheap model
