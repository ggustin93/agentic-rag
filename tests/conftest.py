"""
Pytest configuration and shared fixtures.
"""

import os

import pytest

# Fake credentials must exist at import time: some modules build API clients on import,
# before any fixture runs. Forced so tests never pick up real keys from the shell or .env.
for _key, _value in {
    "OPENAI_API_KEY": "test-key",
    "SUPABASE_URL": "https://test.supabase.co",
    "SUPABASE_SERVICE_KEY": "test-service-key",
    "DATABASE_URL": "postgresql://test@localhost/test",
}.items():
    os.environ[_key] = _value

# Enable async testing
pytest_plugins = ["pytest_asyncio"]


@pytest.fixture(autouse=True)
def mock_env(monkeypatch):
    """Set test environment variables."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("SUPABASE_URL", "https://test.supabase.co")
    monkeypatch.setenv("SUPABASE_SERVICE_KEY", "test-service-key")
    monkeypatch.setenv("DATABASE_URL", "postgresql://test@localhost/test")
    # Disable heavy VLM models by default in tests to prevent hanging
    monkeypatch.setenv("DISABLE_PICTURE_DESCRIPTION", "true")


@pytest.fixture
def sample_embedding():
    """Standard test embedding vector (OpenAI dimension)."""
    return [0.1] * 1536


@pytest.fixture
def sample_text():
    """Sample text for chunking tests."""
    return """# Test Document

This is the first paragraph with some content.

This is the second paragraph with different content.

## Section Two

More content in section two.
"""
