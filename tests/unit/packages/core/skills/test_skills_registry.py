"""Tests for skills registry."""

import pytest

from packages.core.skills import get_skill_toolsets, list_available_skills


@pytest.mark.unit
def test_get_skill_toolsets_none_returns_empty():
    """None means no skills (opt-in, not all)."""
    result = get_skill_toolsets(None)
    assert result == []


@pytest.mark.unit
def test_get_skill_toolsets_empty_returns_empty():
    """Empty list means no skills."""
    result = get_skill_toolsets([])
    assert result == []


@pytest.mark.unit
def test_get_skill_toolsets_unknown_skipped():
    """Unknown skill names are silently skipped."""
    result = get_skill_toolsets(["nonexistent_skill"])
    assert result == []


@pytest.mark.unit
def test_list_available_skills_empty_by_default():
    """The public registry ships with no skills (extension point only)."""
    assert list_available_skills() == []
