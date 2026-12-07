"""SupabaseRestClient.hybrid_search: RPC parameters (search mode, FTS language, per-doc cap)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from packages.utils.supabase_client import SupabaseRestClient


@pytest.fixture
def client():
    c = SupabaseRestClient.__new__(SupabaseRestClient)  # skip __init__: no network, no env
    c.client = MagicMock()
    c.client.rpc.return_value.execute.return_value.data = [{"chunk_id": "a"}]
    return c


def rpc_params(c) -> dict:
    name, params = c.client.rpc.call_args.args
    assert name == "hybrid_search"
    return params


@pytest.mark.unit
async def test_defaults_come_from_settings(client, monkeypatch):
    search = SimpleNamespace(fts_language="english", max_chunks_per_document=7)
    monkeypatch.setattr("packages.config.settings", SimpleNamespace(search=search))
    await client.hybrid_search("q", [0.1, 0.2])
    params = rpc_params(client)
    assert params["search_mode"] == "hybrid"
    assert params["fts_config"] == "english"
    assert params["max_per_doc"] == 7
    assert params["rrf_k"] == 50


@pytest.mark.unit
async def test_explicit_arguments_are_forwarded(client):
    await client.hybrid_search(
        "q", [0.1], search_mode="fts", fts_config="english", max_per_doc=2, rrf_k=60
    )
    params = rpc_params(client)
    assert params["search_mode"] == "fts"
    assert params["fts_config"] == "english"
    assert params["max_per_doc"] == 2
    assert params["rrf_k"] == 60
