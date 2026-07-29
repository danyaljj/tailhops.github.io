"""Live web-search check, skipped unless `--run-network`."""

from __future__ import annotations

import pytest

from comptail.agent.cache import SearchCache
from comptail.agent.provider import DDGSProvider

pytestmark = pytest.mark.network


def test_a_live_query_returns_usable_results(tmp_path):
    provider = DDGSProvider(cache=SearchCache(tmp_path / "search.sqlite"))
    results = provider.search("Charles Harpur poet birthplace", top_k=5)
    assert results
    assert all(r.title and r.link for r in results)
    assert any(r.snippet for r in results)
    assert provider.n_live_calls == 1
