"""Offline unit tests for the Wikimedia pageviews client (no network).

The pure URL/parse helpers are tested directly; the cache-first path is exercised
by pre-seeding the cache and giving the client a session that would explode on any
live call — proving reruns never touch the network.
"""

import pytest
import requests

from comptail.data.schema import Entity
from comptail.freq import pageviews as pv_mod
from comptail.freq.cache import CountCache
from comptail.freq.pageviews import PageviewsClient, pageview_title


@pytest.fixture
def client(tmp_path):
    cache = CountCache(tmp_path / "pv.sqlite")
    return PageviewsClient(start="202201", end="202412", cache=cache)


def test_sum_views_adds_monthly_datapoints():
    payload = {"items": [{"views": 10}, {"views": 5}, {"views": 0}]}
    assert PageviewsClient._sum_views(payload) == 15


def test_sum_views_empty_is_zero():
    assert PageviewsClient._sum_views({}) == 0
    assert PageviewsClient._sum_views({"items": []}) == 0


def test_build_url_encodes_title(client):
    url = client._build_url("Mercury (element)")
    assert url.endswith("/Mercury_%28element%29/monthly/20220101/20241201")
    assert "en.wikipedia/all-access/all-agents" in url


def test_build_url_encodes_slash(client):
    # A '/' in a title must be percent-encoded, not left as a path separator.
    assert "%2F" in client._build_url("AC/DC")


def test_empty_title_is_zero_without_network(client):
    assert client.views("") == 0


def test_views_served_from_cache_without_network(client):
    key = CountCache.make_key(client._index, "views", {"title": "Ada Lovelace"})
    client.cache.put(key, 4242)

    # Any live fetch would call _session.get; make that a hard failure.
    def _boom(*a, **k):  # pragma: no cover - must never run
        raise AssertionError("network call made despite cache hit")

    client._session.get = _boom  # type: ignore[method-assign]
    assert client.views("Ada Lovelace") == 4242


class _Resp:
    status_code = 200
    headers: dict = {}

    @staticmethod
    def json():
        return {"items": [{"views": 7}, {"views": 3}]}

    def raise_for_status(self):
        pass


def test_transport_error_is_retried(client, monkeypatch):
    monkeypatch.setattr(pv_mod.time, "sleep", lambda *_: None)  # no real backoff
    calls = {"n": 0}

    def flaky_get(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise requests.exceptions.ConnectionError("dropped")
        return _Resp()

    client._session.get = flaky_get  # type: ignore[method-assign]
    assert client.views("Flaky Title") == 10  # retried past the blip, summed 7+3
    assert calls["n"] == 2


def test_pageview_title_prefers_wiki_title():
    mercury = Entity(name="Mercury", wiki_title="Mercury (element)")
    assert pageview_title(mercury) == "Mercury (element)"
    assert pageview_title(Entity(name="Ada Lovelace")) == "Ada Lovelace"
