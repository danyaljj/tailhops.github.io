"""Offline unit tests for the Wikimedia pageviews client, proving via a pre-seeded cache and an
exploding session that reruns never touch the network.
"""

import pytest
import requests

from comptail import config
from comptail.data.schema import Entity
from comptail.freq import pageviews as pv_mod
from comptail.freq import pvdump
from comptail.freq.cache import CountCache
from comptail.freq.pageviews import PageviewsClient, ZeroOnMiss, pageview_title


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
    url = client._build_url("Mercury (element)", "all-agents")
    assert url.endswith("/Mercury_%28element%29/monthly/20220101/20241201")
    assert "en.wikipedia/all-access/all-agents" in url


def test_build_url_encodes_slash(client):
    # A '/' in a title must be percent-encoded, not left as a path separator.
    assert "%2F" in client._build_url("AC/DC", "all-agents")


def test_the_default_agent_is_the_configured_one_so_readers_need_no_plumbing(client):
    # pvtable and screen construct PageviewsClient() bare, so the axis is chosen in config.
    assert client.agent == config.PAGEVIEWS_AGENT
    assert client._agents == tuple(config.PAGEVIEWS_AGENT.split("+"))


def test_the_default_axis_is_the_slot_the_dump_actually_stocked(client):
    # all-agents is unbuildable from dumps, so defaulting to it read 308K rows of a 74.8M table.
    assert config.PAGEVIEWS_AGENT == "automated+user"
    assert client._read_agents == ("automated+user", "all-agents")


def test_a_primary_miss_is_served_by_the_fallback_slot_and_counted(client):
    key = CountCache.make_key(client._index_for("all-agents"), "views", {"title": "Ada Lovelace"})
    client.cache.put(key, 99)
    assert client.views("Ada Lovelace") == 99
    assert client.fallback_hits == 1


def test_the_primary_slot_wins_over_the_fallback(client):
    for agent, n in (("all-agents", 99), ("automated+user", 7)):
        client.cache.put(CountCache.make_key(client._index_for(agent), "views", {"title": "A"}), n)
    assert client.views("A") == 7
    assert client.fallback_hits == 0


def test_a_fallback_hit_is_not_written_back_into_the_primary_slot(client):
    # Laundering a bot-inflated count into the automated+user slot would make the axis unreadable.
    client.cache.put(CountCache.make_key(client._index_for("all-agents"), "views", {"title": "A"}),
                     99)
    client.views("A")
    assert client.cache.get(CountCache.make_key(client._index, "views", {"title": "A"})) is None


def test_a_composite_agent_is_summed_component_wise_rather_than_sent_as_one_parameter(tmp_path):
    # "automated+user" is not an API value, so sending it would 404 and be scored as zero views.
    client = PageviewsClient(start="202201", end="202412", agent="automated+user",
                             cache=CountCache(tmp_path / "pv.sqlite"), offline=False)
    assert client._agents == ("automated", "user")
    seen = []

    def fake_get(url, **k):
        seen.append(url.split("/all-access/")[1].split("/")[0])
        return _Resp()

    client._session.get = fake_get  # type: ignore[method-assign]
    assert client.views("Ada Lovelace") == 20  # two agents, 10 each
    assert seen == ["automated", "user"]


def test_a_composite_agent_reads_the_same_cache_slot_the_dump_rebuild_writes(tmp_path):
    client = PageviewsClient(start="202201", end="202412", agent="automated+user",
                             cache=CountCache(tmp_path / "pv.sqlite"))
    assert client._index == pvdump.cache_index(start="202201", end="202412",
                                               agents=["user", "automated"])


def test_empty_title_is_zero_without_network(client):
    assert client.views("") == 0


def test_a_cache_miss_is_offline_by_default(client):
    # No local server answers the REST pageviews API, so a miss must raise, not reach Wikimedia.
    assert client.offline is True
    with pytest.raises(pv_mod.PageviewsOfflineError):
        client.views("Some Uncached Title")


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


def test_transport_error_is_retried(tmp_path, monkeypatch):
    monkeypatch.setattr(pv_mod.time, "sleep", lambda *_: None)  # no real backoff
    # One agent, so the call count is the retry count rather than the composite's per-agent sum.
    client = PageviewsClient(start="202201", end="202412", agent="all-agents", offline=False,
                             cache=CountCache(tmp_path / "pv.sqlite"))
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


def test_zero_on_miss_does_not_write_its_zero_into_the_cache(tmp_path):
    # A persisted zero would read as a dump-derived one and erase the count of what is missing.
    client = ZeroOnMiss(start="202201", end="202412", cache=CountCache(tmp_path / "pv.sqlite"))
    assert client.views("Never Counted") == 0
    assert client.uncounted == 1
    assert client.cached("Never Counted") is None
