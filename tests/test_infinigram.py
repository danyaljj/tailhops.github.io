"""Offline unit tests for the infini-gram client's transport layer.

No network: a fake ``requests.Session`` records the outgoing headers and returns
scripted responses so we can exercise the User-Agent header and the fail-loud
behaviour on a persistent 403 without hitting the hosted API.
"""

import pytest

from comptail.freq import infinigram
from comptail.freq.cache import CountCache
from comptail.freq.infinigram import InfiniGramClient, InfiniGramError


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict | None = None):
        self.status_code = status_code
        self._payload = payload or {}
        self.headers: dict[str, str] = {}

    def json(self) -> dict:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise AssertionError(f"unexpected raise_for_status on {self.status_code}")


class _FakeSession:
    """Returns the next scripted response per POST and records request bodies."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.headers: dict[str, str] = {}
        self.calls = 0
        self.bodies: list[dict] = []

    def post(self, url, json, timeout):  # noqa: A002 - mirror requests' signature
        self.calls += 1
        self.bodies.append(json)
        return self._responses.pop(0)

    def queries(self):
        """The `query` string of each request, in order."""
        return [b["query"] for b in self.bodies]


@pytest.fixture
def no_sleep(monkeypatch):
    """Skip the backoff sleeps so retry paths run instantly."""
    monkeypatch.setattr(infinigram.time, "sleep", lambda _s: None)


def _client(session, tmp_path):
    # Isolate the on-disk cache so tests don't share/populate the real one.
    client = InfiniGramClient(
        cache=CountCache(path=tmp_path / "cache.sqlite"),
        user_agent="test-agent/9.9 (contact@example.com)",
        min_interval_s=0,  # no real sleeping in unit tests
    )
    client._session = session
    return client


def test_sends_descriptive_user_agent():
    client = InfiniGramClient(user_agent="test-agent/9.9 (contact@example.com)")
    assert client._session.headers["User-Agent"] == "test-agent/9.9 (contact@example.com)"


def test_count_succeeds_without_retry(tmp_path):
    session = _FakeSession([_FakeResponse(200, {"count": 42})])
    client = _client(session, tmp_path)
    assert client.count("Aldous Huxley") == 42
    assert session.calls == 1


def test_persistent_403_fails_loudly(tmp_path, no_sleep):
    # Every attempt returns 403 -> retries exhaust -> InfiniGramError, not a
    # silently-swallowed generic failure.
    session = _FakeSession([_FakeResponse(403) for _ in range(infinigram._MAX_RETRIES + 1)])
    client = _client(session, tmp_path)
    with pytest.raises(InfiniGramError) as excinfo:
        client.count("obscure entity")
    assert excinfo.value.status_code == 403
    assert "User-Agent" in str(excinfo.value)
    assert session.calls == infinigram._MAX_RETRIES + 1


def test_transient_403_then_success(tmp_path, no_sleep):
    session = _FakeSession([_FakeResponse(403), _FakeResponse(200, {"count": 7})])
    client = _client(session, tmp_path)
    assert client.count("recovers") == 7
    assert session.calls == 2


# --- surface-form OR-collapse --------------------------------------------------
def test_count_surface_forms_uses_single_or_query(tmp_path):
    session = _FakeSession([_FakeResponse(200, {"count": 226575})])
    client = _client(session, tmp_path)
    assert client.count_surface_forms(["Aldous Huxley", "A. Huxley"]) == 226575
    # One call, not one-per-alias, and joined as a CNF OR-clause.
    assert session.calls == 1
    assert session.queries() == ["Aldous Huxley OR A. Huxley"]


def test_count_surface_forms_single_form_has_no_dangling_or(tmp_path):
    # A solo `OR` is parsed as the literal token 'OR', so a lone form must be bare.
    session = _FakeSession([_FakeResponse(200, {"count": 5})])
    client = _client(session, tmp_path)
    assert client.count_surface_forms(["Solo"]) == 5
    assert session.queries() == ["Solo"]


def test_count_surface_forms_dedups_and_drops_empties(tmp_path):
    session = _FakeSession([_FakeResponse(200, {"count": 9})])
    client = _client(session, tmp_path)
    assert client.count_surface_forms(["A", "", "A", "B"]) == 9
    assert session.queries() == ["A OR B"]


def test_count_surface_forms_all_empty_returns_zero_without_call(tmp_path):
    session = _FakeSession([])
    client = _client(session, tmp_path)
    assert client.count_surface_forms(["", ""]) == 0
    assert session.calls == 0


def test_count_surface_forms_falls_back_to_sum_on_query_error(tmp_path):
    # OR query rejected (200 + error) -> sum per-form counts instead.
    session = _FakeSession(
        [_FakeResponse(200, {"error": "bad CNF"}),
         _FakeResponse(200, {"count": 3}),
         _FakeResponse(200, {"count": 4})]
    )
    client = _client(session, tmp_path)
    assert client.count_surface_forms(["a", "b"]) == 7
    assert session.queries() == ["a OR b", "a", "b"]


def test_query_error_response_is_not_cached(tmp_path):
    # The errored OR query must not poison the cache; the per-form counts do cache.
    session = _FakeSession(
        [_FakeResponse(200, {"error": "bad CNF"}),
         _FakeResponse(200, {"count": 3}),
         _FakeResponse(200, {"count": 4})]
    )
    client = _client(session, tmp_path)
    client.count_surface_forms(["a", "b"])
    # A fresh client sharing the same on-disk cache re-fires the OR query (not
    # cached) but reads the two per-form counts from cache.
    session2 = _FakeSession([_FakeResponse(200, {"error": "bad CNF"})])
    client2 = InfiniGramClient(cache=client.cache, user_agent="t")
    client2._session = session2
    assert client2.count_surface_forms(["a", "b"]) == 7
    assert session2.queries() == ["a OR b"]  # only the uncached OR retried


# --- alias-expanded co-occurrence (CNF) ---------------------------------------
def test_cooccurrence_emits_or_within_and(tmp_path):
    session = _FakeSession([_FakeResponse(200, {"count": 46521, "approx": True})])
    client = _client(session, tmp_path)
    got = client.cooccurrence(["X1", "X2"], ["Y1", "Y2"], window=50)
    assert got == 46521
    assert session.calls == 1
    assert session.queries() == ["X1 OR X2 AND Y1 OR Y2"]
    assert session.bodies[0]["max_diff_tokens"] == 50


def test_cooccurrence_falls_back_to_canonical_on_error(tmp_path):
    session = _FakeSession(
        [_FakeResponse(200, {"error": "bad CNF"}),
         _FakeResponse(200, {"count": 9})]
    )
    client = _client(session, tmp_path)
    got = client.cooccurrence(["X1", "X2"], ["Y1"], window=50)
    assert got == 9
    # Expanded CNF first, then canonical (first form of each) on rejection.
    assert session.queries() == ["X1 OR X2 AND Y1", "X1 AND Y1"]


def test_cooccurrence_empty_side_returns_zero_without_call(tmp_path):
    session = _FakeSession([])
    client = _client(session, tmp_path)
    assert client.cooccurrence([], ["Y1"], window=50) == 0
    assert session.calls == 0


def test_cooccurrence_accepts_bare_strings(tmp_path):
    session = _FakeSession([_FakeResponse(200, {"count": 12})])
    client = _client(session, tmp_path)
    assert client.cooccurrence("X", "Y", window=10) == 12
    assert session.queries() == ["X AND Y"]


# --- request pacing -----------------------------------------------------------
def test_throttle_waits_between_live_requests(tmp_path, monkeypatch):
    # Drive a fake monotonic clock so we assert the pacing without real sleeps.
    clock = {"t": 1000.0}  # realistic monotonic base (not the 0.0 init sentinel)
    slept: list[float] = []
    monkeypatch.setattr(infinigram.time, "monotonic", lambda: clock["t"])
    monkeypatch.setattr(infinigram.time, "sleep", lambda s: slept.append(s))

    session = _FakeSession([_FakeResponse(200, {"count": 1}), _FakeResponse(200, {"count": 2})])
    client = InfiniGramClient(
        cache=CountCache(path=tmp_path / "c.sqlite"),
        user_agent="t",
        min_interval_s=0.5,
    )
    client._session = session
    client.count("a")           # first call: no prior request, no wait
    assert slept == []
    client.count("b")           # immediately after (clock unmoved): must wait the full interval
    assert slept == [0.5]


def test_throttle_disabled_never_sleeps(tmp_path, monkeypatch):
    slept: list[float] = []
    monkeypatch.setattr(infinigram.time, "sleep", lambda s: slept.append(s))
    session = _FakeSession([_FakeResponse(200, {"count": 1})])
    client = _client(session, tmp_path)  # min_interval_s=0
    client.count("a")
    assert slept == []
