"""Offline tests for the dump-derived pageview totals, including the gawk filter run for real."""

from __future__ import annotations

import gzip
import shlex
import shutil
import subprocess

import pytest

from comptail import config
from comptail.freq import pvdump
from comptail.freq.cache import CountCache
from comptail.freq.pageviews import PageviewsClient

needs_gawk = pytest.mark.skipif(shutil.which("gawk") is None, reason="gawk not installed")

# Real rows; note mobile-app carries a null page_id, which every such row in the dumps does.
DUMP_ROWS = """\
ar.wikipedia Cairo 123 desktop 9 A9
en.wikipedia Albert_Einstein 736 desktop 100 A100
en.wikipedia Albert_Einstein 736 mobile-web 250 A250
en.wikipedia Albert_Einstein null mobile-app 7 A7
en.wikipedia AC/DC 304 desktop 5 A5
en.wikipedia %C3%81lvaro_Obreg%C3%B3n 991 desktop 3 A3
en.wikipedia Álvaro_Obregón 991 mobile-web 11 A11
en.wikipedia 100%_(album) 55 desktop 2 A2
"""


def _run_filter(rows: str, wiki: str = "en.wikipedia") -> dict[str, int]:
    proc = subprocess.run(
        ["gawk", "-v", f"wiki={wiki}", pvdump._FILTER_AWK],
        input=rows, capture_output=True, text=True, check=True,
    )
    return {
        line.split("\t")[0]: int(line.split("\t")[1])
        for line in proc.stdout.strip().splitlines()
    }


def test_months_walks_the_inclusive_window_across_a_year_boundary():
    assert pvdump.months("202211", "202302") == ["202211", "202212", "202301", "202302"]
    assert len(pvdump.months("202201", "202412")) == 36


def test_the_plan_is_three_agent_files_per_month():
    parts = pvdump.plan("202201", "202412")
    assert len(parts) == 36 * 3
    assert parts[0].url.endswith("/monthly/2022/2022-01/pageviews-202201-user.bz2")
    assert {p.agent for p in parts} == {"user", "spider", "automated"}


@needs_gawk
def test_the_filter_sums_access_methods_for_one_title():
    # all-access is the sum of desktop + mobile-web + mobile-app, so the rows collapse to one.
    assert _run_filter(DUMP_ROWS)["Albert_Einstein"] == 357


@needs_gawk
def test_the_filter_drops_other_wikis():
    assert "Cairo" not in _run_filter(DUMP_ROWS)


@needs_gawk
def test_a_null_page_id_is_kept_because_every_mobile_app_row_has_one():
    # Filtering on page_id deleted 100% of app traffic and undercounted every title by ~2%.
    assert _run_filter(DUMP_ROWS)["Albert_Einstein"] == 357  # 100 + 250 + 7 (app, null page_id)


@needs_gawk
def test_the_filter_keeps_a_slash_in_a_title():
    assert _run_filter(DUMP_ROWS)["AC/DC"] == 5


def test_normalize_decodes_percent_escapes_and_underscores():
    assert pvdump.normalize_title("Albert_Einstein") == "Albert Einstein"
    assert pvdump.normalize_title("%C3%81lvaro_Obreg%C3%B3n") == "Álvaro Obregón"
    # %5F is an underscore, which is a space in a title, so decode must come first.
    assert pvdump.normalize_title("A%5FB") == "A B"


def test_normalize_leaves_a_lone_percent_alone():
    # A naive unquote would eat "%_(" here and mint a title no cache key could match.
    assert pvdump.normalize_title("100%_(album)") == "100% (album)"


@needs_gawk
def test_the_two_encodings_of_one_title_are_summed_not_kept_apart():
    totals = pvdump.normalized_totals(_run_filter(DUMP_ROWS).items())
    assert totals["Álvaro Obregón"] == 14  # 3 percent-encoded + 11 literal


def _part(tmp_path, ym, agent, rows):
    part = pvdump.Part(ym, agent, root=tmp_path)
    part.path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(part.path, "wt", encoding="utf-8") as fh:
        for title, count in sorted(rows.items()):
            fh.write(f"{title}\t{count}\n")
    return part


@needs_gawk
def test_merge_sums_one_title_across_months_and_agents(tmp_path):
    parts = [
        _part(tmp_path, "202201", "user", {"Ada_Lovelace": 10, "Zeno": 1}),
        _part(tmp_path, "202201", "spider", {"Ada_Lovelace": 5}),
        _part(tmp_path, "202202", "user", {"Ada_Lovelace": 7, "Bede": 3}),
    ]
    dst = tmp_path / "merged.tsv.gz"
    pvdump.merge_parts(parts, dst, sort_mem="16M")
    assert dict(pvdump.iter_merged(dst)) == {"Ada_Lovelace": 22, "Bede": 3, "Zeno": 1}


def test_the_merge_batches_every_input_in_one_pass(tmp_path):
    # sort -m defaults to 16 inputs a pass; a 72-part merge then spools ~30 GB to TMPDIR.
    parts = pvdump.plan("202201", "202412", agents=["user", "automated"], root=tmp_path)
    cmd = pvdump.merge_command(parts, tmp_path / "merged.tsv.gz")
    assert f"--batch-size={len(parts)}" in cmd
    assert cmd.count("-dc") == len(parts) == 72


def test_merge_refuses_to_run_with_a_part_missing(tmp_path):
    parts = [_part(tmp_path, "202201", "user", {"A": 1}), pvdump.Part("202202", "user", tmp_path)]
    with pytest.raises(RuntimeError, match="1 parts missing"):
        pvdump.merge_parts(parts, tmp_path / "merged.tsv.gz")


def test_the_cache_index_matches_the_clients_own(tmp_path):
    # A drifting index string would file the rebuild where no lookup ever reads it.
    client = PageviewsClient(start="202201", end="202412",
                             cache=CountCache(tmp_path / "pv.sqlite"))
    assert pvdump.cache_index(start="202201", end="202412",
                              agents=config.PAGEVIEWS_AGENT.split("+")) == client._index


def test_a_partial_agent_set_is_never_filed_under_the_all_agents_key(tmp_path):
    # user-only totals served as all-agents would silently move the popularity axis.
    all_agents = pvdump.cache_index(start="202201", end="202412")
    user_only = pvdump.cache_index(start="202201", end="202412", agents=["user"])
    assert user_only != all_agents
    assert "|user|" in user_only
    assert pvdump.agent_label(["user", "automated"]) == "automated+user"
    # A user-only client reads the user-only slot, so the two never blend in one cache.
    client = PageviewsClient(start="202201", end="202412", agent="user",
                             cache=CountCache(tmp_path / "pv.sqlite"))
    assert user_only == client._index


def test_the_spider_gap_is_refused_up_front_rather_than_discovered_mid_download():
    # Wikimedia stopped publishing the spider dump after 202302, so all-agents is unbuildable.
    parts = pvdump.plan("202201", "202412")
    gaps = pvdump.unpublished(parts)
    assert len(gaps) == 22 and {p.agent for p in gaps} == {"spider"}
    assert min(p.ym for p in gaps) == "202303"
    with pytest.raises(SystemExit, match="--agents user"):
        pvdump._refuse_unpublished(parts)


def test_an_agent_set_the_dumps_do_cover_is_not_refused():
    assert pvdump.unpublished(pvdump.plan("202201", "202412", agents=["user", "automated"])) == []
    assert pvdump.unpublished(pvdump.plan("202201", "202302")) == []


def test_a_loaded_title_is_served_to_the_client_without_network(tmp_path):
    index = pvdump.cache_index(start="202201", end="202412")
    cache = CountCache(tmp_path / "pv.sqlite")
    pvdump.load_into_cache({"Ada Lovelace": 4242}, cache, index)

    client = PageviewsClient(start="202201", end="202412", cache=cache)

    def _boom(*a, **k):  # pragma: no cover - must never run
        raise AssertionError("network call made despite a dump-loaded row")

    client._session.get = _boom  # type: ignore[method-assign]
    assert client.views("Ada Lovelace") == 4242


def test_an_api_fetched_row_is_kept_unless_overwrite_is_asked_for(tmp_path):
    index = pvdump.cache_index(start="202201", end="202412")
    cache = CountCache(tmp_path / "pv.sqlite")
    cache.put(CountCache.make_key(index, "views", {"title": "Ada Lovelace"}), 100)

    assert pvdump.load_into_cache({"Ada Lovelace": 99, "Bede": 5}, cache, index) == 1
    assert dict(pvdump._existing(cache, index)) == {"Ada Lovelace": 100, "Bede": 5}

    assert pvdump.load_into_cache({"Ada Lovelace": 99}, cache, index, overwrite=True) == 1
    assert pvdump._existing(cache, index)["Ada Lovelace"] == 99


def test_comparison_reports_agreement_and_titles_the_dump_never_saw(tmp_path):
    index = pvdump.cache_index(start="202201", end="202412")
    cache = CountCache(tmp_path / "pv.sqlite")
    for title, views in (("Ada Lovelace", 100), ("Bede", 5), ("Ghost", 7)):
        cache.put(CountCache.make_key(index, "views", {"title": title}), views)

    cmp_ = pvdump.compare_against_api({"Ada Lovelace": 100, "Bede": 4}, cache, index)
    assert (cmp_.compared, cmp_.agreed, cmp_.absent) == (2, 1, 1)
    assert cmp_.agreement == 0.5
    assert cmp_.examples == [("Bede", 5, 4)]


def test_the_fetch_pipeline_streams_rather_than_storing_the_raw_dump():
    part = pvdump.Part("202201", "user")
    cmd = pvdump.fetch_command(part)
    assert "pageviews-202201-user.bz2" in cmd
    # pipefail is what makes a mid-stream curl failure fail the part instead of writing a stub.
    assert "bzip2 -dc" in cmd and "set -o pipefail" in cmd
    # curl writes to the pipe, so its own segment may carry no -o/-O output flag.
    curl_seg = cmd.split("curl ", 1)[1].split("|", 1)[0]
    assert " -o " not in curl_seg and " -O " not in curl_seg
    assert cmd.count(" > ") == 1
    assert cmd.rstrip().endswith(shlex.quote(str(part.tmp_path)))


def test_a_failed_part_is_cleaned_up_rather_than_left_where_a_rerun_counts_it_done(
        tmp_path, monkeypatch):
    part = pvdump.Part("202201", "user", root=tmp_path)
    part.path.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(pvdump, "fetch_command",
                        lambda p, *a, **k: f"echo partial > {shlex.quote(str(p.tmp_path))}; exit 1")
    with pytest.raises(RuntimeError, match="202201/user failed"):
        pvdump.fetch_part(part)
    assert not part.path.exists() and not part.tmp_path.exists()


def test_an_implausibly_small_part_is_an_error_not_a_finished_download(tmp_path, monkeypatch):
    # A wrong wiki code filters every row away, which would otherwise read as 108 quick successes.
    part = pvdump.Part("202201", "user", root=tmp_path)
    part.path.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(pvdump, "fetch_command",
                        lambda p, *a, **k: f"echo tiny | gzip > {shlex.quote(str(p.tmp_path))}")
    with pytest.raises(RuntimeError, match="implausibly small"):
        pvdump.fetch_part(part)
    assert not part.path.exists() and not part.tmp_path.exists()
