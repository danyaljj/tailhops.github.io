"""Offline unit tests for the INTERSECT track over the multi-valued relations (no network)."""

from comptail.data import shapes
from comptail.data.relgraph import ChainTerms, Property


def _prop(pid, rows=10_000, subjects=5_000, objects=4_000, single=1.0, dt="WikibaseItem"):
    return Property(pid=pid, label=pid, datatype=dt, n_rows=rows, n_subjects=subjects,
                    n_objects=objects, n_single=int(subjects * single),
                    n_sitelinked_subj=rows, n_sitelinked_obj=rows)


def _terms(*props):
    return ChainTerms(props={p.pid: p for p in props}, obj_fracs={}, hits={}, inverse=set(),
                      head_class={})


def _i(relations, **kw):
    return shapes.Intersection(relations=relations, **kw)


def test_the_intersect_cross_product_covers_every_multi_valued_entity_property():
    """These are exactly the relations `reject_hop` drops before anything is ever measured."""
    terms = _terms(
        _prop("P161", single=0.2), _prop("P527", single=0.1), _prop("P50", single=1.0),
        _prop("P571", single=1.0, dt="Time"), _prop("P999", rows=10, single=0.1),
    )
    got = [p.pid for p in shapes.multivalued_props(terms)]
    # Single-valued, literal and thin relations are all out; the two multi-valued ones are in.
    assert set(got) == {"P161", "P527"}
    props = shapes.multivalued_props(terms)
    assert shapes.intersect_pairs(props, self_pairs=False) == [("P161", "P527")]
    # A homogeneous intersection is a real shape, so a relation is paired with itself too.
    assert shapes.intersect_pairs(props) == [("P161", "P527"), ("P161", "P161"), ("P527", "P527")]


def test_an_unaskable_relation_never_enters_the_intersect_product():
    terms = _terms(_prop("P161", single=0.2), _prop("P971", single=0.2))
    assert [p.pid for p in shapes.multivalued_props(terms)] == ["P161"]


def test_a_pair_is_unordered_because_an_intersection_is_symmetric_in_its_legs():
    props = shapes.multivalued_props(
        _terms(_prop("P1", single=0.1), _prop("P2", single=0.1), _prop("P3", single=0.1)))
    pairs = shapes.intersect_pairs(props, self_pairs=False)
    assert len(pairs) == 3
    assert all((b, a) not in pairs for a, b in pairs)


def test_a_thin_rendezvous_is_recorded_rather_than_read_as_an_intersection():
    assert _i("P1+P2", rendezvous=shapes.MIN_RENDEZVOUS).viable is True
    assert _i("P1+P2", rendezvous=shapes.MIN_RENDEZVOUS - 1).viable is False
    assert _i("P1+P2", rendezvous=9_000, error="RuntimeError: 429").viable is False


def test_a_pair_round_trips_through_its_csv(tmp_path):
    path = tmp_path / "intersect.csv"
    shapes.append_intersection(_i("P161+P175", rendezvous=23_013, heads1=133_391,
                                  heads2=187_943, seconds=0.8,
                                  measured_at="2026-08-17T10:00:00"), path)
    shapes.append_intersection(_i("P1+P2", error="RuntimeError: 429"), path)
    back = shapes.load_intersections(path)
    assert back[("P161", "P175")].rendezvous == 23_013
    assert back[("P161", "P175")].pids == ("P161", "P175")
    assert back[("P1", "P2")].error == "RuntimeError: 429"


def test_a_real_measurement_beats_an_error_row_whichever_shard_wrote_it(tmp_path):
    shapes.append_intersection(_i("P1+P2", rendezvous=900, measured_at="2026-08-17T09:00:00"),
                               tmp_path / "intersect.part-0.csv")
    shapes.append_intersection(_i("P1+P2", error="HTTPError: 502",
                                  measured_at="2026-08-17T11:00:00"),
                               tmp_path / "intersect.part-1.csv")
    assert shapes.load_all_intersections(tmp_path)[("P1", "P2")].rendezvous == 900


def test_a_measurement_query_names_both_legs_and_requires_an_article_on_the_rendezvous(monkeypatch):
    seen: list[str] = []

    def _fake(query, **kw):
        seen.append(query)
        return [{"rv": {"value": "12"}, "h1": {"value": "34"}, "h2": {"value": "56"}}]

    monkeypatch.setattr(shapes, "run_sparql", _fake)
    m = shapes.measure_intersection("P161", "P175")
    assert (m.rendezvous, m.heads1, m.heads2) == (12, 34, 56)
    assert "?x1 wdt:P161 ?m" in seen[0] and "?x2 wdt:P175 ?m" in seen[0]
    # The rendezvous IS the answer, so it needs the article every answer node needs.
    assert "schema:about ?m" in seen[0]
    # Two distinct relations meet honestly; one relation with itself needs the heads kept apart.
    assert "FILTER(?x1 != ?x2)" not in seen[0]
    shapes.measure_intersection("P161", "P161")
    assert "FILTER(?x1 != ?x2)" in seen[1]


def test_an_endpoint_failure_becomes_a_row_rather_than_ending_the_run(monkeypatch):
    def _boom(query, **kw):
        raise RuntimeError("WDQS returned 429 after 5 retries")

    monkeypatch.setattr(shapes, "run_sparql", _boom)
    m = shapes.measure_intersection("P161", "P175")
    assert m.error.startswith("RuntimeError:") and m.rendezvous == 0 and not m.viable


def test_the_shards_partition_the_product_even_when_one_starts_late():
    """Filtering the done pairs before striding makes a late shard partition a shorter list, which
    is what put 2,370 duplicate rows and 2,373 gaps on disk.
    """
    pairs = [(f"P{i}", f"P{i + 1}") for i in range(40)]
    # Shard 0 runs first and finishes; the rest then start against a file they did not write.
    first = shapes.shard_pairs(pairs, set(), 0, 4)
    rest = [shapes.shard_pairs(pairs, set(first), s, 4) for s in range(1, 4)]
    assert all(not set(first) & set(r) for r in rest)
    assert set(first).union(*map(set, rest)) == set(pairs)
    # And a shard skips only what it would itself have measured.
    assert shapes.shard_pairs(pairs, {pairs[4]}, 0, 4) == [p for p in pairs[0::4] if p != pairs[4]]
