"""Load 2WikiMultihopQA and MuSiQue from the HF Hub into `TwoHopItem`s.

Working thin-slice module. Both datasets are heterogeneous; the mapping here is
deliberately conservative and filters to clean 2-hop bridge items. Running both
datasets is what rules out dataset-specific artifacts, so the two loaders return
the same schema.

Network-dependent: requires the HF Hub. Kept import-light so the package imports
without `datasets` installed; the dependency is only touched inside the loaders.
"""

from __future__ import annotations

from collections.abc import Iterator

from comptail.data.schema import Entity, TwoHopItem

# Hub dataset ids. Pinned by name; revisions can be added later for reproducibility.
_2WIKI_HF = "xanhho/2WikiMultihopQA"
_MUSIQUE_HF = "dgslibisey/MuSiQue"


def _require_datasets():
    try:
        from datasets import load_dataset  # noqa: PLC0415
    except ImportError as e:  # pragma: no cover - environment guard
        raise ImportError(
            "The `datasets` package is required to load benchmarks. "
            "Install core deps: `uv sync` (or `pip install datasets`)."
        ) from e
    return load_dataset


def load_2wiki(split: str = "validation", limit: int | None = None) -> list[TwoHopItem]:
    """Load 2WikiMultihopQA, filtered to 2-hop bridge/inference items.

    2Wiki exposes `evidences` (subject, relation, object) triples and a
    `type` field. For bridge questions the middle entity is the object of the
    first evidence / subject of the second. This maps that structure into head,
    bridge, answer and templates single-hop sub-questions from the relations.
    """
    load_dataset = _require_datasets()
    ds = load_dataset(_2WIKI_HF, split=split)
    items: list[TwoHopItem] = []
    for i, row in enumerate(ds):
        if limit is not None and len(items) >= limit:
            break
        item = _map_2wiki_row(row, index=i)
        if item is not None:
            items.append(item)
    return items


def load_musique(split: str = "validation", limit: int | None = None) -> list[TwoHopItem]:
    """Load MuSiQue, filtered to 2-hop items, with native sub-questions.

    MuSiQue's `question_decomposition` gives ordered single-hop sub-questions
    and their answers — the bridge is the answer of hop A and the input to hop B.
    This is the dataset the single-hop control leans on.
    """
    load_dataset = _require_datasets()
    ds = load_dataset(_MUSIQUE_HF, split=split)
    items: list[TwoHopItem] = []
    for i, row in enumerate(ds):
        if limit is not None and len(items) >= limit:
            break
        item = _map_musique_row(row, index=i)
        if item is not None:
            items.append(item)
    return items


def load_all(
    datasets: tuple[str, ...] = ("2wiki", "musique"),
    split: str = "validation",
    limit: int | None = None,
) -> Iterator[TwoHopItem]:
    """Convenience: iterate items from several datasets with one call."""
    loaders = {"2wiki": load_2wiki, "musique": load_musique}
    for name in datasets:
        yield from loaders[name](split=split, limit=limit)


# --- row mapping -------------------------------------------------------------
# NOTE: field names below reflect the common public schema of these datasets.
# Verify against the concrete Hub revision on first run and adjust if the loader
# raises KeyError — the mapping is intentionally the only dataset-coupled code.


def _map_2wiki_row(row: dict, index: int) -> TwoHopItem | None:
    rtype = row.get("type")
    if rtype not in {"bridge", "inference", "compositional"}:
        return None
    evidences = row.get("evidences") or []
    if len(evidences) < 2:
        return None
    # hop A: (head, rel_a, bridge); hop B: (bridge, rel_b, answer). The second
    # subject is the bridge again, so it is intentionally discarded.
    (h_subj, rel_a, bridge_obj), (_bridge_again, rel_b, ans_obj) = evidences[0], evidences[1]
    return TwoHopItem(
        item_id=f"2wiki-{row.get('_id', index)}",
        dataset="2wiki",
        question=row["question"],
        head=Entity(name=h_subj),
        bridge=Entity(name=bridge_obj),
        answer=Entity(name=str(row.get("answer", ans_obj))),
        sub_q_a=f"{rel_a.replace('_', ' ')} of {h_subj}?",
        sub_q_b=f"{rel_b.replace('_', ' ')} of {bridge_obj}?",
        reasoning_type=rtype,
    )


def _map_musique_row(row: dict, index: int) -> TwoHopItem | None:
    decomp = row.get("question_decomposition") or []
    if len(decomp) != 2:  # keep it strictly 2-hop
        return None
    hop_a, hop_b = decomp[0], decomp[1]
    bridge_name = hop_a.get("answer", "")
    return TwoHopItem(
        item_id=f"musique-{row.get('id', index)}",
        dataset="musique",
        question=row["question"],
        head=Entity(name=_head_from_musique(hop_a)),
        bridge=Entity(name=bridge_name),
        answer=Entity(name=str(row.get("answer", hop_b.get("answer", "")))),
        sub_q_a=hop_a.get("question"),
        sub_q_b=(hop_b.get("question") or "").replace("#1", bridge_name),
        reasoning_type="2hop",
    )


def _head_from_musique(hop_a: dict) -> str:
    """Best-effort head extraction from MuSiQue hop-A question text.

    MuSiQue hop-A questions name the head entity in-line. A precise extractor can
    be added later; for scaffold purposes the raw question stands in as the head
    surface handle and is refined during alias expansion.
    """
    return hop_a.get("question", "").strip("?")
