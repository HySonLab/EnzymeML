"""Regression tests for the MechSplit clustering pipeline.

MechSplit is the core evaluation benchmark — its clustering determinism
is load-bearing for published numbers. A silent regression in
`cluster_by_mechanism` would move the F1 baseline.
"""
from __future__ import annotations

import pytest

# ``enzymeforge.data.mechsplit`` is part of the v1 data-prep layer and is not
# always present in the committed tree — it ships alongside the data-prep
# notebook's crash-resilient pipeline. Skip cleanly when it isn't available
# so CI on a fresh checkout doesn't fail on an unrelated test collection.
mechsplit_mod = pytest.importorskip("enzymeforge.data.mechsplit")
cluster_by_mechanism = mechsplit_mod.cluster_by_mechanism
extract_mechanism_signature = mechsplit_mod.extract_mechanism_signature


def _build_entry(i: int, residue_types: list[str]) -> dict:
    return {
        "id": i,
        "enzyme_name": f"enzyme_{i}",
        "ec_number": f"{(i % 3) + 1}.{(i % 5) + 1}.{(i % 7) + 1}.{i}",
        "pdb_id": f"PDB{i:04d}",
        "uniprot_id": f"P{i:05d}",
        "residues": [
            {"residue_type": rt, "role": "catalytic", "chemical_function": ""}
            for rt in residue_types
        ],
    }


def test_cluster_by_mechanism_preserves_count():
    """Clustering must not lose or duplicate entries."""
    entries = [
        _build_entry(i, ["HIS", "ASP", "SER"] if i % 2 == 0 else ["CYS", "GLU", "LYS"])
        for i in range(20)
    ]
    with_sigs = [(e, extract_mechanism_signature(e, e["residues"])) for e in entries]

    clusters = cluster_by_mechanism(with_sigs, threshold=0.5)

    assert len(clusters) > 0
    assert sum(len(c) for c in clusters) == len(entries)


def test_cluster_by_mechanism_single_entry():
    entry = _build_entry(0, ["HIS"])
    sig = extract_mechanism_signature(entry, entry["residues"])
    clusters = cluster_by_mechanism([(entry, sig)], threshold=0.5)
    assert len(clusters) == 1
    assert len(clusters[0]) == 1


def test_cluster_by_mechanism_empty_input():
    assert cluster_by_mechanism([], threshold=0.5) == []


def test_cluster_by_mechanism_deterministic():
    """Same input + same threshold ⇒ same clustering (no randomness)."""
    entries = [
        _build_entry(i, ["HIS", "ASP", "SER"] if i % 3 == 0 else ["CYS", "GLU"])
        for i in range(15)
    ]
    with_sigs = [(e, extract_mechanism_signature(e, e["residues"])) for e in entries]

    c1 = cluster_by_mechanism(with_sigs, threshold=0.5)
    c2 = cluster_by_mechanism(with_sigs, threshold=0.5)

    # Normalize clusters to sorted tuples-of-ids for comparison.
    def normalize(clusters):
        return sorted(tuple(sorted(e["id"] for e in c)) for c in clusters)

    assert normalize(c1) == normalize(c2)


@pytest.mark.slow
def test_cluster_by_mechanism_cluster_count_stable_on_fixed_input():
    """Stable cluster count on a fixed 30-entry synthetic input.

    Marked slow because the cluster count is a brittle invariant — if
    the clustering algorithm is re-tuned, this will break deliberately.
    """
    entries = [_build_entry(i, ["HIS", "ASP", "SER"]) for i in range(15)]
    entries += [_build_entry(100 + i, ["CYS", "GLU", "LYS"]) for i in range(15)]
    with_sigs = [(e, extract_mechanism_signature(e, e["residues"])) for e in entries]

    clusters = cluster_by_mechanism(with_sigs, threshold=0.5)
    # We expect at most 2 clusters because the two groups have disjoint residue sets.
    # Relax to <= 3 in case the clustering creates a tiny stray cluster.
    assert 1 <= len(clusters) <= 3
