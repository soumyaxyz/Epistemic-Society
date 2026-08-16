"""Tests for ProvenanceGraph (PLAN.md Phase 4.5, docs/architecture.md Part 1
"Provenance as a typed DAG"). The central thing to prove: multi-parent
corroboration survives losing one parent -- "survival of independent
support" (E7, docs/evaluation_design.md), which a single-`source_event`
string could never represent.
"""

from __future__ import annotations

import pytest

from simulator.epistemics.provenance_graph import ProvenanceGraph


def test_root_node_has_live_support_by_default():
    g = ProvenanceGraph()
    g.add_node("obs-1", "observation")
    assert g.has_live_support("obs-1")


def test_invalidated_root_node_has_no_live_support():
    g = ProvenanceGraph()
    g.add_node("obs-1", "observation")
    g.invalidate("obs-1")
    assert not g.has_live_support("obs-1")


def test_single_parent_path_loses_support_when_parent_invalidated():
    g = ProvenanceGraph()
    g.add_node("obs-1", "observation")
    g.add_node("acq-1", "acquisition")
    g.add_edge("observed", source_id="obs-1", target_id="acq-1")
    assert g.has_live_support("acq-1")

    g.invalidate("obs-1")
    assert not g.has_live_support("acq-1")


def test_independent_corroboration_survives_one_parent_being_invalidated():
    """The actual E7 proof point: Bob's belief in a claim is supported by
    two independent sources (alice's testimony and a separate record
    access). Retracting alice's testimony must not remove Bob's support,
    since the record-access path still independently holds."""
    g = ProvenanceGraph()
    g.add_node("testimony-alice", "observation")
    g.add_node("record-access", "observation")
    g.add_node("belief-bob", "belief")
    g.add_edge("observed", source_id="testimony-alice", target_id="belief-bob")
    g.add_edge("derived", source_id="record-access", target_id="belief-bob")

    assert g.has_live_support("belief-bob")
    g.invalidate("testimony-alice")
    assert g.has_live_support("belief-bob")  # still corroborated independently

    g.invalidate("record-access")
    assert not g.has_live_support("belief-bob")  # now both parents are gone


def test_invalidating_a_node_does_not_delete_its_edges():
    g = ProvenanceGraph()
    g.add_node("obs-1", "observation")
    g.add_node("acq-1", "acquisition")
    g.add_edge("observed", source_id="obs-1", target_id="acq-1")
    g.invalidate("obs-1")
    assert g.parents("acq-1") != []  # provenance is never erased


def test_duplicate_node_id_raises():
    g = ProvenanceGraph()
    g.add_node("obs-1", "observation")
    with pytest.raises(ValueError, match="already exists"):
        g.add_node("obs-1", "observation")


def test_edge_to_or_from_unknown_node_raises():
    g = ProvenanceGraph()
    g.add_node("obs-1", "observation")
    with pytest.raises(ValueError, match="unknown"):
        g.add_edge("observed", source_id="obs-1", target_id="nonexistent")
    with pytest.raises(ValueError, match="unknown"):
        g.add_edge("observed", source_id="nonexistent", target_id="obs-1")


def test_invalidating_unknown_node_raises():
    g = ProvenanceGraph()
    with pytest.raises(ValueError, match="unknown"):
        g.invalidate("nonexistent")


def test_parents_returns_typed_edges():
    g = ProvenanceGraph()
    g.add_node("world-v1", "world_version")
    g.add_node("assertion-1", "assertion")
    g.add_edge("caused", source_id="world-v1", target_id="assertion-1")
    [edge] = g.parents("assertion-1")
    assert edge.edge_type == "caused"
    assert edge.source_id == "world-v1"
    assert edge.target_id == "assertion-1"


def test_diamond_shared_ancestor_does_not_infinite_loop():
    """A -> B -> D and A -> C -> D: D has two parents that both trace back
    to the same root A. Must terminate and report support correctly rather
    than looping forever on the shared ancestor."""
    g = ProvenanceGraph()
    for node_id in ("a", "b", "c", "d"):
        g.add_node(node_id, "observation")
    g.add_edge("derived", source_id="a", target_id="b")
    g.add_edge("derived", source_id="a", target_id="c")
    g.add_edge("derived", source_id="b", target_id="d")
    g.add_edge("derived", source_id="c", target_id="d")

    assert g.has_live_support("d")
    g.invalidate("a")
    assert not g.has_live_support("d")  # both paths die at the shared root
