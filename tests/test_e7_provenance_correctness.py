"""Tests for E7 (docs/evaluation_design.md, PLAN.md Phase 6):
simulator/evaluation/provenance_correctness.py builds a real ProvenanceGraph
from a completed run and exercises has_live_support (survival of
independent support) against it for the first time -- previously only
proven standalone (tests/test_provenance_graph.py), never against an actual
scenario's event log.
"""

from __future__ import annotations

from tinytroupe.agent import TinyPerson

from simulator.agents.sim_person import SimPerson
from simulator.engine.events import Event
from simulator.engine.scheduler import DiscreteEventScheduler
from simulator.engine.world import WorldState
from simulator.epistemics.knowledge import KnowledgeLedger
from simulator.epistemics.validator import EpistemicValidator
from simulator.evaluation.provenance_correctness import (
    build_provenance_graph,
    check_survival_of_independent_support,
    first_acquisition_time,
)


def _independently_corroborated_scenario() -> tuple[WorldState, KnowledgeLedger, DiscreteEventScheduler]:
    """carol independently learns F1 from two unrelated sources: a direct
    report from alice at t=0, and a separate direct report from bob at
    t=5 -- two distinct events, same fact, same recipient, no shared cause."""
    TinyPerson.clear_agents()
    world = WorldState()
    ledger = KnowledgeLedger()
    validator = EpistemicValidator(ledger)
    agents = {aid: SimPerson(aid, aid.capitalize(), shares_with=[]) for aid in ("alice", "bob", "carol")}
    for aid in agents:
        world.register_agent(aid)
    world.add_claim("F1", "the merger talks are real")

    scheduler = DiscreteEventScheduler(world, ledger, validator, agents)
    scheduler.seed(
        Event(
            event_id="report-alice", timestamp=0.0, event_type="INDEPENDENT_REPORT",
            actors=("alice",), affected_entities=("carol",), facts=("F1",),
            visibility=("carol",), causal_parent=None,
        )
    )
    scheduler.seed(
        Event(
            event_id="report-bob", timestamp=5.0, event_type="INDEPENDENT_REPORT",
            actors=("bob",), affected_entities=("carol",), facts=("F1",),
            visibility=("carol",), causal_parent=None,
        )
    )
    return world, ledger, scheduler


def test_single_source_acquisition_has_exactly_one_parent_edge():
    world, ledger, scheduler = _independently_corroborated_scenario()
    scheduler.run(until=1.0)  # only report-alice has fired by t=1
    graph = build_provenance_graph(world)
    assert len(graph.parents("acq:carol:F1")) == 1


def test_independent_corroboration_gives_two_parent_edges():
    world, ledger, scheduler = _independently_corroborated_scenario()
    scheduler.run(until=10.0)  # both reports have fired
    graph = build_provenance_graph(world)
    parents = graph.parents("acq:carol:F1")
    assert len(parents) == 2
    sources = {p.source_id for p in parents}
    assert sources == {"obs:report-alice", "obs:report-bob"}


def test_survival_of_independent_support_after_invalidating_one_source():
    world, ledger, scheduler = _independently_corroborated_scenario()
    scheduler.run(until=10.0)
    graph = build_provenance_graph(world)

    check = check_survival_of_independent_support(
        graph, "carol", "F1", invalidated_event_ids=("report-alice",)
    )
    assert check.survives, "the still-valid report-bob path should keep the claim supported"


def test_support_does_not_survive_once_every_independent_path_is_cut():
    world, ledger, scheduler = _independently_corroborated_scenario()
    scheduler.run(until=10.0)
    graph = build_provenance_graph(world)

    check = check_survival_of_independent_support(
        graph, "carol", "F1", invalidated_event_ids=("report-alice", "report-bob")
    )
    assert not check.survives


def test_first_acquisition_time_matches_the_ledgers_own_first_acquisition_time():
    world, ledger, scheduler = _independently_corroborated_scenario()
    scheduler.run(until=10.0)

    ground_truth = first_acquisition_time(world, "carol", "F1")
    assert ground_truth == 0.0  # report-alice fired first

    provenance_record = ledger.provenance("carol", "F1")
    assert provenance_record is not None
    assert provenance_record.learned_at == ground_truth
