"""E7 evaluation: provenance and counterfactual correctness
(docs/evaluation_design.md E7, PLAN.md Phase 6). Builds a ProvenanceGraph
(simulator/epistemics/provenance_graph.py) directly from a completed run's
world.event_log, rather than wiring it live into
DiscreteEventScheduler._process, and that choice is deliberate, not a
shortcut:

KnowledgeLedger dedups to first-acquisition only (KnowledgeLedger.observe is
only called when `not self.ledger.knows(...)` -- see scheduler.py's
_process) -- a second, independent event delivering the same fact to an
agent who already has it produces no second KnowledgeRecord. That's correct
for H_i(t) (acquisition is binary: you have evidence or you don't, the
ledger isn't trying to count sources) but it would silently erase exactly
the multi-parent corroboration E7 needs to test, if this evaluator sourced
provenance from the ledger. world.event_log has no such dedup -- every event
that ever delivered a fact to an agent is still there, regardless of what
the ledger chose to record -- so building the graph from event_log directly
captures the complete provenance picture without touching the live
acquisition/dedup path at all (lower risk: zero behavior change to the
already-tested scheduler, no new engine coupling for the many existing
tests that never construct multi-source scenarios to depend on).

Node scheme: one "observation" node per event; one "acquisition" node per
(agent_id, fact_id) pair, with one "observed" edge per event that actually
delivered that fact to that agent -- multiple edges exactly when multiple
independent events did.

Gap against the manuscript's full E7: built here are provenance-graph
construction, survival-of-independent-support (has_live_support, already
implemented and tested standalone in provenance_graph.py -- this module is
what actually exercises it against a real run for the first time), and
first-acquisition-time accuracy. Not built: provenance-graph edit distance
(no reference/ground-truth graph structure is specified anywhere to diff
against -- inventing one without a concrete target would be exactly the
kind of premature abstraction this codebase avoids), causal-descendant
precision, and the exact-replay/structural-determinism check (a property of
the scheduler's own determinism, not of this graph).
"""

from __future__ import annotations

from dataclasses import dataclass

from simulator.engine.world import WorldState
from simulator.epistemics.provenance_graph import ProvenanceGraph


def build_provenance_graph(world: WorldState) -> ProvenanceGraph:
    graph = ProvenanceGraph()
    acquisition_nodes: set[str] = set()

    for event in world.event_log:
        obs_node = f"obs:{event.event_id}"
        graph.add_node(obs_node, "observation")
        for agent_id in event.visibility:
            for fact_id in event.facts:
                acq_node = f"acq:{agent_id}:{fact_id}"
                if acq_node not in acquisition_nodes:
                    graph.add_node(acq_node, "acquisition")
                    acquisition_nodes.add(acq_node)
                graph.add_edge("observed", source_id=obs_node, target_id=acq_node)

    return graph


@dataclass(frozen=True)
class SurvivalCheck:
    agent_id: str
    fact_id: str
    invalidated_event_ids: tuple[str, ...]
    survives: bool


def check_survival_of_independent_support(
    graph: ProvenanceGraph,
    agent_id: str,
    fact_id: str,
    invalidated_event_ids: tuple[str, ...],
) -> SurvivalCheck:
    """Invalidate the named events' observation nodes (simulating e.g. a
    retraction reaching one source, or a channel being severed) and check
    whether (agent_id, fact_id)'s acquisition node still has live support --
    E7's actual claim: a node with two independent parent paths stays
    supported after only one is cut."""
    for event_id in invalidated_event_ids:
        graph.invalidate(f"obs:{event_id}")
    survives = graph.has_live_support(f"acq:{agent_id}:{fact_id}")
    return SurvivalCheck(agent_id, fact_id, invalidated_event_ids, survives)


def first_acquisition_time(world: WorldState, agent_id: str, fact_id: str) -> float | None:
    """Ground-truth first-acquisition time straight from event_log: the
    earliest event that both named fact_id and included agent_id in
    visibility. Compared against KnowledgeLedger.H's own first-acquisition
    time in tests to prove the graph and the live ledger agree on *when*,
    even though the graph alone captures *how many independent ways*."""
    candidates = [
        e.timestamp for e in world.event_log if agent_id in e.visibility and fact_id in e.facts
    ]
    return min(candidates) if candidates else None
