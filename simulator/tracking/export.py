"""Tracked-agent export: D_observable vs G_ground_truth. See docs/architecture.md section 10.

Tracking is instrumentation, never simulation logic — every agent in this
milestone behaves identically; "tracked" only controls what a downstream
observer is allowed to see in D_observable.
"""

from __future__ import annotations

from simulator.engine.world import WorldState
from simulator.epistemics.knowledge import KnowledgeLedger


def observable_view(world: WorldState, tracked_agent_id: str, at_time: float) -> dict:
    """Everything a tracked agent's own inbox/sent view would show: only events
    where that agent appears in actors or affected_entities, nothing else."""
    visible_events = [
        {
            "event_id": e.event_id,
            "timestamp": e.timestamp,
            "event_type": e.event_type,
            "actors": e.actors,
            "affected_entities": e.affected_entities,
            "facts": e.facts,
        }
        for e in world.event_log
        if e.timestamp <= at_time
        and (tracked_agent_id in e.actors or tracked_agent_id in e.affected_entities)
    ]
    return {"agent_id": tracked_agent_id, "as_of": at_time, "events": visible_events}


def ground_truth_export(world: WorldState, ledger: KnowledgeLedger, at_time: float) -> dict:
    """The omniscient simulator record: complete event log + every agent's
    H_i(t) (raw acquisition) and K_i*(t) (derived factive knowledge --
    docs/architecture.md Part 1). The two coincide today for every existing
    scenario (nothing yet asserts a false or later-retracted claim), but
    they're exported separately since that coincidence is a property of
    current scenario content, not a guarantee this export should encode."""
    return {
        "as_of": at_time,
        "facts": {fid: f.content for fid, f in world.claims.items()},
        "event_log": [
            {
                "event_id": e.event_id,
                "timestamp": e.timestamp,
                "event_type": e.event_type,
                "actors": e.actors,
                "affected_entities": e.affected_entities,
                "facts": e.facts,
                "visibility": e.visibility,
                "causal_parent": e.causal_parent,
            }
            for e in world.event_log
        ],
        "acquisition_states": {
            agent_id: sorted(ledger.H(agent_id, at_time)) for agent_id in world.agent_ids
        },
        "factive_knowledge_states": {
            agent_id: sorted(ledger.K_star(agent_id, at_time, world)) for agent_id in world.agent_ids
        },
    }
