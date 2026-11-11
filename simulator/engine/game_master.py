"""GameMaster: thin, scoped exogenous-event origination. See docs/architecture.md
Part 2, "Event origination: thin global GM + org-local sub-GMs".

Every fact in the codebase before this milestone entered because a scenario
author hand-wrote it into a DISCOVERIES-style list -- fine for a fixed small
scenario, not something that scales to long-horizon runs. A GameMaster's
only job is to originate events not caused by any agent (a funding cut gets
announced, a market shifts, an outage occurs). It is a new *event source*,
never a new authority in the pipeline:

- It never resolves what any agent perceives from *another agent's*
  communication -- that stays exactly where it already is, in the
  scheduler's deterministic visibility routing, unchanged.
- It never touches assertion authorization -- EpistemicValidator remains
  the sole authority, full stop.

An EXOGENOUS_EVENT is just another event, actors=() by construction, routed
through the identical visibility -> evidence -> authorization pipeline every
agent-caused event already goes through -- no scheduler/engine changes
beyond the event_type and the Event.scope field.

Org-local sub-GMs are peers, not a hierarchy. A Helios-scoped GameMaster and
a Nimbus-scoped GameMaster are two independent, unrelated event generators
feeding the same scheduler; neither arbitrates the other and neither shares
reasoning context that could leak one agent's private information into
another's observations. That absence of shared arbitration is what keeps
this from relocating (rather than avoiding) the Concordia Game Master
problem discussed in docs/architecture.md Part 3 -- bounding one omniscient
GM by splitting it into several only helps if the splits don't arbitrate
each other.
"""

from __future__ import annotations

from simulator.engine.events import Event
from simulator.engine.scheduler import DiscreteEventScheduler
from simulator.engine.world import WorldState


class GameMaster:
    """Deterministic exogenous-event source, scoped to `scope`.

    `scope` is `"global"` for the one thin global GM, or an org/lab
    identifier (e.g. `"helios-lab"`) for an org-local sub-GM. Two
    GameMasters with different scopes never reference or coordinate with
    each other -- each is just another caller of `scheduler.seed(...)`.
    """

    def __init__(self, scope: str, world: WorldState, scheduler: DiscreteEventScheduler) -> None:
        self.scope = scope
        self.world = world
        self.scheduler = scheduler

    def originate(
        self,
        event_id: str,
        timestamp: float,
        fact_id: str,
        content: str,
        visibility: tuple[str, ...],
        affected_entities: tuple[str, ...] = (),
    ) -> None:
        """Introduce a new world fact and the exogenous event announcing it.
        `visibility` is exactly like any other event's -- the agents who
        observe this event as of `timestamp`, decided by the scenario/GM
        the same way any other event's visibility is decided, not by any
        special exogenous-event privilege.
        """
        self.world.add_claim(fact_id, content, t_from=timestamp, e_origin=event_id)
        self.scheduler.seed(
            Event(
                event_id=event_id,
                timestamp=timestamp,
                event_type="EXOGENOUS_EVENT",
                actors=(),
                affected_entities=affected_entities,
                facts=(fact_id,),
                visibility=visibility,
                causal_parent=None,
                scope=self.scope,
            )
        )

    def originate_event(
        self,
        event_id: str,
        timestamp: float,
        claims: list[dict],
        visibility: tuple[str, ...] = (),
        affected_entities: tuple[str, ...] = (),
    ) -> list[str]:
        """Multi-claim exogenous event for the engine (simulator/engine/
        simulation.py): each claim dict is {id, content, **metadata}
        (topics, category, effect, protected, ...), registered true from
        `timestamp` with this event as origin. Direct witnesses in
        `visibility` perceive it at `timestamp`; everyone else learns of it
        only through channels (news, records, mail), which the caller
        schedules. Still no authority over perception or authorization."""
        add = getattr(self.scheduler, "add_claim", None)
        ids = []
        for spec in claims:
            spec = dict(spec)
            cid, content = spec.pop("id"), spec.pop("content")
            if add is not None:
                add(cid, content, t=timestamp, e_origin=event_id, **spec)
            else:
                self.world.add_claim(cid, content, t_from=timestamp, e_origin=event_id)
            ids.append(cid)
        self.scheduler.seed(
            Event(event_id=event_id, timestamp=timestamp, event_type="EXOGENOUS_EVENT", actors=(),
                  affected_entities=affected_entities, facts=tuple(ids), visibility=tuple(visibility),
                  causal_parent=None, scope=self.scope)
        )
        return ids
