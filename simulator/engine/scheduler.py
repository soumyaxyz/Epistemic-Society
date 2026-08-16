"""DiscreteEventScheduler: SimPy Environment, wrapped not reimplemented.

See docs/architecture.md "Scheduler: SimPy, not a hand-rolled priority queue".
Pops events at their timestamp, updates WorldState, routes observations to the
KnowledgeLedger, activates affected agents, validates their proposed actions
through the EpistemicValidator, and schedules whatever follow-on events those
actions produce (currently: email send/delivery). Also owns the Trigger
registry (simulator/engine/trigger.py) -- checked once per processed event,
alongside the existing per-agent decide() activation, but never entering that
activation loop itself: a Trigger has no decide(), no discretion.
"""

from __future__ import annotations

import itertools
from collections import defaultdict

import simpy

from simulator.agents.sim_person import SimPerson
from simulator.channels.email import delivery_event, send_event
from simulator.engine.events import Event
from simulator.engine.trigger import Trigger
from simulator.engine.world import WorldState
from simulator.epistemics.knowledge import KnowledgeLedger
from simulator.epistemics.provenance import KnowledgeRecord
from simulator.epistemics.validator import EpistemicValidator


class DiscreteEventScheduler:
    def __init__(
        self,
        world: WorldState,
        ledger: KnowledgeLedger,
        validator: EpistemicValidator,
        agents: dict[str, SimPerson],
    ) -> None:
        self.env = simpy.Environment()
        self.world = world
        self.ledger = ledger
        self.validator = validator
        self.agents = agents
        self._ids = itertools.count()
        # Every UNPARSEABLE_DISCLOSURE proposal (simulator/agents/sim_person.py):
        # an agent attempted to disclose something but no fact ID could be
        # extracted from it. Logged here so that case stays distinguishable
        # from "the agent chose not to disclose" (docs/architecture.md's
        # "Certified vs. natural rendering" gap) instead of both looking
        # like zero events.
        self.dropped_proposals: list[dict] = []
        # actor_type for Auth_Lambda, per agent_id (docs/architecture.md's
        # actor taxonomy). Seeded from each real agent object's own
        # actor_type (SimPerson.actor_type = "human"); automated identities
        # have no agent object at all (see register_automated_actor) so they
        # exist only as an entry here plus a world.agent_ids registration.
        self.actor_types: dict[str, str] = {
            aid: getattr(agent, "actor_type", "human") for aid, agent in agents.items()
        }
        self.triggers: list[Trigger] = []

    def register_automated_actor(self, agent_id: str) -> None:
        """Register a bare actor_type="automated" identity: enough for it to
        accumulate H_i(t) evidence and be checked by Auth_Lambda like anyone
        else, but with no decide() and no entry in self.agents -- it is
        never activated by the per-agent loop in _process, exactly because
        it has no discretion to exercise. Realizes docs/architecture.md's
        A_automated without a new actor class; see simulator/engine/trigger.py."""
        self.world.register_agent(agent_id)
        self.actor_types[agent_id] = "automated"

    def register_trigger(self, trigger: Trigger) -> None:
        self.triggers.append(trigger)

    def _next_id(self, prefix: str) -> str:
        return f"{prefix}-{next(self._ids)}"

    def seed(self, event: Event) -> None:
        """Schedule an event that originates the simulation (e.g. a fact discovery)."""
        self.env.process(self._run_at(event))

    def _run_at(self, event: Event):
        if event.timestamp > self.env.now:
            yield self.env.timeout(event.timestamp - self.env.now)
        self._process(event)

    def _process(self, event: Event) -> None:
        self.world.record(event)
        newly_known: dict[str, set[str]] = defaultdict(set)
        for agent_id in event.visibility:
            for fact_id in event.facts:
                if self.ledger.knows(agent_id, fact_id, event.timestamp):
                    continue  # already known as of this instant; not a new observation
                self.ledger.observe(
                    KnowledgeRecord(
                        agent_id=agent_id,
                        fact_id=fact_id,
                        learned_at=event.timestamp,
                        source_event=event.event_id,
                        source_agent=event.actors[0] if event.actors else None,
                        mode=self._acquisition_mode(agent_id, event),
                    )
                )
                newly_known[agent_id].add(fact_id)

        for agent_id, facts in newly_known.items():
            agent = self.agents.get(agent_id)
            if agent is None:
                continue
            for action in agent.decide(facts, event.timestamp):
                self.dispatch_action(agent_id, action, event.timestamp, event.event_id)

        # Triggers (simulator/engine/trigger.py) are not actors and never go
        # through the per-agent decide() loop above -- checked here, once per
        # processed event, at that event's own timestamp.
        for trigger in self.triggers:
            trigger.maybe_fire(self, self.world, self.ledger, event.timestamp)

    @staticmethod
    def _acquisition_mode(agent_id: str, event: Event) -> str:
        """How agent_id came to acquire this event's claims. No source actor
        at all (GameMaster-originated, actors=()) is direct perception of an
        exogenous occurrence, not testimony -- there's no one testifying.
        Otherwise: the agent caused the event itself (its own send, its own
        discovery) is perception; observing another actor's action (e.g. a
        recipient's delivery) is testimony. See docs/architecture.md Part 1's
        mode field: (direct perception | testimony | record access |
        derivation) -- record_access/derivation aren't produced by anything
        built yet."""
        if not event.actors or agent_id in event.actors:
            return "perception"
        return "testimony"

    def dispatch_action(
        self, agent_id: str, action: dict, at_time: float, causal_parent: str
    ) -> None:
        """Validate and enact one proposed action from agent_id -- a human's
        decide()-produced proposal (called from _process above), or a
        Trigger's effect acting on behalf of an automated identity (called
        from simulator/engine/trigger.py-owned closures). Public because
        Triggers are a legitimate second caller, not an internal-only detail
        of the per-agent activation loop."""
        if action["type"] == "UNPARSEABLE_DISCLOSURE":
            self.dropped_proposals.append(
                {
                    "agent_id": agent_id,
                    "recipient": action["recipient"],
                    "raw_content": action["raw_content"],
                    "at_time": at_time,
                    "causal_parent": causal_parent,
                }
            )
            return
        if action["type"] != "SEND_MESSAGE":
            raise NotImplementedError(f"action type {action['type']!r} not wired yet")

        claimed = set(action["claimed_facts"])
        actor_type = self.actor_types.get(agent_id, "human")
        # The mechanical guarantee (docs/architecture.md section 8): reject
        # before an event is ever created if claimed facts aren't in K_i(t)
        # (or B_i(t), per the actor_type-specific Auth_Lambda policy).
        self.validator.validate_or_reject(agent_id, claimed, at_time, actor_type=actor_type)

        sent = send_event(
            event_id=self._next_id("send"),
            sender=agent_id,
            recipient=action["recipient"],
            claimed_facts=action["claimed_facts"],
            at_time=at_time,
            causal_parent=causal_parent,
        )
        self._process(sent)  # sender's own observation of having sent it

        delivered = delivery_event(
            event_id=self._next_id("deliver"), sent=sent, delay=action["delay"]
        )
        self.env.process(self._run_at(delivered))

    def run(self, until: float) -> None:
        self.env.run(until=until)
