"""DiscreteEventScheduler: SimPy Environment, wrapped not reimplemented.

See docs/architecture.md "Scheduler: SimPy, not a hand-rolled priority queue".
Pops events at their timestamp, updates WorldState, routes observations to the
KnowledgeLedger, activates affected agents, validates their proposed actions
through the EpistemicValidator, and schedules whatever follow-on events those
actions produce (currently: email send/delivery).
"""

from __future__ import annotations

import itertools
from collections import defaultdict

import simpy

from simulator.agents.sim_person import SimPerson
from simulator.channels.email import delivery_event, send_event
from simulator.engine.events import Event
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
                self._handle_action(agent_id, action, event.timestamp, event.event_id)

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

    def _handle_action(
        self, agent_id: str, action: dict, at_time: float, causal_parent: str
    ) -> None:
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
        # The mechanical guarantee (docs/architecture.md section 8): reject
        # before an event is ever created if claimed facts aren't in K_i(t).
        self.validator.validate_or_reject(agent_id, claimed, at_time)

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
