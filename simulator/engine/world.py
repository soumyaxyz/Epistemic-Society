"""WorldState W(t): objective ground truth, append-only. See docs/architecture.md."""

from __future__ import annotations

from dataclasses import dataclass, field

from simulator.engine.events import Event


@dataclass(frozen=True)
class Fact:
    fact_id: str
    content: str


class WorldState:
    def __init__(self) -> None:
        self.facts: dict[str, Fact] = {}
        self.agent_ids: set[str] = set()
        self.event_log: list[Event] = []

    def add_fact(self, fact_id: str, content: str) -> None:
        if fact_id in self.facts:
            raise ValueError(f"fact {fact_id} already exists in world state")
        self.facts[fact_id] = Fact(fact_id, content)

    def register_agent(self, agent_id: str) -> None:
        self.agent_ids.add(agent_id)

    def record(self, event: Event) -> None:
        self.event_log.append(event)
