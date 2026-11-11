"""Event: the atomic causal unit. See docs/architecture.md."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Event:
    event_id: str
    timestamp: float
    event_type: str
    actors: tuple[str, ...]
    affected_entities: tuple[str, ...]
    facts: tuple[str, ...]
    visibility: tuple[str, ...]
    causal_parent: str | None = None
    # "global" for the one thin global GameMaster, or an org/lab identifier
    # for an org-local sub-GM (simulator/engine/game_master.py). None for
    # every agent-caused event -- this field only ever distinguishes
    # exogenous-event *origin*, never who can see or act on the event.
    scope: str | None = None
    # Engine fields (simulator/engine/simulation.py): the channel an act or
    # transfer used, and the SemanticAct this event belongs to.
    channel: str | None = None
    act_id: str | None = None
