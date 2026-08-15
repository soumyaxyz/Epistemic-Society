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
