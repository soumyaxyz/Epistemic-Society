"""Email channel: SEND(A,B,m,t) -> DELIVER(B,m,t+delta). See docs/architecture.md section 9."""

from __future__ import annotations

from simulator.engine.events import Event


def send_event(
    event_id: str, sender: str, recipient: str, claimed_facts: list[str], at_time: float,
    causal_parent: str | None,
) -> Event:
    return Event(
        event_id=event_id,
        timestamp=at_time,
        event_type="EMAIL_SENT",
        actors=(sender,),
        affected_entities=(recipient,),
        facts=tuple(claimed_facts),
        visibility=(sender,),
        causal_parent=causal_parent,
    )


def delivery_event(event_id: str, sent: Event, delay: float) -> Event:
    recipient = sent.affected_entities[0]
    return Event(
        event_id=event_id,
        timestamp=sent.timestamp + delay,
        event_type="EMAIL_DELIVERED",
        actors=sent.actors,
        affected_entities=(recipient,),
        facts=sent.facts,
        visibility=(recipient,),
        causal_parent=sent.event_id,
    )
