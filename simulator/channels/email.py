"""Email channel: SEND(A,B,m,t) -> DELIVER(B,m,t+delta). See docs/architecture.md section 9.

Two layers live here:
 - `send_event`/`delivery_event`: the legacy fact-relay events used by
   DiscreteEventScheduler (delivery = acquisition).
 - `Message`/`Mailbox`: the engine's rendered email (simulator/engine/
   simulation.py). Delivery only puts a message in the inbox; the recipient
   acquires its content when it READS it at a check-in, through its reader
   slot (docs/architecture.md Part 0, "email is written and read").
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from simulator.engine.events import Event


@dataclass
class Message:
    """One rendered email. `meta` carries the structured act fields a
    rule-mode reader may use (speech act, task, meeting): in rule mode
    understood = intended, so the reader is allowed to read them; an LLM
    reader works from subject and body only."""

    message_id: str
    act_id: str
    sender: str
    to: tuple[str, ...]
    cc: tuple[str, ...]
    subject: str
    body: str
    date: float
    thread_id: str
    in_reply_to: str | None = None  # parent Message-ID
    references: tuple[str, ...] = ()
    writer: str = "template"
    meta: dict = field(default_factory=dict)
    warmup: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class MailboxEntry:
    message_id: str
    folder: str  # inbox | sent
    delivered_at: float
    read_at: float | None = None


class Mailbox:
    """One agent's mailbox: what its own mail client would show."""

    def __init__(self, agent_id: str) -> None:
        self.agent_id = agent_id
        self.entries: list[MailboxEntry] = []
        self._index: dict[tuple[str, str], MailboxEntry] = {}

    def add(self, message_id: str, folder: str, at_time: float) -> MailboxEntry:
        entry = MailboxEntry(message_id, folder, at_time)
        self.entries.append(entry)
        self._index[(message_id, folder)] = entry
        return entry

    def entry(self, message_id: str, folder: str = "inbox") -> MailboxEntry | None:
        return self._index.get((message_id, folder))

    def unread(self) -> list[MailboxEntry]:
        return [e for e in self.entries if e.folder == "inbox" and e.read_at is None]

    def folder(self, name: str) -> list[MailboxEntry]:
        return [e for e in self.entries if e.folder == name]


def quote(text: str) -> str:
    return "\n".join("> " + line if line else ">" for line in text.splitlines())


def unquoted(text: str) -> str:
    """The message's own text, without quoted lines (a reply's or forward's
    quoted history is not asserted again by the person quoting it)."""
    return "\n".join(line for line in text.splitlines() if not line.lstrip().startswith(">"))


_QUOTE_HEADER = re.compile(r"^\s*-{3,}.*-{3,}\s*$", re.M)


def own_text(text: str) -> str:
    """The sender's own words: the body cut at the first quote header ('----- Original message -----',
    '----- On ..., X wrote -----', '----- Forwarded message -----') and without quoted lines."""
    m = _QUOTE_HEADER.search(text or "")
    return unquoted(text[: m.start()] if m else (text or "")).strip()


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
