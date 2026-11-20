"""Semantic acts: every communication on every channel, as a structured record.

Semantic communication layer:

    act = <sender, recipients, channel, speech act, intended claims,
           thread / reply-to refs, t>
          + per recipient: <understood claims, inferred claims, t_received>

Behavior, knowledge, obligations and the answer key all run on this record.
Email acts are additionally rendered to text (simulator/slots/writer.py) and
read back by each recipient (simulator/slots/reader.py); background channels
(call, meeting, chat, news, records) stay semantic only.

`claims` are asserted by the sender and go through Auth_Lambda's support
check; `refs` are mentioned without being asserted (the object of a question
or request) and need only acquaintance (validator.check_act).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

SPEECH_ACTS = (
    "inform", "request", "question", "answer", "propose", "accept", "decline", "acknowledge", "social",
)
# Read by a To: recipient, these create a commitment for that recipient.
OBLIGATING_ACTS = frozenset({"request", "question"})
# Sent in reply to an obligating act, these close the sender's commitment.
CLOSING_ACTS = frozenset({"answer", "decline", "inform"})
CHANNELS = ("email", "call", "meeting", "chat", "news", "records", "talk")
RENDERED_CHANNELS = frozenset({"email"})


@dataclass
class Reception:
    """What one recipient took from one act. For email this is filled when
    the recipient READS the message (t_read), not when it is delivered."""

    agent_id: str
    role: str = "to"  # to | cc | attendee | exposed
    t_received: float | None = None
    t_read: float | None = None
    understood: tuple[str, ...] = ()
    mentioned: tuple[str, ...] = ()
    inferred: tuple[str, ...] = ()
    perceived_act: str | None = None
    read_event: str | None = None


@dataclass
class SemanticAct:
    act_id: str
    sender: str
    to: tuple[str, ...]
    cc: tuple[str, ...] = ()
    channel: str = "email"
    speech_act: str = "inform"
    claims: tuple[str, ...] = ()
    refs: tuple[str, ...] = ()
    topics: tuple[str, ...] = ()
    category: str = "routine"
    thread_id: str | None = None
    in_reply_to: str | None = None  # act id this act answers
    forward_of: str | None = None  # act id this act forwards (quoted, not re-asserted)
    t: float | None = None
    # request payload: {"noun": str, "due": minutes | None, "effort": int}
    task: dict | None = None
    # propose payload: {"meeting_id": str, "start": minutes, "duration": minutes, "attendees": [...]}
    meeting: dict | None = None
    intent: str | None = None  # why the agent acted (routine_request, check_on, reply, ...)
    importance: float = 0.5
    status: str = "proposed"  # proposed | sent | rejected | dropped | missed
    message_id: str | None = None
    evidence: dict[str, list[str]] = field(default_factory=dict)
    receptions: dict[str, Reception] = field(default_factory=dict)
    note: str = ""
    # email timing (simulator/society/sending.py): t is when it was sent
    decided_at: float | None = None  # when the wish or obligation to write arose
    composed_at: float | None = None  # when it was written

    @property
    def recipients(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(self.to + self.cc))

    @property
    def has_fact_content(self) -> bool:
        return bool(self.claims)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["receptions"] = {k: asdict(v) for k, v in self.receptions.items()}
        return d
