"""Background channels: call, meeting, chat, news/media, records. Semantic only.

docs/architecture.md Part 0, "Channels". Rules every channel here follows:
 1. every transfer is an event in the world log and an acquisition in H_i(t)
    with its channel and mode (perception, testimony, record access);
 2. every agent-to-agent transfer went through Auth_Lambda (Simulation.submit)
    before it reaches a channel; news has no agent sender (exogenous only);
 3. no text and no LLM call: understood claims come from a `MeaningModel`
    over the act (default identity: understood = intended). These channels
    are untracked; a noisy meaning model is the channel's noise, and what an
    agent takes away from it is an ordinary proposition it holds (D3, D4);
 4. availability rules: a call needs the callee available (else it is a
    missed call and the caller falls back to email); a meeting reaches only
    attendees present at its start; chat waits for the next check-in (a
    working recipient gets a quick notification); news reaches exposed
    agents with a lag and only while awake (severe news wakes them).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field, replace

from simulator.engine.acts import OBLIGATING_ACTS, Reception, SemanticAct
from simulator.engine.events import Event
from simulator.slots.reader import ReadResult


class MeaningModel:
    """Understood = intended."""

    name = "identity"

    def understand(self, sim, agent_id: str, act: SemanticAct) -> tuple[list[str], list[tuple[str | None, str]]]:
        return list(act.claims), []


class NoisyMeaning(MeaningModel):
    """Channel noise: each claim is heard distorted with probability p (seeded per act/agent)."""

    def __init__(self, p: float = 0.05, seed: int = 0) -> None:
        self.p, self.seed = p, seed
        self.name = f"noisy({p})"

    def understand(self, sim, agent_id, act):
        from simulator.slots.reader import distort_text
        rng = random.Random(f"{self.seed}:{agent_id}:{act.act_id}")
        ok, heard = [], []
        for c in act.claims:
            if rng.random() < self.p:
                heard.append((c, distort_text(sim.claim_text(c), rng)))
            else:
                ok.append(c)
        return ok, heard


class _Channel:
    name = "channel"

    def __init__(self, meaning: MeaningModel | None = None) -> None:
        self.meaning = meaning or MeaningModel()

    def receive(self, sim, agent_id: str, act: SemanticAct, *, role: str = "to", mode: str = "testimony",
                obligate: bool = True) -> ReadResult:
        t = sim.env.now
        understood, heard = self.meaning.understand(sim, agent_id, act)
        ev = sim.nid(f"rx.{self.name}", agent_id)
        sim.world.record(Event(ev, t, f"{self.name.upper()}_RECEIVED", (agent_id,), (act.sender,),
                               tuple(understood), (agent_id,), causal_parent=f"act.{act.act_id}", channel=self.name,
                               act_id=act.act_id))
        sim._pnode(ev, "observation")
        sim._pedge("delivered", act.act_id, ev)
        recs = []
        for c in understood:
            if c in sim.world.claims:
                recs.append(sim.acquire(agent_id, c, t, source_event=ev, mode=mode, channel=self.name,
                                        source_agent=act.sender, artifact=act.act_id, parents=(act.act_id,)).record_id)
        heard_ids = []
        for about, content in heard:
            cid = sim.register_reading(agent_id, about, content, t, ev, act)
            heard_ids.append(cid)
            sim.acquire(agent_id, cid, t, source_event=ev, mode=mode, channel=self.name, source_agent=act.sender,
                        artifact=act.act_id, parents=(act.act_id,))
        inferred = []
        for c in understood:
            for d in sim.implicatures.get(c, []):
                if d in sim.world.claims and d not in understood and d not in inferred:
                    sim.acquire(agent_id, d, t, source_event=ev, mode="derivation", channel=self.name,
                                artifact=act.act_id, parents=tuple(recs) or (act.act_id,))
                    inferred.append(d)
        rec = act.receptions.setdefault(agent_id, Reception(agent_id, role=role))
        rec.t_received = rec.t_received or t
        rec.t_read, rec.read_event = t, ev
        rec.understood, rec.inferred = (*understood, *heard_ids), tuple(inferred)
        rec.mentioned = tuple(act.refs)
        rec.perceived_act = act.speech_act
        res = ReadResult(understood=list(understood), mentioned=list(act.refs), inferred=inferred, other=heard,
                         perceived_act=act.speech_act, task=act.task, meeting=act.meeting, reader=self.meaning.name)
        if obligate:
            sim._obligations_on_read(agent_id, act, res, ev, role, act.act_id)
        if act.sender in sim.mailboxes:
            sim.address_book[agent_id].add(act.sender)
            if self.name == "call":
                sim.phone_book[agent_id].add(act.sender)
        return res

    def on_checkin(self, sim, runtime, t: float, mode: str) -> None:
        return None


class ChatChannel(_Channel):
    name = "chat"

    def __init__(self, meaning=None, delay: float = 0.2) -> None:
        super().__init__(meaning)
        self.delay = delay

    def transmit(self, sim, act: SemanticAct) -> None:
        t = act.t
        for r in act.recipients:
            act.receptions[r] = Reception(r, role="to" if r in act.to else "cc")
        sim.at(t + self.delay, lambda: self._deliver(sim, act))

    def _deliver(self, sim, act: SemanticAct) -> None:
        t = sim.env.now
        for r in act.recipients:
            if r not in sim.mailboxes:
                continue
            sim.chat_unread[r][act.act_id] = t
            act.receptions[r].t_received = t
            rt = sim.runtimes.get(r)
            if rt is not None and rt.mode(t) == "working":
                rng = random.Random(f"{sim.run_seed}:chat:{act.act_id}:{r}")
                sim.at(t + rng.uniform(2, 10), lambda rt=rt: rt.interrupt("chat notification"))

    def read(self, sim, agent_id: str, act_id: str) -> ReadResult | None:
        if sim.chat_unread[agent_id].pop(act_id, None) is None:
            return None
        act = sim.acts[act_id]
        role = act.receptions.get(agent_id, Reception(agent_id)).role
        return self.receive(sim, agent_id, act, role=role)


class CallChannel(_Channel):
    name = "call"

    def __init__(self, meaning=None) -> None:
        super().__init__(meaning)
        self.log: list[dict] = []

    @staticmethod
    def available(sim, callee: str, caller: str, importance: float, t: float) -> bool:
        rt = sim.runtimes.get(callee)
        if rt is None:
            return False
        mode = rt.mode(t)
        if mode == "working":
            return True
        if mode == "off_hours":
            return rt.p.tie(caller) >= 0.5 or importance >= 0.6
        return importance >= 0.9  # an emergency call wakes you

    def transmit(self, sim, act: SemanticAct) -> None:
        t = act.t
        callee = act.to[0]
        rng = random.Random(f"{sim.run_seed}:call:{act.act_id}")
        if act.intent != "in_call" and not self.available(sim, callee, act.sender, act.importance, t):
            act.status = "missed"
            self.log.append({"act_id": act.act_id, "caller": act.sender, "callee": callee, "t": t, "answered": False})
            rt = sim.runtimes.get(act.sender)
            if rt is not None:  # fall back to email with the same content
                rt.send(act.to, act.speech_act, claims=act.claims, refs=act.refs, topics=act.topics,
                        category=act.category, task=act.task, intent=(act.intent or "") + ":after_missed_call",
                        importance=act.importance)
            return
        if act.intent != "in_call":
            self.log.append({"act_id": act.act_id, "caller": act.sender, "callee": callee, "t": t, "answered": True,
                             "minutes": round(rng.uniform(4, 20), 1)})
        for r in act.to:
            self.receive(sim, r, act, role="to", obligate=act.intent != "in_call")
        if act.intent == "in_call":
            return
        rt = sim.runtimes.get(callee)
        if rt is None:
            return
        # The callee responds within the call.
        if act.speech_act == "question":
            claims = rt.select_claims(act.topics, t, exclude_source=act.sender, k=2)
            rt.send([act.sender], "answer", claims=claims, topics=act.topics, category=act.category,
                    in_reply_to=act.act_id, channel="call", intent="in_call")
        elif act.speech_act in ("request", "propose"):
            rt.send([act.sender], "accept", topics=act.topics, category=act.category, in_reply_to=act.act_id,
                    channel="call", intent="in_call")
        elif act.claims or act.speech_act == "social":
            rt.send([act.sender], "acknowledge" if act.claims else "social", topics=act.topics,
                    category=act.category, in_reply_to=act.act_id, channel="call", intent="in_call")


@dataclass
class Meeting:
    meeting_id: str
    organizer: str
    invitees: list[str]
    start: float
    duration: float
    topics: tuple[str, ...]
    accepted: set[str] = field(default_factory=set)
    attended: list[str] = field(default_factory=list)
    held: bool | None = None
    recurring_id: str | None = None
    claim: str | None = None


class MeetingChannel(_Channel):
    name = "meeting"

    def __init__(self, meaning=None) -> None:
        super().__init__(meaning)
        self.meetings: dict[str, Meeting] = {}

    def propose(self, sim, rt, to: list[str], *, topics, t: float) -> Meeting | None:
        start = rt._due_in_days(t, rt.rng.choice([1, 1, 2, 3]), hour=rt.rng.choice([10, 11, 14, 15]))
        topic = (topics[0] if topics else "planning").replace("_", " ")
        mid = sim.nid("mtg", rt.id)
        cid = sim.originate(rt.id, f"{rt.p.name} scheduled a meeting on {topic} for "
                                   f"{sim.calendar.describe(start, rt.p.schedule.tz)}", kind="meeting",
                            topics=tuple(topics))
        m = Meeting(mid, rt.id, list(to), start, rt.rng.choice([30.0, 30.0, 60.0]), tuple(topics), {rt.id}, claim=cid)
        self.meetings[mid] = m
        act = rt.send(to, "propose", claims=(cid,), topics=topics, intent="schedule_meeting",
                      meeting={"meeting_id": mid, "start": start, "duration": m.duration, "attendees": [rt.id, *to]})
        if act is None:
            del self.meetings[mid]
            return None
        sim.at(start, lambda: self._hold(sim, mid))
        return m

    def schedule(self, sim, organizer: str, invitees: list[str], start: float, *, topics=(), duration: float = 30.0,
                 recurring_id: str | None = None) -> Meeting:
        """A standing meeting (from the scenario): everyone is expected, no RSVP."""
        mid = sim.nid("mtg", organizer)
        m = Meeting(mid, organizer, list(invitees), start, duration, tuple(topics), {organizer, *invitees},
                    recurring_id=recurring_id)
        self.meetings[mid] = m
        sim.at(start, lambda: self._hold(sim, mid))
        return m

    def rsvp(self, sim, meeting_id: str | None, agent_id: str, ok: bool) -> None:
        m = self.meetings.get(meeting_id or "")
        if m is not None and ok:
            m.accepted.add(agent_id)

    def _present(self, sim, agents, t: float) -> list[str]:
        return [a for a in agents if a in sim.runtimes and sim.runtimes[a].mode(t) != "unavailable"]

    def _hold(self, sim, meeting_id: str) -> None:
        m = self.meetings[meeting_id]
        t = sim.env.now
        present = self._present(sim, sorted(m.accepted), t)
        m.attended = present
        m.held = len(present) >= 2
        sim.world.record(Event(f"meeting.{meeting_id}", t, "MEETING_HELD" if m.held else "MEETING_CANCELLED",
                               tuple(present), tuple(m.invitees), (), tuple(present), channel="meeting"))
        if m.held:
            self._discuss(sim, present, m.topics, "routine")

    def hold(self, sim, organizer: str, others: list[str], *, topics=(), category: str = "routine",
             purpose: str = "") -> list[str]:
        """An ad-hoc meeting right now (an appointment, a hallway chat)."""
        present = self._present(sim, [organizer, *others], sim.env.now)
        if len(present) >= 2:
            self._discuss(sim, present, tuple(topics), category)
        return present

    def _discuss(self, sim, present: list[str], topics, category: str) -> None:
        t = sim.env.now
        for a in present:
            rt = sim.runtimes[a]
            others = [o for o in present if o != a]
            claims = rt.select_claims(topics, t, k=2, recent_min=7 * 1440) if topics else ()
            act = SemanticAct(act_id=sim.nid("act", a), sender=a, to=tuple(others), channel="meeting",
                              speech_act="inform" if claims else "social", claims=claims, topics=tuple(topics),
                              category=category, intent="meeting")
            sim.submit(act)

    def transmit(self, sim, act: SemanticAct) -> None:
        for r in act.to:
            if r in sim.mailboxes:
                self.receive(sim, r, act, role="attendee", obligate=act.speech_act in OBLIGATING_ACTS)


class NewsChannel(_Channel):
    """World -> exposed agents. Exposure = reach x media habit x closeness of
    the story to the agent; lag shorter for severe news; perceived only while
    awake unless severe (>= 0.8). Per (event, agent) seeded streams."""

    name = "news"

    def __init__(self, meaning=None) -> None:
        super().__init__(meaning)
        self.pending: dict[str, list[tuple[str, tuple[str, ...], float]]] = {}
        self.log: list[dict] = []

    def broadcast(self, sim, event_id: str, claims, *, severity: float = 0.3, topics=(), places=(), reach: float = 1.0,
                  scope: str = "world") -> None:
        t0 = sim.env.now
        sim.world.record(Event(event_id, t0, "NEWS_PUBLISHED", (), (), tuple(claims), (), scope="global",
                               channel="news"))
        sim._pnode(event_id, "observation")
        for c in claims:
            sim._pedge("caused", sim._wnode(c), event_id)
        for agent_id, rt in sim.runtimes.items():
            p = rt.p
            close = max(p.concern_overlap(topics), 1.0 if set(places) & set(p.ties_places) else 0.0,
                        1.0 if p.city and p.city in places else 0.0)
            expo = min(1.0, reach * p.traits.media_habit * (0.35 + 0.65 * close) * (1.5 if severity >= 0.8 else 1.0))
            rng = random.Random(f"{sim.run_seed}:news:{event_id}:{agent_id}")
            if rng.random() >= expo:
                continue
            mean = 60.0 if severity >= 0.8 else 360.0 * (1.3 - expo)
            lag = rng.expovariate(1.0 / mean)
            self.log.append({"event": event_id, "agent": agent_id, "exposure": round(expo, 3), "lag_min": round(lag, 1)})
            sim.at(t0 + lag, lambda a=agent_id: self._expose(sim, a, event_id, tuple(claims), severity))

    def _expose(self, sim, agent_id: str, event_id: str, claims, severity: float) -> None:
        rt = sim.runtimes[agent_id]
        t = sim.env.now
        if rt.mode(t) == "unavailable" and severity < 0.8:
            self.pending.setdefault(agent_id, []).append((event_id, claims, severity))
            return
        self._perceive(sim, agent_id, event_id, claims)

    def _perceive(self, sim, agent_id: str, event_id: str, claims) -> None:
        t = sim.env.now
        for c in claims:
            sim.acquire(agent_id, c, t, source_event=event_id, mode="perception", channel="news", parents=(event_id,))

    def on_checkin(self, sim, runtime, t: float, mode: str) -> None:
        if mode != "unavailable":
            for event_id, claims, _sev in self.pending.pop(runtime.id, []):
                self._perceive(sim, runtime.id, event_id, claims)


class RecordsChannel(_Channel):
    """Institutional records and shared systems: writes are acts gated by
    write access (ChannelOK); lookups are record-access acquisitions by
    agents with read access; watchers (record systems, automated identities)
    observe every write immediately."""

    name = "records"

    def __init__(self, meaning=None, lookup_p: float = 0.25) -> None:
        super().__init__(meaning)
        self.stores: dict[str, dict] = {}
        self.lookup_p = lookup_p

    def add_store(self, sim, store: str, *, readers=(), writers=(), watchers=()) -> None:
        self.stores[store] = {"entries": [], "readers": set(readers), "writers": set(writers),
                              "watchers": set(watchers)}
        sim.record_access[store] = set(writers)

    def publish(self, sim, store: str, claim_id: str, *, source_event: str) -> None:
        t = sim.env.now
        st = self.stores[store]
        st["entries"].append((claim_id, t, source_event))
        sim._pnode(source_event, "observation")
        sim._pedge("caused", sim._wnode(claim_id), source_event)
        for w in sorted(st["watchers"]):
            sim.acquire(w, claim_id, t, source_event=source_event, mode="record_access", channel="records",
                        artifact=store, parents=(source_event,))

    def transmit(self, sim, act: SemanticAct) -> None:
        for store in act.to:
            for c in act.claims:
                self.publish(sim, store, c, source_event=f"act.{act.act_id}")

    def lookup(self, sim, agent_id: str, store: str) -> list[str]:
        t = sim.env.now
        got = []
        for cid, te, src in self.stores[store]["entries"]:
            if te <= t and not sim.ledger.knows(agent_id, cid, t):
                sim.acquire(agent_id, cid, t, source_event=src, mode="record_access", channel="records",
                            artifact=store, parents=(src,))
                got.append(cid)
        return got

    def on_checkin(self, sim, runtime, t: float, mode: str) -> None:
        if mode != "working":
            return
        for store, st in self.stores.items():
            if runtime.id in st["readers"] and runtime.rng.random() < self.lookup_p:
                self.lookup(sim, runtime.id, store)


def install_channels(sim, meaning: MeaningModel | None = None) -> dict:
    """Install all background channels on a Simulation."""
    sim.channels.update({"chat": ChatChannel(meaning), "call": CallChannel(meaning), "meeting": MeetingChannel(meaning),
                         "news": NewsChannel(meaning), "records": RecordsChannel(meaning)})
    return sim.channels


__all__ = ["MeaningModel", "NoisyMeaning", "ChatChannel", "CallChannel", "MeetingChannel", "NewsChannel",
           "RecordsChannel", "install_channels", "replace"]
