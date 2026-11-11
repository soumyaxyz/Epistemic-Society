"""Rule-based automated identities (A_automated): account notices, alerts, HR mail.

An automated identity is an agent in the population (its behavior depends on
what it observes inside the simulation) with no discretion: no life loop, no
decision model, no beliefs of its own beyond its records. Its sends go
through the same Auth_Lambda gate (register `evidence_only_policy` for
actor_type "automated") and the same render -> audit -> deliver pipeline.

Rules:
 - `relay`: whenever the identity first acquires a claim on the watched
   topics (a record write, a feed it watches), send it to the subscribers.
 - `periodic`: at fixed local times, originate a notice claim (it is the
   system's own record, so the identity knows it) and send it.
The legacy one-shot `Trigger` (simulator/engine/trigger.py) still works for
anything else.
"""

from __future__ import annotations

from datetime import timedelta

from simulator.engine.acts import SemanticAct


class AutomatedIdentity:
    def __init__(self, sim, agent_id: str, name: str | None = None, *, style: str = "automated",
                 domain: str | None = None) -> None:
        self.sim, self.id = sim, agent_id
        if agent_id not in sim.mailboxes:
            sim.add_person(agent_id, name or agent_id, actor_type="automated", style=style, domain=domain)
        self.sent = 0

    def _send(self, to, claims, topics, category: str, intent: str) -> None:
        to = tuple(a for a in to if a in self.sim.mailboxes and a != self.id)
        if not to:
            return
        act = SemanticAct(act_id=self.sim.nid("act", self.id), sender=self.id, to=to[:1] if len(to) == 1 else to,
                          speech_act="inform", claims=tuple(claims), topics=tuple(topics), category=category,
                          intent=intent)
        if self.sim.submit(act) is not None:
            self.sent += 1

    def relay(self, *, to: list[str], topics: tuple[str, ...] = (), categories: tuple[str, ...] = (),
              per_recipient: bool = True) -> None:
        sim, me = self.sim, self.id
        sim.address_book[me].update(to)  # subscribers

        def listener(rec, first):
            if rec.agent_id != me or not first or rec.channel == "self":
                return
            claim = sim.world.claims.get(rec.fact_id)
            if claim is None:
                return
            if topics and not set(topics) & set(claim.topics):
                return
            if categories and claim.category not in categories:
                return
            t = rec.learned_at

            def go():
                if per_recipient:
                    for r in to:
                        self._send([r], [claim.id], claim.topics, claim.category, "relay")
                else:
                    self._send(to, [claim.id], claim.topics, claim.category, "relay")
            sim.at(t + 1.0, go)  # sent from the system's own process, not inside the acquisition
        sim.acquisition_listeners.append(listener)

    def periodic(self, *, to: list[str], weekdays: tuple[int, ...], hour: float, tz: str, content: str,
                 topics: tuple[str, ...] = (), category: str = "routine", start: float = 0.0,
                 until: float | None = None) -> None:
        sim, me = self.sim, self.id
        sim.address_book[me].update(to)
        cal = sim.calendar

        def next_time(t: float) -> float:
            local = cal.local(t, tz)
            for d in range(8):
                cand = (local + timedelta(days=d)).replace(hour=int(hour), minute=int(round(hour % 1 * 60)),
                                                           second=0, microsecond=0)
                if cand.weekday() in weekdays and cal.minutes(cand) > t:
                    return cal.minutes(cand)
            return t + 7 * 1440

        def proc():
            n = 0
            while True:
                t_next = next_time(max(sim.env.now, start))
                if until is not None and t_next > until:
                    return
                yield sim.env.timeout(t_next - sim.env.now)
                n += 1
                when = cal.local(sim.env.now, tz).strftime("%b %d")
                cid = sim.originate(me, content.format(n=n, date=when), kind="notice", topics=topics,
                                    category=category)
                self._send(to, [cid], topics, category, "periodic")
        sim.env.process(proc())
