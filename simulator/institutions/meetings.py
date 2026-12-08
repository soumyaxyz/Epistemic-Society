"""Meeting series: a reusable process.

One instance per scope (a department or an organization) per configured series. Each occurrence:

  invitation  per_occurrence: the chair invites through the calendar medium (lead invite_lead_days);
              series: the standing invitation predates the run, nothing is sent per occurrence
  agenda      with P = agenda.p the chair circulates an agenda (lead agenda.lead_days) through media.agenda
  decision    each invitee decides at a random lead before the start (participation.py), at a moment they are
              at work (the lead's log-uniform density times their activity level): attend, or not;
              if not, regrets (through the calendar medium when the invitation came through it, else
              media.regrets), a deputy (when the part allows delegation), or silence
  cancel      at cancel_lead_h the organizer cancels if the chair is unavailable, if planned attendance is
              below the quorum of required invitees, or (P = cancel_empty) if nothing is on the agenda; the
              cancellation goes through the calendar medium
  hold        everyone planned who is available at the start (minus no-shows) meets; each present person
              raises what they believe on the meeting's topics (the meeting channel: unobserved, every
              attendee acquires it); a presenter raises more
  after       deputies report to their principals (media.report_back); with P = minutes.p the chair
              circulates minutes (media.minutes; to anyone who asked for the notes by email); action items
              become task commitments of present members, due due_days later, so follow-up communication
              comes from the obligation (the life loop's task handling; low fidelity: the process completes
              the item at the agent's own reply rate)

Broadcast steps (invitation, agenda, minutes, cancellation) of a series with at least LIST_MIN members go to the
series' distribution list (config `distribution: list | direct | auto`), as department and committee mail does;
list mail is read and answered with the engine's list semantics (nothing on a list obligates its members).

The topics of an occurrence are the present members' own main concerns, so what is discussed is whatever the
people in the room actually work on.
"""

from __future__ import annotations

import math
import random
from datetime import datetime, timedelta

from simulator.engine.events import Event
from simulator.institutions import duties as DU
from simulator.institutions import engine as E
from simulator.institutions import participation as P

LIST_MIN = 10  # members from which a series' notices go to its distribution list [E3]
WEEKDAYS = {"Mon": 0, "Tue": 1, "Wed": 2, "Thu": 3, "Fri": 4, "Sat": 5, "Sun": 6}


def occurrences(sim, cadence: dict, start: float, end: float, tz: str | None) -> list[float]:
    """Start times (engine minutes) of a cadence inside [start, end): daily (workdays), weekly, biweekly or
    monthly (the nth weekday), at a local hour, skipping holidays."""
    cal = sim.calendar
    freq = cadence.get("freq", "weekly")
    wd = WEEKDAYS.get(cadence.get("weekday", "Mon"), 0)
    h = float(cadence.get("hour", 10.0))
    nth = int(cadence.get("week_of_month", 1))
    d = cal.local(start, tz).date()
    last = cal.local(end, tz).date()
    out, k = [], 0
    while d <= last:
        ok = False
        if d not in cal.holidays:
            if freq == "daily":
                ok = d.weekday() < 5
            elif freq == "weekly":
                ok = d.weekday() == wd
            elif freq == "biweekly":
                if d.weekday() == wd:
                    ok = k % 2 == 0
                    k += 1
            elif freq == "monthly":
                ok = d.weekday() == wd and (d.day - 1) // 7 + 1 == nth
        if ok:
            t = cal.minutes(datetime(d.year, d.month, d.day, int(h), int(round(h % 1 * 60)), tzinfo=cal.zone(tz)))
            if start <= t < end:
                out.append(t)
        d += timedelta(days=1)
    return out


class Series:
    def __init__(self, sim, cfg: dict, proc: dict, oid: str, scope_id: str, label: str, invitees: dict[str, str],
                 chair: str, pool: list[str], positions: dict[str, str]) -> None:
        self.sim, self.cfg, self.proc = sim, cfg, proc
        self.id = f"{proc['id']}:{scope_id}"
        self.org, self.label = oid, label
        self.invitees, self.chair, self.pool, self.positions = invitees, chair, pool, positions
        self.parts = proc.get("parts") or {}
        self.media = {**{"calendar": "email", "agenda": "email", "minutes": "email", "regrets": "email",
                         "report_back": "email"}, **(cfg.get("media") or {}), **(proc.get("media") or {})}
        self.duration = float(proc.get("duration", 60))
        self.rng = random.Random(f"{sim.run_seed}:process:{self.id}")
        self.actions: list = []  # (commitment or lofi record) of open action items
        self.list_id: str | None = None
        self.last_held: float | None = None

    # ---------------------------------------------------------------- helpers
    def obligation(self, a: str, occ: dict) -> str:
        if a == self.chair or a == occ.get("presenter"):
            return "mandatory"
        return (self.parts.get(self.invitees.get(a, "member")) or {}).get("obligation", "expected")

    def name(self, t: float) -> str:
        return f"{self.label} ({self.sim.calendar.describe(t, self.sim.profiles[self.chair].schedule.tz)})"

    def _next_working(self, who: str, t: float, before: float | None) -> float | None:
        """The sender's next moment at work after t (their schedule says working; a full agent's activity level
        must also pass a draw), searched in 15-minute steps up to `before` or 4 days; None if there is none."""
        sim = self.sim
        ex = E.executor(sim, who)
        act = getattr(ex, "activity", None)
        p = sim.profiles.get(who)
        if p is None:
            return None
        rng = random.Random(f"{sim.run_seed}:sendtime:{who}:{t:.3f}")
        limit = min(before if before is not None else t + 4 * 1440, t + 4 * 1440)
        ti = t
        while ti < limit:
            if E.mode_at(sim, who, ti) == "working":
                lvl = act.level(sim.calendar.local(ti, p.schedule.tz)) if act is not None else 1.0
                if rng.random() < 0.5 * lvl:
                    return ti
            ti += 15.0
        return None

    def _work_slot(self, who: str, lo_t: float, hi_t: float, weight, key: str, default: float) -> float:
        """A moment in [lo_t, hi_t) drawn over the person's working 15-minute slots, each weighted by
        weight(slot) times their activity level there (1 without a sampled activity); default if none."""
        sim = self.sim
        p = sim.profiles.get(who)
        if p is None or hi_t <= lo_t:
            return default
        act = getattr(E.executor(sim, who), "activity", None)
        slots, ws = [], []
        ti = lo_t
        while ti < hi_t:
            if E.mode_at(sim, who, ti) == "working":
                lvl = act.level(sim.calendar.local(ti, p.schedule.tz)) if act is not None else 1.0
                if lvl > 0:
                    slots.append(ti)
                    ws.append(lvl * weight(ti))
            ti += 15.0
        if not slots:
            return default
        rng = random.Random(f"{sim.run_seed}:slot:{key}")
        return rng.choices(slots, ws)[0] + rng.uniform(0.0, 15.0)

    def _send_at_work(self, who, to, speech_act, medium, before=None, **kw):
        """A person's process email (reply, regrets, delegation, agenda, cancellation, minutes): the step decides
        it now; the person writes it at their next moment at work (before `before`), else now. When it is sent
        is the sender's own habit (society/sending.py)."""
        t = self.sim.env.now
        t2 = self._next_working(who, t, before)
        if t2 is not None and t2 > t:
            self.sim.at(t2, lambda: self._send(who, to, speech_act, medium, decided_at=t, **kw))
            return None
        return self._send(who, to, speech_act, medium, decided_at=t, **kw)

    def _send(self, who, to, speech_act, medium, claims=(), **kw):
        return E.send(self.sim, who, to, speech_act, medium=medium, claims=claims, topics=kw.pop("topics", ()),
                      category=kw.pop("category", "routine"), **kw)

    def audience(self, extra=()) -> list[str]:
        """Recipients of a broadcast step: the series' list (plus anyone not on it), else everyone."""
        if self.list_id:
            return [self.list_id, *sorted(set(extra) - set(self.invitees))]
        return sorted(set(self.invitees) | set(extra))

    def _originate(self, who: str, text: str, topics=()) -> str:
        return self.sim.originate(who, text, kind="meeting", topics=tuple(topics))

    def _topics(self, people: list[str], k: int = 2) -> tuple[str, ...]:
        w: dict[str, float] = {}
        for a in people:
            for t, v in sorted(self.sim.profiles[a].concerns.items(), key=lambda x: -x[1])[:k]:
                w[t] = w.get(t, 0.0) + v
        return tuple(t for t, _ in sorted(w.items(), key=lambda x: (-x[1], x[0]))[:3])

    # ---------------------------------------------------------------- schedule one occurrence
    def schedule(self, T: float) -> None:
        sim, pr = self.sim, self.proc
        occ = {"id": f"{self.id}@{int(T)}", "T": T, "planned": set(), "deputies": {}, "notes": set(),
               "cancelled": False, "invite_act": None, "presenter": None}
        req = [a for a in self.invitees if a != self.chair]
        if pr.get("presenter") and req and self.rng.random() < float(pr["presenter"]):
            occ["presenter"] = self.rng.choice(sorted(req))
        if pr.get("invite", "series") == "per_occurrence":
            sim.at(max(T - float(pr.get("invite_lead_days", 5)) * 1440, sim.env.now), lambda: self.invite(occ))
        ag = pr.get("agenda") or {}
        if ag and self.rng.random() < float(ag.get("p", 0.0)):
            ta = max(T - float(ag.get("lead_days", 2)) * 1440, sim.env.now)
            # the chair prepares the agenda at work, within a day of the configured lead
            ta = self._work_slot(self.chair, max(ta - 1440, sim.env.now), min(ta + 1440, T - 60),
                                 lambda ti: 1.0, f"agenda:{occ['id']}", ta)
            sim.at(ta, lambda: self.agenda(occ))
        lo, hi = pr.get("decide_lead_h", [2, 72])
        for a in sorted(self.invitees):
            if a == self.chair:
                continue
            lead = math.exp(self.rng.uniform(math.log(lo), math.log(hi)))
            td = max(T - lead * 60, sim.env.now)
            # a person attends to the invitation at work: the lead's log-uniform density times their activity
            td = self._work_slot(a, max(T - hi * 60, sim.env.now), T - lo * 60,
                                 lambda ti, T=T: 1.0 / max(T - ti, 1.0), f"decide:{occ['id']}:{a}", td)
            sim.at(td, lambda a=a: self.decide(occ, a))
        sim.at(max(T - float(pr.get("cancel_lead_h", 18)) * 60, sim.env.now), lambda: self.cancel_check(occ))
        sim.at(T, lambda: self.hold(occ))

    # ---------------------------------------------------------------- steps
    def invite(self, occ: dict) -> None:
        cid = self._originate(self.chair, f"{self.sim.profiles[self.chair].name} invited you to {self.name(occ['T'])}")
        occ["invite_claim"] = cid
        act = self._send(self.chair, self.audience(), "inform", self.media["calendar"], claims=(cid,),
                         intent="proc_invite", meeting={"meeting_id": occ["id"], "start": occ["T"], "duration": self.duration})
        occ["invite_act"] = act.act_id if act is not None else None
        E.log(self.sim, process=self.id, occurrence=occ["id"], step="invite", agent=self.chair,
              medium=self.media["calendar"], n=len(self.invitees), t=self.sim.env.now)

    def agenda(self, occ: dict) -> None:
        if occ["cancelled"]:
            return
        n_open = sum(1 for c in self.actions if _open(c))
        cid = self._originate(self.chair, f"Agenda for {self.name(occ['T'])}: {1 + n_open} items")
        self._send_at_work(self.chair, self.audience(), "inform", self.media["agenda"], before=occ["T"], claims=(cid,), intent="proc_agenda")
        E.log(self.sim, process=self.id, occurrence=occ["id"], step="agenda", agent=self.chair,
              medium=self.media["agenda"], t=self.sim.env.now)

    def _booked(self, a: str) -> list:
        return self.sim.__dict__.setdefault("_process_booked", {}).setdefault(a, [])

    def decide(self, occ: dict, a: str) -> None:
        sim, T, t = self.sim, occ["T"], self.sim.env.now
        if occ["cancelled"] or a in occ["planned"]:
            return
        obl = self.obligation(a, occ)
        rng = random.Random(f"{sim.run_seed}:decide:{occ['id']}:{a}")
        m = E.mode_at(sim, a, T)
        row = dict(process=self.id, occurrence=occ["id"], step="decide", agent=a, obligation=obl, t=t,
                   part=self.invitees.get(a), mode=m)
        if m == "unavailable":
            if P.higher(obl, "expected") and rng.random() < P.NOTIFY_UNAVAILABLE:
                self.regrets(occ, a, rng, obl)
                row["outcome"] = "regrets_unavailable"
            else:
                row["outcome"] = "absent_unavailable"
            E.log(sim, **row)
            return
        on_shift = DU.on_kind(sim, a, T, T + self.duration, "shift")
        if self.proc.get("on_shift"):  # a shift huddle is part of the shift: for whoever is on it
            if not on_shift:
                row["outcome"] = "off_shift"
                E.log(sim, **row)
                return
            on_shift = False
        conflict = on_shift or any(s < T + self.duration and T < e and P.higher(o, obl)
                                   for s, e, o in self._booked(a))  # a shift outranks every meeting
        p = P.p_attend(sim, a, obl, t, conflict=conflict, off_hours=(m == "off_hours"))
        row.update(conflict=conflict, p=round(p, 3))
        if rng.random() < p:
            occ["planned"].add(a)
            self._booked(a).append((T, T + self.duration, obl))
            row["outcome"] = "attend"
            if occ["invite_act"] and rng.random() < float(self.cfg.get("responses_as_email", 0.0)):
                self._send_at_work(a, [self.chair], "accept", self.media["calendar"], before=T, in_reply_to=occ["invite_act"])
                row["response"] = True
        elif rng.random() < P.NOTIFY[obl]:
            part = self.parts.get(self.invitees.get(a)) or {}
            deputy = self.deputy(occ, a) if part.get("delegation") and rng.random() < P.DELEGATE else None
            if deputy:
                occ["planned"].add(deputy)
                occ["deputies"][deputy] = a
                self._booked(deputy).append((T, T + self.duration, obl))
                claims = (occ["invite_claim"],) if occ.get("invite_claim") else ()
                self._send_at_work(a, [deputy], "inform", self.media["calendar"], before=T, claims=claims,
                           forward_of=occ["invite_act"], intent="proc_delegate")
                row["outcome"], row["deputy"] = "delegated", deputy
            else:
                self.regrets(occ, a, rng, obl)
                row["outcome"] = "regrets"
        else:
            row["outcome"] = "silent_skip"
        E.log(sim, **row)

    def regrets(self, occ: dict, a: str, rng, obl: str) -> None:
        medium = self.media["calendar"] if occ["invite_act"] else self.media["regrets"]
        kw = {"in_reply_to": occ["invite_act"]} if occ["invite_act"] else {}
        self._send_at_work(a, [self.chair], "decline", medium, before=occ["T"], **kw)
        if P.higher(obl, "expected") and rng.random() < P.ASK_NOTES:
            occ["notes"].add(a)

    def deputy(self, occ: dict, a: str) -> str | None:
        pa = self.positions.get(a)
        dep = self.sim.profiles[a].department
        T = occ["T"]
        cands = [d for d in self.pool if d != a and d not in self.invitees and d not in occ["planned"]
                 and self.positions.get(d) == pa and self.sim.profiles[d].department == dep
                 and E.mode_at(self.sim, d, T) == "working"]
        if not cands:
            return None
        return random.Random(f"{self.sim.run_seed}:deputy:{occ['id']}:{a}").choice(sorted(cands))

    def cancel_check(self, occ: dict) -> None:
        sim, T, pr = self.sim, occ["T"], self.proc
        reason = None
        if E.mode_at(sim, self.chair, T) == "unavailable":
            reason = "chair_unavailable"
        else:
            required = [a for a in self.invitees if a != self.chair and self.obligation(a, occ) != "optional"]
            if required and len(occ["planned"]) < float(pr.get("quorum", 0.0)) * len(required):
                reason = "no_quorum"
            elif (sum(1 for c in self.actions if _open(c)) == 0 and self.news(T) == 0
                  and self.rng.random() < float(pr.get("cancel_empty", 0.0))):
                reason = "empty_agenda"
        if reason is None:
            return
        occ["cancelled"] = True
        cid = self._originate(self.chair, f"{self.name(T)} is cancelled")
        self._send_at_work(self.chair, self.audience(occ["deputies"]), "inform", self.media["calendar"], before=occ["T"], claims=(cid,),
                   intent="proc_cancel")
        E.log(sim, process=self.id, occurrence=occ["id"], step="cancel", agent=self.chair, reason=reason,
              planned=len(occ["planned"]), t=sim.env.now)

    def news(self, T: float) -> int:
        """Claims on the series' topics the chair learned since the last meeting (something to discuss)."""
        sim, since = self.sim, self.last_held or (T - 30 * 1440)
        topics = set(self._topics([self.chair, *list(self.invitees)[:20]]))
        n = 0
        for cid in sim.beliefs.B(self.chair, T):
            c = sim.world.claims.get(cid)
            if c is None or c.kind == "meeting" or not topics & set(c.topics):
                continue
            rec = sim.ledger.provenance(self.chair, cid)
            if rec is not None and rec.learned_at >= since:
                n += 1
        return n

    def hold(self, occ: dict) -> None:
        sim, T = self.sim, occ["T"]
        if occ["cancelled"]:
            return
        rng = random.Random(f"{sim.run_seed}:hold:{occ['id']}")
        cand = sorted({self.chair, *occ["planned"]})
        present = [a for a in cand if E.mode_at(sim, a, T) != "unavailable" and E.executor(sim, a) is not None
                   and (a == self.chair or rng.random() >= P.NO_SHOW)]
        held = len(present) >= 2
        sim.world.record(Event(f"process.{occ['id']}", T, "MEETING_HELD" if held else "MEETING_CANCELLED",
                               tuple(present), tuple(self.invitees), (), tuple(present), channel="meeting"))
        E.log(sim, process=self.id, occurrence=occ["id"], step="hold", held=held, present=present,
              invited=len(self.invitees), deputies=dict(occ["deputies"]), t=T)
        if not held:
            return
        for a in present:  # attending is a duty: unavailable for communication meanwhile (duties.py)
            DU.add(sim, a, T, T + self.duration, "meeting", occ["id"])
        topics = self._topics(present)
        discussed: list[str] = []
        for a in present:
            ex = E.executor(sim, a)
            k = 3 if a == occ.get("presenter") else 2
            try:
                claims = ex.select_claims(topics, T, k=k)
            except TypeError:
                claims = ()
            others = [o for o in present if o != a]
            E.send(sim, a, others, "inform" if claims else "social", medium="meeting", claims=claims,
                   topics=topics, intent="proc_meeting")
            discussed.extend(c for c in claims if c not in discussed)
        self.last_held = T
        pr = self.proc
        for deputy, principal in occ["deputies"].items():
            if deputy in present:
                lag = float(pr.get("report_lag_h", 6)) * 60 * math.exp(0.6 * rng.gauss(0, 1))
                sim.at(T + self.duration + lag, lambda d=deputy, p_=principal: E.send(
                    sim, d, [p_], "inform", medium=self.media["report_back"], claims=tuple(discussed[:4]),
                    topics=topics, intent="proc_report_back"))
        mn = pr.get("minutes") or {}
        if mn and rng.random() < float(mn.get("p", 0.0)):
            lag = float(mn.get("lag_days", 1)) * 1440 * math.exp(0.5 * rng.gauss(0, 1))
            sim.at(T + self.duration + lag, lambda: self.minutes(occ, topics, discussed))
        ai = pr.get("action_items") or {}
        if ai:
            lo, hi = ai.get("per_meeting", [0, 2])
            members = [a for a in present if a != self.chair]
            for i in range(min(rng.randint(int(lo), int(hi)), len(members))):
                owner = rng.choice(members)
                self.action(occ, owner, topics, float(ai.get("due_days", 7)), i)

    def minutes(self, occ: dict, topics, discussed) -> None:
        cid = self._originate(self.chair, f"Minutes of {self.name(occ['T'])}", topics)
        medium = self.media["minutes"]
        self._send_at_work(self.chair, self.audience(occ["deputies"]), "inform", medium, claims=(cid, *discussed[:4]), topics=topics,
                   intent="proc_minutes")
        if medium != "email" and occ["notes"]:
            self._send_at_work(self.chair, sorted(occ["notes"]), "inform", "email", claims=(cid, *discussed[:4]),
                       topics=topics, intent="proc_minutes")
        E.log(self.sim, process=self.id, occurrence=occ["id"], step="minutes", agent=self.chair, medium=medium,
              t=self.sim.env.now)

    def action(self, occ: dict, owner: str, topics, due_days: float, i: int) -> None:
        sim, T = self.sim, occ["T"]
        desc = f"Action item from {self.label}: follow up on {(topics[0] if topics else 'the discussion').replace('_', ' ')}"
        due = T + due_days * 1440
        if owner in sim.runtimes:
            c = sim.add_commitment(owner, "task", deadline=due, description=desc, counterpart=self.chair,
                                   topics=tuple(topics), weight=0.7, effort=1, task=f"{occ['id']}:ai{i}",
                                   source_event=f"process.{occ['id']}")
            self.actions.append(c)
        else:  # low fidelity: done at the agent's own reply rate, before the due date
            lo = sim.lofi.get(owner)
            rec = {"owner": owner, "due": due, "done": False}
            self.actions.append(rec)
            rng = random.Random(f"{sim.run_seed}:ai:{occ['id']}:{i}")
            if lo is not None and rng.random() < float(getattr(lo, "reply_rate", 0.5) or 0.5):
                at = T + rng.uniform(0.2, 1.0) * due_days * 1440

                def done(rec=rec, owner=owner):
                    busy = DU.busy_until(sim, owner, sim.env.now)
                    if busy is not None:  # on a duty (shift, meeting): done when it ends
                        sim.at(DU.resume_at(sim, owner, busy, "action_item"), done)
                        return
                    cid = sim.originate(owner, f"{desc} is done ({sim.profiles[owner].name})", kind="deliverable",
                                        topics=tuple(topics))
                    E.send(sim, owner, [self.chair], "inform", medium="email", claims=(cid,), topics=topics,
                           intent="task_done")
                    rec["done"] = True
                sim.at(at, done)
        E.log(sim, process=self.id, occurrence=occ["id"], step="action_item", agent=owner, due=due, t=T)


def _open(c) -> bool:
    if isinstance(c, dict):
        return not c.get("done")
    return getattr(c, "resolved_at", None) is None


def install_series(sim, cfg: dict, proc: dict, oid: str, members: list[str], positions: dict[str, str],
                   start: float, end: float, dept_names: dict | None = None, domain: str | None = None) -> int:
    """Instances of one configured series for one organization; returns how many."""
    scope = proc.get("scope", "department")
    groups: dict[str, list[str]] = {}
    if scope == "department":
        for a in members:
            d = sim.profiles[a].department
            if d:
                groups.setdefault(d, []).append(a)
    else:
        groups[oid] = list(members)
    n = 0
    for gid, people in sorted(groups.items()):
        if len(people) < int(proc.get("min_members", 3)):
            continue
        key = f"{sim.run_seed}:series:{proc['id']}:{gid}"
        parts = proc.get("parts") or {}
        chair_sel = (parts.get("chair") or {}).get("select")
        chairs = E.select(sim, people, chair_sel, positions, key + ":chair") if chair_sel else []
        if not chairs:
            mgrs = sorted({sim.profiles[a].manager for a in people if sim.profiles[a].manager in people})
            chairs = mgrs[:1] or sorted(people)[:1]
        chair = chairs[0]
        invitees: dict[str, str] = {}
        for pname, pc in parts.items():
            if pname == "chair":
                continue
            for a in E.select(sim, people, pc.get("select"), positions, f"{key}:{pname}"):
                invitees.setdefault(a, pname)
        invitees.pop(chair, None)
        if not invitees:
            continue
        label = proc.get("name", proc["id"]).format(scope=(dept_names or {}).get(gid, gid.replace("_", " ")))
        s = Series(sim, cfg, proc, oid, gid, label, invitees, chair, people, positions)
        dist = proc.get("distribution", "auto")
        if dist == "list" or (dist == "auto" and len(invitees) + 1 >= LIST_MIN):
            s.list_id = f"list_{proc['id']}_{gid}"
            sim.add_list(s.list_id, f"{label} members", subscribers=sorted({chair, *invitees}),
                         domain=(domain or None), org=oid)
        times = occurrences(sim, proc.get("cadence") or {}, start, end, sim.profiles[chair].schedule.tz)
        for T in times:
            s.schedule(T)
        E.log(sim, process=s.id, step="install", chair=chair, invitees=len(invitees), occurrences=len(times),
              t=start)
        n += 1
    return n
