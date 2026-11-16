"""Rota and shift coverage: a reusable process (engine v11, docs/process_spec.md, implementation step 3).

One instance per scope (department) per configured rota. Every member gets a schedule of shifts over the run:
  pattern      `shifts_per_week` shifts drawn per week (seeded), a share `night_share` of them nights, never a day
               shift right after a night (rest); shift times and lengths from `shifts`
  duty         every shift worked is a duty (duties.py): the person is unavailable for communication while on it
  handoff      at each shift boundary the outgoing staff hand over to the incoming (a word in person or the record
               system: unobserved): each outgoing person tells one incoming person what they believe on the
               department's topics (meeting channel; the incoming person acquires it with provenance)
  absence      each scheduled shift is missed with P = `absence.rate` (illness or injury), known `notice_h`
               before the start; the absent person tells the coordinator (`media.absence`)
  coverage     the coordinator (`coordinator` positions, else the department head) asks the pool (members not on
               that shift or the shifts next to it) through `media.coverage` (a distribution list when the pool is
               large); each pool member volunteers with P = `coverage.p_volunteer`, lower after recent shifts; the
               first volunteer is confirmed and takes the shift (a duty); no volunteer within `coverage.wait_h` ->
               the shift is short-staffed (recorded as unmet demand, escalated to the staffing office)
Every step is logged (answer_key/processes.jsonl, step rota_*). Conflicts with meetings are the meetings' own: a
shift is a duty of the highest obligation, so an overlapping meeting is a conflict (meetings.Series.decide).
"""

from __future__ import annotations

import math
import random
from datetime import datetime, timedelta

from simulator.channels.background import _Channel
from simulator.institutions import duties as DU
from simulator.institutions import engine as E


class HandoffChannel(_Channel):
    """A shift handoff (a word at the bedside or the record system's handoff note): unobserved, reaches only the
    incoming person, obligates nothing. Delivery is an acquisition with provenance like every channel's, under
    its own name, so the history says how the knowledge moved."""

    name = "handoff"

    def transmit(self, sim, act) -> None:
        for r in act.to:
            if r in sim.mailboxes:
                self.receive(sim, r, act, role="to", obligate=False)


class Rota:
    def __init__(self, sim, cfg: dict, proc: dict, oid: str, dept: str, label: str, members: list[str],
                 coordinator: str, positions: dict[str, str], domain: str | None) -> None:
        self.sim, self.cfg, self.proc = sim, cfg, proc
        self.id = f"{proc['id']}:{dept}"
        self.org, self.dept, self.label = oid, dept, label
        self.members, self.coordinator, self.positions = members, coordinator, positions
        self.media = {**{"absence": "direct", "coverage": "email", "confirm": "email"}, **(proc.get("media") or {})}
        self.rng = random.Random(f"{sim.run_seed}:rota:{self.id}")
        self.shifts: dict[tuple[str, float], dict] = {}  # (person, start) -> shift
        self.list_id: str | None = None
        if len(members) >= int(proc.get("list_min", 10)):
            self.list_id = f"list_{proc['id']}_{dept}"
            sim.add_list(self.list_id, f"{label} staff", subscribers=sorted({coordinator, *members}), domain=domain,
                         org=oid)

    # ---------------------------------------------------------------- the schedule
    def plan(self, start: float, end: float) -> None:
        sim, pr, cal = self.sim, self.proc, self.sim.calendar
        tz = sim.profiles[self.coordinator].schedule.tz
        kinds = {s["name"]: s for s in pr["shifts"]}
        per_week = float(pr.get("shifts_per_week", 3))
        night = float(pr.get("night_share", 0.0))
        d0 = cal.local(start, tz).date()
        n_days = int((end - start) / 1440) + 1
        for a in self.members:
            rng = random.Random(f"{sim.run_seed}:rota-plan:{self.id}:{a}")
            last_night = None
            for w in range(0, n_days, 7):
                days = sorted(rng.sample(range(7), min(7, int(per_week) + (rng.random() < per_week % 1))))
                for dd in days:
                    day = d0 + timedelta(days=w + dd)
                    kind = "night" if ("night" in kinds and rng.random() < night) else "day"
                    if kind == "day" and last_night is not None and (day - last_night).days == 1:
                        continue  # no day shift straight after a night
                    s = kinds[kind]
                    t0 = cal.minutes(datetime(day.year, day.month, day.day, int(s["start"]),
                                              int(round(s["start"] % 1 * 60)), tzinfo=cal.zone(tz)))
                    t1 = t0 + float(s["hours"]) * 60
                    if t0 < start or t0 >= end:
                        continue
                    if kind == "night":
                        last_night = day
                    self.shifts[(a, t0)] = {"person": a, "start": t0, "end": t1, "kind": kind, "covered_by": None}
        for (a, t0), sh in sorted(self.shifts.items(), key=lambda x: x[0][1]):
            self.schedule_shift(sh)
        starts = sorted({sh["start"] for sh in self.shifts.values()})
        for t0 in starts:
            sim.at(t0, lambda t0=t0: self.handoff(t0))
        E.log(sim, process=self.id, step="rota_install", coordinator=self.coordinator, members=len(self.members),
              shifts=len(self.shifts), t=start)

    def schedule_shift(self, sh: dict) -> None:
        sim, pr = self.sim, self.proc
        rng = random.Random(f"{sim.run_seed}:absence:{self.id}:{sh['person']}:{int(sh['start'])}")
        ab = pr.get("absence") or {}
        if rng.random() < float(ab.get("rate", 0.0)):
            lo, hi = ab.get("notice_h", [1, 12])
            at = sh["start"] - rng.uniform(float(lo), float(hi)) * 60
            sim.at(max(at, sim.env.now), lambda: self.absent(sh))
        else:
            DU.add(sim, sh["person"], sh["start"], sh["end"], "shift", self.id)

    # ---------------------------------------------------------------- absence and coverage
    def absent(self, sh: dict) -> None:
        sim, pr = self.sim, self.proc
        sh["absent"] = True
        a = sh["person"]
        if a != self.coordinator:
            E.send(sim, a, [self.coordinator], "inform", medium=self.media["absence"], intent="proc_absence",
                   topics=self.topics())
        E.log(sim, process=self.id, step="rota_absence", agent=a, shift=sh["kind"], start=sh["start"], t=sim.env.now)
        pool = self.pool(sh)
        cov = pr.get("coverage") or {}
        if not pool:
            self.short(sh, "no_pool")
            return
        to = [self.list_id] if self.list_id and len(pool) >= int(pr.get("list_min", 10)) else pool
        cid = sim.originate(self.coordinator, f"Coverage needed: {sh['kind']} shift on "
                            f"{sim.calendar.describe(sh['start'], sim.profiles[self.coordinator].schedule.tz)} "
                            f"({self.label})", kind="request", topics=self.topics())
        req = E.send(sim, self.coordinator, to, "request", medium=self.media["coverage"], claims=(cid,),
                     intent="proc_coverage_request", topics=self.topics())
        sh["request"] = req.act_id if req is not None else None
        rng = random.Random(f"{sim.run_seed}:coverage:{self.id}:{int(sh['start'])}")
        wait = float(cov.get("wait_h", 6)) * 60
        for p in pool:  # everyone willing answers, in the order they get to it; the first one free takes it
            q = float(cov.get("p_volunteer", 0.15)) * math.exp(-float(cov.get("recent_penalty", 0.5))
                                                               * self.recent(p, sh["start"]))
            if rng.random() < q:
                lag = rng.expovariate(1.0 / max(float(cov.get("reply_median_h", 1.0)) * 60 / math.log(2), 1.0))
                if lag < wait:
                    sim.at(sim.env.now + lag, lambda p=p: self.volunteer(sh, p))
        sim.at(min(sim.env.now + wait, sh["start"]), lambda: self.short(sh, "no_volunteer"))

    def volunteer(self, sh: dict, p: str) -> None:
        sim = self.sim
        if sh.get("covered_by") or sh.get("resolved") or sim.env.now >= sh["start"]:
            return
        if DU.on_kind(sim, p, sh["start"] - 11 * 60, sh["end"] + 11 * 60, "shift"):
            return  # already taken another shift then (or too close to one): not free after all
        E.send(sim, p, [self.coordinator], "accept", medium=self.media["coverage"], in_reply_to=sh.get("request"),
               intent="proc_volunteer", topics=self.topics())
        sh["covered_by"] = p
        sh["resolved"] = "covered"
        DU.add(sim, p, sh["start"], sh["end"], "shift", self.id)
        E.send(sim, self.coordinator, [p], "inform", medium=self.media["confirm"], intent="proc_coverage_confirm",
               topics=self.topics())
        E.log(sim, process=self.id, step="rota_covered", agent=p, absent=sh["person"], start=sh["start"],
              t=sim.env.now)

    def short(self, sh: dict, reason: str) -> None:
        if sh.get("covered_by") or sh.get("resolved"):
            return
        sh["resolved"] = "short"
        E.log(self.sim, process=self.id, step="rota_short", reason=reason, absent=sh["person"], start=sh["start"],
              t=self.sim.env.now)

    def pool(self, sh: dict) -> list[str]:
        on = {x["person"] for x in self.shifts.values() if abs(x["start"] - sh["start"]) < 13 * 60
              and not x.get("absent")}
        return sorted(a for a in self.members if a != sh["person"] and a not in on and a != self.coordinator
                      and E.executor(self.sim, a) is not None)

    def recent(self, p: str, t: float) -> int:
        return sum(1 for x in self.shifts.values() if x["person"] == p and 0 < t - x["start"] < 3 * 1440)

    # ---------------------------------------------------------------- handoffs
    def handoff(self, t0: float) -> None:
        sim = self.sim
        incoming = sorted(x["person"] for x in self.shifts.values() if x["start"] == t0 and not x.get("absent"))
        incoming += sorted(x["covered_by"] for x in self.shifts.values() if x["start"] == t0 and x.get("covered_by"))
        outgoing = sorted({x["person"] for x in self.shifts.values() if abs(x["end"] - t0) < 1 and not x.get("absent")}
                          | {x["covered_by"] for x in self.shifts.values() if abs(x["end"] - t0) < 1
                             and x.get("covered_by")})
        if not incoming or not outgoing:
            return
        rng = random.Random(f"{sim.run_seed}:handoff:{self.id}:{int(t0)}")
        topics = self.topics()
        n = 0
        for o in outgoing:
            ex = E.executor(sim, o)
            if ex is None:
                continue
            to = rng.choice(incoming)
            try:
                claims = ex.select_claims(topics, t0, k=int(self.proc.get("handoff_claims", 3)))
            except TypeError:
                claims = ()
            E.send(sim, o, [to], "inform" if claims else "social", medium="handoff", claims=claims, topics=topics,
                   intent="proc_handoff")
            n += 1
        E.log(sim, process=self.id, step="rota_handoff", outgoing=len(outgoing), incoming=len(incoming), pairs=n, t=t0)

    def topics(self) -> tuple[str, ...]:
        w: dict[str, float] = {}
        for a in self.members[:30]:
            for t, v in sorted(self.sim.profiles[a].concerns.items(), key=lambda x: -x[1])[:2]:
                w[t] = w.get(t, 0.0) + v
        return tuple(t for t, _ in sorted(w.items(), key=lambda x: (-x[1], x[0]))[:3])


def install_rota(sim, cfg: dict, proc: dict, oid: str, members: list[str], positions: dict[str, str],
                 start: float, end: float, dept_names: dict | None = None, domain: str | None = None) -> int:
    groups: dict[str, list[str]] = {}
    for a in members:
        d = sim.profiles[a].department
        if d:
            groups.setdefault(d, []).append(a)
    n = 0
    for d, people in sorted(groups.items()):
        staff = E.select(sim, people, proc.get("members"), positions, f"{sim.run_seed}:rota:{proc['id']}:{d}")
        if len(staff) < int(proc.get("min_members", 4)):
            continue
        coords = E.select(sim, people, {"positions": proc.get("coordinator", [])}, positions,
                          f"{sim.run_seed}:rota-coord:{proc['id']}:{d}") if proc.get("coordinator") else []
        coord = (coords or sorted({sim.profiles[a].manager for a in people if sim.profiles[a].manager in people})
                 or sorted(people))[0]
        label = proc.get("name", proc["id"]).format(scope=(dept_names or {}).get(d, d.replace("_", " ")))
        if "handoff" not in sim.channels:
            sim.channels["handoff"] = HandoffChannel()
        r = Rota(sim, cfg, proc, oid, d, label, [a for a in staff if a != coord], coord, positions, domain)
        r.plan(start, end)
        n += 1
    return n
