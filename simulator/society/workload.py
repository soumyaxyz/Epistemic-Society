"""Work and life take time (engine v1.0, behavior `workload`).

Email is produced by work, not the work itself. Each person's days are filled from the activity catalog of their
archetype (configs/workload.yaml): the position's scheduled activities (a surgeon's operating days, a trader's
morning in the day-ahead market, a professor's classes), the position's own substantive work in focus blocks,
and the person's life roles (a parent's childcare, housework), each with its own frequency, timing and duration
distribution. Nothing has one duration for all.

  mail none     the activity is a duty (institutions/duties.py): no mail while on it; it waits
  mail glance   focus: mail is looked at in short sittings; only what clears the off-duty bar is handled
  effort        a request, task or action item takes effort_h hours of the person's focus time (by position and
                kind); a quick acknowledgement goes out at once, the deliverable when the work is done
  email time    reading and writing take minutes (reading time; composition at about 19 words a minute); a look
                at mail is a sitting of limited length, and what it does not reach waits (life.py)

Positions come from the institution configuration (institutions/engine.py); people without one get `default`.
Everything is drawn from seeded streams per person, day and activity.
"""

from __future__ import annotations

import bisect
import hashlib
import math
import random
import re
from datetime import timedelta
from functools import lru_cache
from pathlib import Path

import yaml

from simulator.institutions import duties as DU

CONFIG = Path(__file__).resolve().parent / "configs" / "workload.yaml"
COMMUTE_H = 0.4  # one way [E3; ATUS: about 25 minutes]
# shift staff do their non-clinical work (requests, action items) in the paperwork time of a shift: charting and
# handover leave little; about half an hour a shift [E3; Westbrook et al. 2011: documentation is a minor share]
SHIFT_ADMIN_MIN = 30.0


@lru_cache(maxsize=1)
def catalog() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def _rng(*key) -> random.Random:
    return random.Random(int.from_bytes(hashlib.sha256(":".join(map(str, key)).encode()).digest()[:8], "little"))


def lognorm(r: random.Random, d) -> float:
    med, sig = float(d[0]), float(d[1])
    return med * math.exp(sig * r.gauss(0.0, 1.0))


def spec_for(arch: str | None, position: str | None, title: str | None) -> dict:
    """The activity spec of a position in an organization archetype; a title rule replaces the fixed activities."""
    cat = catalog()
    s = ((cat.get("positions") or {}).get(arch) or {}).get(position) or cat["default"]
    out = {k: v for k, v in s.items() if k != "titles"}
    t = (title or "").lower()
    for rx, over in (s.get("titles") or {}).items():
        if re.search(rx, t):
            out = {**out, **over}
            break
    return out


# ------------------------------------------------------------------ registries
def in_focus(sim, agent_id: str, t: float) -> str | None:
    lst = sim.__dict__.get("focus", {}).get(agent_id)
    if not lst:
        return None
    i = bisect.bisect_right(lst, (t, float("inf"), ""))
    for s, e, name in lst[max(0, i - 3):i]:
        if s <= t < e:
            return name
    return None


def _add_focus(sim, agent_id: str, s: float, e: float, name: str) -> None:
    bisect.insort(sim.__dict__.setdefault("focus", {}).setdefault(agent_id, []), (s, e, name))
    sim.at(e, lambda: accrue(sim, agent_id, e - s))


def _free(intervals, lo, hi):
    """Free sub-intervals of [lo, hi) after removing busy intervals."""
    out, cur = [], lo
    for s, e in sorted(intervals):
        if e <= cur or s >= hi:
            continue
        if s > cur:
            out.append((cur, min(s, hi)))
        cur = max(cur, e)
    if cur < hi:
        out.append((cur, hi))
    return out


def _busy(sim, agent_id: str, lo: float, hi: float) -> list:
    reg = sim.__dict__.get("duties") or {}
    b = [(s, e) for s, e, _, _ in reg.get(agent_id, ()) if s < hi and e > lo]
    b += [(s, e) for s, e, _ in sim.__dict__.get("focus", {}).get(agent_id, ()) if s < hi and e > lo]
    return b


def _place(sim, agent_id: str, lo: float, hi: float, want: float, length: float) -> tuple[float, float] | None:
    """The free slot of `length` minutes in [lo, hi) nearest to start `want`, or None."""
    best = None
    for s, e in _free(_busy(sim, agent_id, lo, hi), lo, hi):
        if e - s < length:
            continue
        st = min(max(want, s), e - length)
        if best is None or abs(st - want) < abs(best - want):
            best = st
    return None if best is None else (best, best + length)


def _add(sim, agent_id: str, slot, name: str, mail: str, kind: str) -> None:
    s, e = slot
    if mail == "none":
        DU.add(sim, agent_id, s, e, kind, name, log=False)
    else:
        _add_focus(sim, agent_id, s, e, name)


# ------------------------------------------------------------------ planning
def plan_person(sim, rt, arch: str | None, position: str | None, start: float, end: float) -> dict:
    """Fill one full-fidelity person's days from their archetype's catalog and their life roles."""
    act = rt.activity
    day = (act and getattr(act, "spec", {}) or {}).get("day") if act else None
    if day is None:
        return {}
    spec = spec_for(arch, position, rt.p.role)
    cal, tz, a = sim.calendar, rt.p.schedule.tz, rt.id
    life = life_roles(sim, a)
    pr = _rng(sim.run_seed, "workload", a)
    per_week = {f["name"]: max(0, min(5, round(pr.gauss(*f["days_per_week"])))) for f in spec.get("fixed", ())
                if "days_per_week" in f}
    d0 = cal.local(start, tz).date()
    n_days = int((end - start) / 1440) + 2
    hours = {"work": 0.0, "focus": 0.0, "life": 0.0}
    for s0, e0 in rt.shifts():
        if start <= e0 <= end:
            sim.at(e0, lambda: accrue(sim, a, SHIFT_ADMIN_MIN))
            hours["focus"] += SHIFT_ADMIN_MIN / 60
    for k in range(n_days):
        date = d0 + timedelta(days=k)
        wd = date.weekday()
        midnight = _midnight(cal, date, tz)
        if midnight + 1440 < start or midnight > end:
            continue
        if rt.p.schedule.unavailable_reason(midnight + 720) is not None:
            continue
        s_day = act._day(date)[0]
        r = _rng(sim.run_seed, "workload", a, date.isoformat())
        if wd < 5 and not rt.shifts():
            ws = midnight + (day["start"] + s_day) * 60
            we = midnight + (day["end"] + s_day) * 60
            if day.get("lunch", -99) > 0:
                lb = midnight + (day["lunch"] + s_day) * 60
                DU.add(sim, a, lb, lb + 45, "life", "lunch", log=False)
            week = date.isocalendar()[1]
            for f in spec.get("fixed", ()):
                if "weekdays" in f and wd not in f["weekdays"]:
                    continue
                if "days_per_week" in f:
                    days = _rng(sim.run_seed, "workload", a, f["name"], date.year, week).sample(range(5),
                                                                                                 per_week[f["name"]])
                    if wd not in days:
                        continue
                if r.random() >= float(f.get("p", 1.0)):
                    continue
                ln = max(lognorm(r, f["hours"]), 0.25) * 60
                want = midnight + (r.gauss(*f["start"]) + s_day) * 60
                slot = _place(sim, a, ws - 60, we, want, ln)
                if slot:
                    _add(sim, a, slot, f["name"], f.get("mail", "none"), "work")
                    hours["work"] += ln / 60
            fo = spec.get("focus")
            we_f = we - float(catalog()["email"].get("wrapup_min", 0))  # no focus work started in the wrap-up
            if fo and we_f > ws:
                ws_f = ws
                free = sum(e - s for s, e in _free(_busy(sim, a, ws_f, we_f), ws_f, we_f))
                left = float(fo["share"]) * free
                for _ in range(12):
                    if left < 15:
                        break
                    ln = min(max(lognorm(r, fo["block_h"]) * 60, 15), left)
                    slot = _place(sim, a, ws, we_f, ws + r.random() * (we_f - ws), ln)
                    if not slot:
                        break
                    _add(sim, a, slot, "focus", fo.get("mail", "glance"), "work")
                    hours["focus"] += ln / 60
                    left -= ln
        _plan_life(sim, rt, life, day, date, wd, midnight, s_day, r, hours)
    return hours


def _midnight(cal, date, tz) -> float:
    from datetime import datetime
    return cal.minutes(datetime(date.year, date.month, date.day, tzinfo=cal.zone(tz)))


def life_roles(sim, agent_id: str) -> dict:
    """A person's life roles, drawn once: children (and the youngest's age), primary or secondary carer, and the
    day's hours of childcare and housework, from the shares and hours of configs/workload.yaml (life)."""
    L = catalog()["life"]
    r = _rng(sim.run_seed, "life", agent_id)
    kids = r.random() < L["p_children"]
    young = kids and r.random() < L["p_under6_given_children"]
    role = "primary" if r.random() < L["p_primary_carer"] else "secondary"
    care = L["care_h"]["under6" if young else "school"][role] if kids else 0.0
    house = L["household_h"]["children" if kids else "none"][role]
    f = lambda m: m * math.exp(L["spread"] * r.gauss(0, 1) - L["spread"] ** 2 / 2)  # noqa: E731
    return {"children": kids, "youngest_under6": young, "carer": role, "care_h": f(care), "house_h": f(house)}


def _plan_life(sim, rt, life: dict, day: dict, date, wd: int, midnight: float, s_day: float, r, hours) -> None:
    L = catalog()["life"]
    a = rt.id
    week_care, week_house = 7 * life["care_h"], 7 * life["house_h"]
    if wd < 5:
        care = week_care * L["weekday_share"] / 5
        house = week_house * L["weekday_share"] / 5
        leave = midnight + (day["start"] + s_day - COMMUTE_H) * 60
        wake = midnight + (day["wake_w"] + s_day) * 60
        mc = min(care * L["morning_care_share"] * 60, max(leave - wake - 15, 0))
        if mc >= 10:
            _life_block(sim, a, leave - mc, leave, "childcare", hours)
        lo = midnight + (day["end"] + s_day + COMMUTE_H) * 60
        hi = midnight + (24 + day["onset"]) * 60 - 30
        blocks = [("childcare", (care * 60) - mc), ("housework", house * 60)]
    else:
        lo = midnight + (day["wake_f"] + 0.5) * 60
        hi = midnight + (24 + day["onset_f"]) * 60 - 30
        blocks = [("childcare", week_care * (1 - L["weekday_share"]) / 2 * 60),
                  ("housework", week_house * (1 - L["weekday_share"]) / 2 * 60)]
    t = lo
    for name, mins in blocks:
        while mins >= 10 and t < hi:
            ln = min(max(lognorm(r, L["block_h"]) * 60, 10), mins)
            slot = _place(sim, a, t, hi, t + r.random() * 60, ln)
            if not slot:
                break
            _life_block(sim, a, *slot, name, hours)
            t = slot[1] + r.random() * 45
            mins -= ln


def _life_block(sim, a, s, e, name, hours) -> None:
    DU.add(sim, a, s, e, "life", name, log=False)
    hours["life"] += (e - s) / 60


# ------------------------------------------------------------------ effort
def effort_h(sim, agent_id: str, c) -> float:
    """Hours of focus work commitment c takes its holder, drawn once from the holder's position catalog."""
    if "effort_h" in c.data:
        return c.data["effort_h"]
    wl = sim.__dict__.get("workload_spec", {}).get(agent_id) or catalog()["default"]
    kind = "action_item" if (c.task and ":ai" in str(c.task)) else ("task" if c.kind == "task" else "request")
    if str(c.data.get("noun") or "").startswith("approval of"):  # a review of someone's work (society/blockers.py)
        d = (catalog().get("blockers") or {}).get("review_h", [0.3, 0.6])
    else:
        d = (wl.get("effort_h") or catalog()["default"]["effort_h"])[kind]
    r = _rng(sim.run_seed, "effort", c.commitment_id)
    c.data["effort_h"] = max(lognorm(r, d) * max(int(c.effort or 1), 1), 0.1)
    c.data.setdefault("hours_done", 0.0)
    return c.data["effort_h"]


def accrue(sim, agent_id: str, minutes: float) -> None:
    """A focus block ended: its time went to the holder's most pressing request or task (deadline first)."""
    t = sim.env.now
    open_ = [c for c in sim.commitments.C(agent_id, t) if c.kind in ("request", "task") and c.resolved_at is None
             and not c.data.get("ready") and (c.data.get("not_before") is None or t >= c.data["not_before"])
             and not c.data.get("held") and not c.data.get("waiting")]
    if not open_:
        return
    open_.sort(key=lambda c: (c.deadline if c.deadline is not None else float("inf"), c.established_at))
    left = minutes / 60.0
    if "work_processes" in getattr(sim, "behavior", ()):
        _accrue_shared(sim, agent_id, open_, left, t)
        return
    for c in open_:
        need = effort_h(sim, agent_id, c) - c.data.get("hours_done", 0.0)
        use = min(need, left)
        c.data["hours_done"] = c.data.get("hours_done", 0.0) + use
        left -= use
        if c.data["hours_done"] >= c.data["effort_h"] - 1e-9:
            c.data["ready"] = True
        if left <= 1e-9:
            break


# v14 (work_processes): people interleave their pressing work (González & Mark 2004, CHI: information workers
# switch between working spheres about every 11 minutes) instead of finishing one item before touching the next.
# A focus block is shared equally among the items due within PRESSING_H hours or overdue (water-filling: what one
# item does not need goes to the others); time left over goes to the rest by deadline. Without this, one large
# overdue item absorbs every later block and everything behind it stalls for weeks. [E2 for interleaving; the
# window is E3]
PRESSING_H = 24.0


def _accrue_shared(sim, agent_id: str, open_: list, left: float, t: float) -> None:
    from simulator.institutions import work as W

    def need(c):
        return effort_h(sim, agent_id, c) - c.data.get("hours_done", 0.0)

    def give(c, h):
        c.data["hours_done"] = c.data.get("hours_done", 0.0) + h
        if h > 0 and W.process_work(sim, c):
            W.charge(sim, agent_id, h * 60.0)
        if c.data["hours_done"] >= c.data["effort_h"] - 1e-9:
            c.data["ready"] = True

    pressing = [c for c in open_ if c.deadline is not None and c.deadline <= t + PRESSING_H * 60.0] or open_[:1]
    active = [c for c in pressing if need(c) > 1e-9]
    while active and left > 1e-9:
        share = left / len(active)
        nxt = []
        for c in active:
            use = min(need(c), share)
            give(c, use)
            left -= use
            if need(c) > 1e-9:
                nxt.append(c)
        if len(nxt) == len(active):
            break
        active = nxt
    for c in open_:
        if left <= 1e-9:
            break
        if c in pressing or c.data.get("ready"):
            continue
        use = min(need(c), left)
        give(c, use)
        left -= use


# ------------------------------------------------------------------ email time
def email_cost_min(sim, agent_id: str, kind: str, key: str) -> float:
    """Minutes to write one message of this kind (ack | answer | deliver | new)."""
    E = catalog()["email"]
    r = _rng(sim.run_seed, "compose", agent_id, key)
    words = lognorm(r, E["words"].get(kind, E["words"]["new"]))
    return float(E["overhead_min"]) + words / max(lognorm(r, E["compose_wpm"]), 3.0)


def read_cost_min(sim, agent_id: str, key: str) -> float:
    return lognorm(_rng(sim.run_seed, "read", agent_id, key), catalog()["email"]["read_min"])


def sitting_min(sim, agent_id: str, kind: str, t: float) -> float:
    return lognorm(_rng(sim.run_seed, "sitting", agent_id, int(t)), catalog()["email"]["sitting_min"][kind])


def in_wrapup(sim, rt, t: float) -> bool:
    """In the last wrapup_min minutes of the person's working day (their day's end, shifted as the day is)."""
    act = rt.activity
    day = (getattr(act, "spec", None) or {}).get("day") if act else None
    if day is None or rt.shifts():
        return False
    local = sim.calendar.local(t, rt.p.schedule.tz)
    if local.weekday() >= 5:
        return False
    end_h = day["end"] + act._day(local.date())[0]
    h = local.hour + local.minute / 60.0
    return end_h - float(catalog()["email"].get("wrapup_min", 0)) / 60.0 <= h < end_h


def install(sim, spec: dict, start: float, end: float, positions: dict[str, tuple[str | None, str | None]]) -> dict:
    """Plan every full-fidelity person. positions: agent -> (organization archetype, position)."""
    sim.__dict__.setdefault("workload_spec", {})
    summary = {}
    for a, rt in sorted(sim.runtimes.items()):
        if rt.activity is None or sim.actor_types.get(a, "human") != "human":
            continue
        arch, pos = positions.get(a, (None, None))
        sim.__dict__["workload_spec"][a] = spec_for(arch, pos, rt.p.role)
        sim.__dict__.setdefault("workload_position", {})[a] = (arch, pos)
        summary[a] = {"archetype": arch, "position": pos, **plan_person(sim, rt, arch, pos, start, end),
                      **{k: v for k, v in life_roles(sim, a).items()}}
    sim.__dict__["workload_record"] = summary
    return summary


__all__ = ["install", "in_focus", "effort_h", "accrue", "email_cost_min", "read_cost_min", "sitting_min",
           "spec_for", "life_roles"]
