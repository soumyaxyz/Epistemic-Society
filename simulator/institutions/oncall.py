"""On-call duty: a reusable process (engine v1.0, behavior `working_time`).

Being on call is an institutional assignment, separate from a person's working-time style (society/daylife.py)
and from shifts (rota.py): the organization names who holds the duty, when, for what, and how far it may
interrupt them. One instance per scope (department) per configured process:

  members          who can hold the duty (membership selectors, engine.select)
  period           holders rotate in a seeded order, one per period of `days`, handing over on `weekday` at `hour`
  hours            off: the duty covers the holder's time off work (nights, weekends; at work they are working
                   anyway); all: around the clock
  remit            the categories (and optionally topics) the duty answers for
  act_threshold    while on call and off work, items in the remit are handled at this priority threshold (the
                   working one by default) instead of the off-duty one; everything else waits as for anyone off
  interrupt        an event in the remit whose impact reaches this wakes the holder (life.on_acquire)

Everything outside the remit stays as off duty: learning something while on call does not oblige a response
unless it is the duty's business. Each period is logged (answer_key/processes.jsonl, step oncall_period).
"""

from __future__ import annotations

import bisect
import random
from datetime import datetime, timedelta

from simulator.institutions import engine as E

WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def _reg(sim) -> dict:
    return sim.__dict__.setdefault("oncall", {})


def add(sim, agent_id: str, start: float, end: float, duty: dict) -> None:
    bisect.insort(_reg(sim).setdefault(agent_id, []), (start, end, duty["id"], duty))


def holding(sim, agent_id: str, t: float) -> dict | None:
    """The on-call duty agent_id holds at t, or None."""
    lst = sim.__dict__.get("oncall", {}).get(agent_id)
    if not lst:
        return None
    i = bisect.bisect_right(lst, (t, float("inf"), "￿", {}))
    for s, e, _, d in lst[max(0, i - 4):i]:
        if s <= t < e:
            return d
    return None


def in_remit(duty: dict, category: str | None, topics=()) -> bool:
    remit = duty.get("remit") or {}
    if category in (remit.get("categories") or ()):
        return True
    tp = set(remit.get("topics") or ())
    return bool(tp and tp & set(topics or ()))


def install_oncall(sim, cfg: dict, proc: dict, oid: str, members: list[str], positions: dict[str, str],
                   start: float, end: float, dept_names: dict | None = None) -> int:
    groups: dict[str, list[str]] = {}
    for a in members:
        d = sim.profiles[a].department
        if d:
            groups.setdefault(d, []).append(a)
    n = 0
    for d, people in sorted(groups.items()):
        pool = E.select(sim, people, proc.get("members"), positions, f"{sim.run_seed}:oncall:{proc['id']}:{d}")
        if len(pool) < int(proc.get("min_members", 2)):
            continue
        label = proc.get("name", proc["id"]).format(scope=(dept_names or {}).get(d, d.replace("_", " ")))
        duty = {"id": f"{proc['id']}:{d}", "label": label, "hours": proc.get("hours", "off"),
                "remit": proc.get("remit") or {}, "act_threshold": proc.get("act_threshold"),
                "interrupt": float(proc.get("interrupt", 0.5))}
        _plan(sim, proc, duty, pool, start, end)
        n += 1
    return n


def _plan(sim, proc: dict, duty: dict, pool: list[str], start: float, end: float) -> None:
    cal = sim.calendar
    per = proc.get("period") or {}
    days = float(per.get("days", 7))
    wd = WEEKDAYS.index(per.get("weekday", "Mon"))
    hour = float(per.get("hour", 8.0))
    tz = sim.profiles[pool[0]].schedule.tz
    order = list(pool)
    random.Random(f"{sim.run_seed}:oncall-order:{duty['id']}").shuffle(order)
    d0 = cal.local(start, tz).date()
    d0 -= timedelta(days=(d0.weekday() - wd) % 7)  # the handover before the start
    t = cal.minutes(datetime(d0.year, d0.month, d0.day, int(hour), int(round(hour % 1 * 60)), tzinfo=cal.zone(tz)))
    k = 0
    while t < end:
        t1 = t + days * 1440.0
        who = order[k % len(order)]
        add(sim, who, max(t, start), t1, duty)
        E.log(sim, process=duty["id"], step="oncall_period", agent=who, start=max(t, start), end=t1, t=max(t, start))
        t, k = t1, k + 1


__all__ = ["holding", "in_remit", "install_oncall"]
