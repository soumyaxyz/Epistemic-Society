"""Duty-driven availability (engine v11, docs/process_spec.md 4).

Capacity comes from responsibilities and activities, never from a rate multiplier. A duty is an interval a
process puts on a person: a meeting they attend (meetings.py); later shifts, clinics, classes and market hours.
While on duty a person is unavailable for communication:
  full fidelity   check-ins run at the schedule's unavailable rate (life.rate) and act at the unavailable
                  threshold (life.act_mode): only urgent items are handled; calls to them go unanswered
  low fidelity    reading, reactions and planned sends wait until the duty ends (plus a short resume lag)
Mail that arrives meanwhile waits. Scheduling conflicts are the processes' own (participation.py: the higher
obligation wins); priorities are the engine's (priority.py); delegation is the process's.

Unmet demand is recorded per duty (answer_key/duties.jsonl): mail received during it and still unread at its
end, and every low-fidelity deferral. No numerical daily communication budget exists: it waits for defensible
evidence (docs/process_spec.md 4).
"""

from __future__ import annotations

import bisect
import math
import random

RESUME_LAG_MEDIAN_MIN = 5.0  # after a duty, a person turns back to their messages within minutes [E3]


def _reg(sim) -> dict | None:
    return sim.__dict__.get("duties")


def add(sim, agent_id: str, start: float, end: float, kind: str, source: str) -> None:
    reg = sim.__dict__.setdefault("duties", {})
    lst = reg.setdefault(agent_id, [])
    bisect.insort(lst, (start, end, kind, source))
    sim.at(end, lambda: _close(sim, agent_id, start, end, kind, source))


def busy_until(sim, agent_id: str, t: float) -> float | None:
    """End of the duty agent_id is on at t, or None."""
    reg = _reg(sim)
    if not reg:
        return None
    lst = reg.get(agent_id)
    if not lst:
        return None
    end = None
    i = bisect.bisect_right(lst, (t, float("inf"), "", ""))
    for s, e, _, _ in lst[max(0, i - 8):i]:
        if s <= t < e:
            end = e if end is None else max(end, e)
    return end


def on_kind(sim, agent_id: str, t0: float, t1: float, kind: str) -> bool:
    """agent_id holds a duty of this kind overlapping [t0, t1)."""
    reg = _reg(sim)
    if not reg:
        return False
    return any(s < t1 and t0 < e and k == kind for s, e, k, _ in reg.get(agent_id, ()))


def next_boundary(sim, agent_id: str, t: float) -> float | None:
    """The next duty start or end after t (for exact intensity sampling), or None."""
    reg = _reg(sim)
    if not reg:
        return None
    lst = reg.get(agent_id)
    if not lst:
        return None
    best = None
    i = bisect.bisect_right(lst, (t, float("inf"), "", ""))
    for s, e, _, _ in lst[max(0, i - 8):i + 2]:
        for b in (s, e):
            if b > t and (best is None or b < best):
                best = b
    return best


def resume_at(sim, agent_id: str, end: float, what: str) -> float:
    st = sim.__dict__.setdefault("duty_deferrals", {})
    st[what] = st.get(what, 0) + 1
    rng = random.Random(f"{sim.run_seed}:resume:{agent_id}:{int(end)}:{st[what]}")
    return end + RESUME_LAG_MEDIAN_MIN * math.exp(0.8 * rng.gauss(0, 1))


def _close(sim, agent_id: str, start: float, end: float, kind: str, source: str) -> None:
    box = sim.mailboxes.get(agent_id)
    arrived = waiting = 0
    if box is not None:
        try:
            items = list(box.unread())
        except Exception:  # noqa: BLE001 - a mailbox without an unread view records no backlog
            items = []
        for e in items:
            if start <= getattr(e, "delivered_at", -1) < end:
                arrived += 1
        waiting = len(items)
    sim.__dict__.setdefault("duty_log", []).append(
        {"agent": agent_id, "kind": kind, "source": source, "start": start, "end": end,
         "unread_arrived_during": arrived, "unread_at_end": waiting})
