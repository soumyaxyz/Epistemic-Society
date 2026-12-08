"""Send timing: when a composed email leaves the sender's outbox (engine v1.0, behavior `outbox`).

Every email a person writes carries three times (SemanticAct.decided_at, composed_at, t):

  decided   when the obligation or wish to write arose: a read message the person chose to answer later
            (deferred), a commitment taking hold, an intent forming, a process step reaching the person
  composed  when the person writes it: the check-in that handles the item (the writer renders here; the
            closed-world evidence is the sender's evidence at this moment)
  sent      when the message leaves the outbox and gets its Date header: by default at once; with deliberate
            delayed sending, at the sender's chosen time

Deliberate delayed sending (a client's "send later" / "do not deliver before") is a habit some people have
and most do not. A person is a scheduler with probability adoption(era) x org_norm(archetype); a scheduler
holds a message written outside their working hours with probability `habit` (drawn per person), unless the
message is urgent (crisis category, importance >= URGENT), personal or social, or part of a live exchange
(a reply to mail delivered within LIVE_MIN). A held message goes out at the sender's next working day start
plus their own offset (drawn per person). The tendency is a stated prior: Enron records send times only, so
it identifies neither composition times nor the adoption of delayed sending.

While a message waits, the commitment it would close is marked drafted (the sender does not answer the same
request twice). If someone else closed that commitment meanwhile, the sender withdraws the draft with
probability P_WITHDRAW; otherwise it goes out as written.

Automated senders, lists and other channels are unaffected. With adoption 0 every email is sent when
composed, as in engines before v1.0.
"""

from __future__ import annotations

import hashlib
import math
import random

# P(a person uses delayed sending at all), by the world's year [E3: stated prior]. 2001: Outlook/Exchange
# offered "Do not deliver before" (delivery options), used by few; 2026: Gmail (2019), Outlook (desktop delay
# delivery, web "schedule send") and Apple Mail (2022) put a send-later button in the compose window.
ERA_ADOPTION = {2001: 0.02, 2026: 0.25}
# Organization norm (multiplier on adoption) by archetype [E3]; unlisted archetypes 1.0.
ORG_NORM = {
    "university": 1.4,        # self-scheduled work at night; norms against mailing students and staff at night
    "government": 1.3,        # formal correspondence norms; business-hours communication policies
    "school": 1.3,
    "hospital": 1.0,          # shift work: off-hours mail is often someone else's working time
    "energy_trading": 0.6,    # immediacy of trading desks
    "investment_capital": 0.6,
    "law_firm": 0.8,          # client responsiveness
}
HABIT_AB = (5.0, 2.0)          # Beta: how consistently a scheduler holds off-hours mail [E3]
OFFSET_H = (0.25, 2.0)         # uniform: a scheduler's send time after the start of the working day [E3]
URGENT = 0.7                   # importance from which mail goes out at once [E3]
LIVE_MIN = 60.0                # a reply within this many minutes of the mail it answers is a live exchange [E3]
P_WITHDRAW = 0.5               # P(withdraw a held draft whose request was closed by someone else) [E3]
STEP_MIN = 15.0
HORIZON_MIN = 4 * 1440.0
NOT_HELD_CATEGORIES = ("crisis", "social", "personal")


def adoption(year: int) -> float:
    return ERA_ADOPTION[min(ERA_ADOPTION, key=lambda k: abs(k - int(year)))]


def _u(key: str) -> float:
    h = hashlib.sha256(key.encode()).digest()
    return int.from_bytes(h[:8], "little") / 2.0 ** 64


def policy(sim, agent_id: str) -> dict:
    """The person's send-later habit, drawn once from their own key: {scheduler, habit, offset_h}."""
    cache = sim.__dict__.setdefault("_send_policy", {})
    p = cache.get(agent_id)
    if p is None:
        year = getattr(sim, "era_year", None) or getattr(sim, "start_year", None) or sim.calendar.origin.year
        oid = sim.org_of.get(agent_id)
        arch = (getattr(sim, "org_archetype", None) or {}).get(oid, "default")
        base = getattr(sim, "send_later_adoption", None)  # world setting send_later_adoption overrides the era
        a = min(1.0, (adoption(year) if base is None else float(base)) * ORG_NORM.get(arch, 1.0))
        rng = random.Random(f"{sim.run_seed}:sendpolicy:{agent_id}")
        p = {"scheduler": _u(f"{sim.run_seed}:sendlater:{agent_id}") < a,
             "habit": rng.betavariate(*HABIT_AB), "offset_h": rng.uniform(*OFFSET_H), "adoption": a}
        cache[agent_id] = p
    return p


def _mode(sim, agent_id: str, t: float) -> str:
    p = sim.profiles.get(agent_id)
    return p.schedule.mode(sim.calendar, t) if p is not None else "working"


def _next_day_start(sim, agent_id: str, t: float) -> float | None:
    """The start of the sender's next working period after t (schedule), within HORIZON_MIN."""
    ti = t
    while ti < t + HORIZON_MIN:
        if _mode(sim, agent_id, ti) == "working":
            return ti
        ti += STEP_MIN
    return None


def send_time(sim, act) -> float:
    """When the composed `act` leaves the outbox (sim.env.now unless the sender holds it)."""
    t = sim.env.now
    if act.channel != "email" or sim.actor_types.get(act.sender, "human") != "human" or act.sender in sim.lists:
        return t
    p = policy(sim, act.sender)
    if not p["scheduler"]:
        return t
    if act.category in NOT_HELD_CATEGORIES or act.importance >= URGENT or _mode(sim, act.sender, t) == "working":
        return t
    if act.in_reply_to is not None:
        parent = sim.acts.get(act.in_reply_to)
        rec = parent.receptions.get(act.sender) if parent is not None else None
        got = getattr(rec, "t_received", None) if rec is not None else None
        if got is not None and t - got <= LIVE_MIN:
            return t
    rng = random.Random(f"{sim.run_seed}:hold:{act.act_id}")
    if rng.random() >= p["habit"]:
        return t
    start = _next_day_start(sim, act.sender, t)
    if start is None:
        return t
    ts = start + p["offset_h"] * 60.0
    while _mode(sim, act.sender, ts) != "working" and ts > start:  # stay inside the working period
        ts -= STEP_MIN
    return max(ts, start)


def drafted_commitments(sim, act) -> list:
    """The sender's open commitments the act would close when sent (see Simulation._close_on_send)."""
    if act.in_reply_to is None:
        return []
    return [c for c in sim.commitments.C(act.sender, sim.env.now)
            if c.ref_act == act.in_reply_to and c.resolved_at is None and c.kind in ("question", "request", "rsvp")]


def withdraw(sim, act, drafted: list) -> bool:
    """At the scheduled time: withdraw the draft if what it answers was closed by someone else meanwhile."""
    if not drafted or not all(c.resolved_at is not None for c in drafted):
        return False
    return random.Random(f"{sim.run_seed}:withdraw:{act.act_id}").random() < P_WITHDRAW


__all__ = ["ERA_ADOPTION", "ORG_NORM", "adoption", "policy", "send_time", "drafted_commitments", "withdraw"]
