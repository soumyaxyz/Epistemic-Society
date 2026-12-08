"""Delivered and stored mail (engine v14, `motivated_deletion`; DECISIONS-2026-12-07 point 3').

Two states:
  delivered   every message that reached someone: the simulator's complete record (answer_key/messages.jsonl,
              mailbox entries). Never altered.
  stored      what a tracked person's mailbox still holds at the end of the run: the exported corpus
              (mailboxes/). Filing, archiving, ignoring or leaving mail unread removes nothing.

People hardly ever delete mail. Spam, which mail systems delete automatically, is not generated. The exception is
motivated deletion: rare, and decisive where it happens (removing evidence). It is an action a person takes for a
reason, declared in the scenario (`motives:`), never a background rate:

  motives:
    - id: cover_up
      who: [agent_id, ...]            # the people who hold the motive
      trigger: CLAIM-ID               # the motive becomes active when the person ACQUIRES this claim
      topics: [deals, regulatory]     # what they delete: messages on these topics ...
      senders: [agent_id, ...]        # ... or from/to these people (optional)
      before_trigger: true            # only mail they hold from before the trigger (default true)
      delay_h: [1, 48]                # when they do it: at a moment at work within this window (uniform)

Every deletion is logged with its motive, trigger and provenance (answer_key/deletions.jsonl), so the ground truth
stays auditable when the stored mailbox no longer shows the message.
"""

from __future__ import annotations

import random


def install(sim, spec: dict) -> int:
    motives = {}
    for m in spec.get("motives") or []:
        for a in m.get("who") or []:
            motives.setdefault(a, []).append(m)
    sim.__dict__["motives"] = motives
    sim.__dict__.setdefault("deletion_log", [])
    return sum(len(v) for v in motives.values())


def on_acquire(sim, agent: str, cid: str, t: float) -> None:
    for m in (getattr(sim, "motives", {}) or {}).get(agent, ()):
        if m.get("trigger") != cid:
            continue
        key = (agent, m["id"])
        done = sim.__dict__.setdefault("motives_active", set())
        if key in done:
            continue
        done.add(key)
        lo, hi = (m.get("delay_h") or [1, 48])[:2]
        r = random.Random(f"{sim.run_seed}:motive:{m['id']}:{agent}")
        at = t + r.uniform(float(lo), float(hi)) * 60.0
        sim.at(at, lambda m=m, t0=t: delete(sim, agent, m, t0, cid))


def matches(sim, agent: str, msg, m: dict) -> bool:
    act = sim.acts.get(msg.act_id)
    if act is None:
        return False
    if set(m.get("topics") or ()) & set(act.topics):
        return True
    ppl = set(m.get("senders") or ())
    return bool(ppl and (act.sender in ppl or ppl & set(act.recipients)))


def delete(sim, agent: str, m: dict, t_trigger: float, cid: str) -> int:
    t = sim.env.now
    mb = sim.mailboxes.get(agent)
    if mb is None:
        return 0
    n = 0
    for e in mb.entries:
        if getattr(e, "deleted_at", None) is not None:
            continue
        if m.get("before_trigger", True) and e.delivered_at > t_trigger:
            continue
        msg = sim.messages.get(e.message_id)
        if msg is None or not matches(sim, agent, msg, m):
            continue
        e.deleted_at = t
        n += 1
        sim.deletion_log.append({"agent": agent, "message_id": e.message_id, "folder": e.folder, "t": t,
                                 "motive": m["id"], "trigger": cid, "trigger_acquired_at": t_trigger,
                                 "evidence": sim.ledger.provenance(agent, cid).channel
                                 if sim.ledger.provenance(agent, cid) else None})
    return n
