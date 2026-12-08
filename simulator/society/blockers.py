"""Work that depends on others (engine v1.0, behavior `blockers`).

A substantive answer or deliverable can need something the person does not have. Every blocker here is a real
dependency, decided from the person's own state, never a delay drawn to move mail:

  information   answering a question on topics the person holds no belief about (their own belief ledger B_i):
                they ask the colleague whose work covers those topics (what anyone knows of a colleague's role:
                the colleague's concerns, AgentProfile.concern_overlap), and answer when the reply has come (with
                what it told them) or the wait has lapsed (the follow-up rule: one reminder, then abandoned)
  input         starting a request on topics they hold nothing about: they request the input (data, a document,
                a figure) from that colleague, which is a request with its own effort on the colleague's side
                (society/workload.py); the work starts when the input arrives or the wait lapses
  approval      delivering work in a category the organization reserves for approval (configs/workload.yaml,
                approvals) when the person's position is not exempt: they ask their manager, whose review is a
                request of its own; the deliverable goes out after the manager's answer or a lapsed wait
Nobody reads anyone else's ledgers: whom to ask comes from roles, what is known from one's own beliefs. A person
with nobody suitable to ask answers with what they have.
"""

from __future__ import annotations

from simulator.society import workload as WL

OUTBOX_GRACE_MIN = 1440.0  # a request held in the outbox has not created its wait yet; after this it is moot
LAPSE_MIN = 2 * 1440.0  # an unanswered ask made in person lapses on the mail follow-up horizon (FOLLOW_UP_AFTER)
ASK_TYPES = ("colleague", "manager", "report")


def knows_about(rt, topics, t: float, asker: str | None = None) -> bool:
    """The person believes a claim on these topics that the asker does not already have, as far as the person
    knows: not learned from the asker and not already told to them (their own B_i, provenance and memory of
    their sends; recall is not needed to know)."""
    ts = set(topics)
    if not ts:
        return True
    floor = float((WL.catalog().get("blockers") or {}).get("min_overlap", 0.3))
    if rt.p.concern_overlap(topics) >= floor:
        return True  # the person's own area of work: they answer from expertise, not from a stored claim
    sim = rt.sim
    for cid in sim.beliefs.B(rt.id, t):
        c = sim.world.claims.get(cid)
        if c is None or c.kind == "meeting" or not ts & set(c.topics):
            continue
        rec = sim.ledger.provenance(rt.id, cid)
        if asker is not None and ((rec is not None and rec.source_agent == asker)
                                  or asker in rt.told.get(cid, set())):
            continue
        return True
    return False


def source_for(rt, topics, exclude=()) -> str | None:
    """The colleague whose role covers these topics best, from what the person knows of colleagues' work."""
    cfg = WL.catalog().get("blockers") or {}
    floor = float(cfg.get("min_overlap", 0.3))
    best, score = None, floor
    for other, r in rt.p.relationships.items():
        if r.type not in ASK_TYPES or other in exclude or other == rt.id or other not in rt.sim.mailboxes:
            continue
        op = rt.sim.profiles.get(other)
        if op is None:
            continue
        s = op.concern_overlap(topics)
        if s >= score:
            best, score = other, s
    return best


def needs_approval(rt, c) -> str | None:
    """The approver for commitment c's deliverable, when the organization reserves its category for approval and
    the person's position is not exempt; else None."""
    sim = rt.sim
    arch, pos = (sim.__dict__.get("workload_position") or {}).get(rt.id, (None, None))
    rule = ((WL.catalog().get("approvals") or {}).get(arch)) or {}
    ref = sim.acts.get(c.ref_act) if c.ref_act else None
    cat = ref.category if ref is not None else None
    if not rule or cat not in (rule.get("categories") or ()) or pos in (rule.get("exempt") or ()):
        return None
    m = rt.p.manager
    return m if m and m in sim.mailboxes and m != c.counterpart else None


def wait_on(rt, c, target: str, t: float, what: str, act_id: str | None = None) -> None:
    c.data["waiting"] = {"on": target, "since": t, "what": what, "act": act_id}
    log = rt.sim.__dict__.setdefault("blocker_log", [])
    log.append({"agent": rt.id, "commitment": c.commitment_id, "kind": c.kind, "what": what, "on": target, "t": t})


def still_waiting(sim, agent_id: str, c, t: float) -> bool:
    """Blocked: the person's request to `on` (made at or after `since`) is unanswered and not abandoned."""
    w = c.data.get("waiting")
    if not w:
        return False
    ask = sim.acts.get(w.get("act")) if w.get("act") else None
    open_ = []
    if ask is not None and ask.channel not in ("email", "chat"):
        # asked in person or by phone: no mail to wait on; the wait ends with their answer, whatever the medium,
        # or with the same follow-up horizon as mail
        if not any(x.in_reply_to == ask.act_id and x.sender == w["on"] for x in sim.acts.values()) \
                and t - w["since"] < LAPSE_MIN:
            return True
    else:
        open_ = [x for x in sim.commitments.all(agent_id) if x.kind == "awaiting_reply" and x.counterpart == w["on"]
                 and x.established_at >= w["since"] - 1e-6]
        if open_:
            if any(x.resolved_at is None for x in open_):
                return True
        elif t - w["since"] < OUTBOX_GRACE_MIN:
            return True  # still in the outbox
    done = c.data.setdefault("unblocked", [])
    done.append({"what": w["what"], "on": w["on"], "after_h": round((t - w["since"]) / 60.0, 2),
                 "outcome": next((x.outcome for x in open_ if x.resolved_at is not None), "lapsed")})
    c.data.pop("waiting", None)
    return False


def learned_from(rt, c, t: float, k: int = 3) -> tuple[str, ...]:
    """Claims on c's topics the person learned from the colleague they waited on, since they asked."""
    sim = rt.sim
    ts = set(c.topics)
    out = []
    for u in c.data.get("unblocked", ()):
        if u["what"] not in ("information", "input"):
            continue
        for cid in sorted(sim.beliefs.B(rt.id, t)):  # sorted: no dependence on set order
            cl = sim.world.claims.get(cid)
            rec = sim.ledger.provenance(rt.id, cid)
            if cl is None or rec is None or rec.source_agent != u["on"] or (ts and not ts & set(cl.topics)):
                continue
            if cid not in out and rt._shareable(cid):
                out.append(cid)
    return tuple(out[:k])


__all__ = ["learned_from", "knows_about", "source_for", "needs_approval", "wait_on", "still_waiting"]
