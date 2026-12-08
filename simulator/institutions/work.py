"""Work processes: the institution's recurring work creates reasons to communicate (engine v14, `work_processes`).

Completes build steps 4-5 of the v11 process specification. Each process type is data in the institution
configuration (configs/<archetype>.yaml, key `work:`); nothing here names an institution.

  cycle           a recurring deliverable: every occurrence of a cadence (daily, weekly, monthly, or a named date
                  set of the scenario's `calendars:`, e.g. a grant deadline or the start of term) gives its owner a
                  task commitment `lead_h` before it is due; the owner does the work in their own time (workload,
                  blockers) and sends the deliverable to the process's recipients when it is done. Reporting
                  (a daily position report, a weekly census, a monthly budget variance) is a cycle.
  queue           work arrives from requesters to handlers: each requester raises requests at `rate_per_day` per
                  working day (Poisson), at a moment they are at work, as an ordinary request act to their
                  assigned handler. A request still open `sla_h` after it was made is escalated by the requester to
                  the handler's supervisor (Cc the handler). The handler may not answer at all: the escalation is
                  what an unanswered request leads to.
  circulation     a document goes around: the author drafts it (task), then each approver in `chain` in order is
                  asked to review and approve it (request with a task); the next step starts only when the previous
                  one delivered; after the last approval the author distributes the final document. A chain whose
                  step is never completed stalls: nothing is forced.
  event_response  an organization's response to outside events: a person in a responder position who ACQUIRES an
                  event claim of a listed category at or above `min_severity` (through news, a colleague, the
                  record) takes on a commitment (a situation report, a notice) to the configured recipients. The
                  organization never asserts anything and nobody responds to what they have not learned.

Recipients: `supervisor` (the owner's manager), `department` (the owner's department colleagues placed in the
process), `list` (a distribution list of the scope), or a member selector ({positions: [...], n: k}).

Each value records its evidence (docs/evidence/processes.yaml) or is an author prior [E3]. Rates are E3 unless a
source is named. There is no quota: a process produces mail only through people doing the work.
"""

from __future__ import annotations

import math
import random
import re

from simulator.institutions import duties as DU
from simulator.institutions import engine as E
from simulator.institutions import meetings as M

WORK_TYPES = ("cycle", "queue", "circulation")
# Assigned work: a request a process routes to the person whose job it is (a queue's handler, a reviewer in an
# approval chain) is an obligation, not discretionary mail: the calibrated reply decision (whether an email gets
# answered at all) does not apply to it. Whether and when the work is done is still the person's own (workload,
# blockers, absence), so an assigned request can still go unanswered and be escalated.
ASSIGNED_INTENTS = frozenset({"proc_queue", "proc_review"})


def assigned(act, agent: str) -> bool:
    return getattr(act, "intent", None) in ASSIGNED_INTENTS and agent in getattr(act, "to", ())


# ------------------------------------------------------------------ time on assigned work (displacement)
# Working hours do not grow with assigned work: time a person spends on process work (focus hours on process
# tasks and handled requests, reading assigned requests, writing process mail) is time they do not spend at the
# desk where discretionary messages arise. life.py subtracts it from the working exposure that drives the
# spontaneous intent stream (Poisson rate x exposure); time beyond the exposure carries to the next check-in.
# [E3: the mechanism (fixed working time) follows the workload model; DISPLACEMENT = 1 hour for 1 hour]
DISPLACEMENT = 1.0


def is_work_ref(sim, act_id) -> bool:
    a = sim.acts.get(act_id) if act_id else None
    return a is not None and (a.intent or "").startswith("proc_")


def process_act(sim, intent, in_reply_to) -> bool:
    """A message that is part of process work: a process intent, or a reply to a process request."""
    return bool(intent and str(intent).startswith("proc_")) or is_work_ref(sim, in_reply_to)


def process_work(sim, c) -> bool:
    """A commitment that is process work: a process task, or a request a process routed to its holder."""
    return bool(c.data.get("process")) or is_work_ref(sim, c.ref_act)


def charge(sim, agent: str, minutes: float) -> None:
    if minutes > 0:
        d = sim.__dict__.setdefault("work_minutes", {})
        d[agent] = d.get(agent, 0.0) + minutes * DISPLACEMENT
        tot = sim.__dict__.setdefault("work_minutes_total", {})
        tot[agent] = tot.get(agent, 0.0) + minutes


def displace(sim, agent: str, w_hours: float) -> float:
    """Working exposure (hours) left for discretionary messages after the assigned work done since the last draw."""
    d = sim.__dict__.get("work_minutes")
    if not d or not d.get(agent):
        return w_hours
    owed = d[agent] / 60.0
    used = min(owed, w_hours)
    d[agent] = (owed - used) * 60.0
    rec = sim.__dict__.setdefault("displaced_hours", {})
    rec[agent] = rec.get(agent, 0.0) + used
    return w_hours - used


def _send(sim, sender: str, to, speech_act: str, **kw):
    """E.send for a process message a person writes: its writing time is time on assigned work."""
    out = E.send(sim, sender, to, speech_act, **kw)
    rt = sim.runtimes.get(sender)
    if out is not None and rt is not None and "workload" in sim.behavior and kw.get("medium", "email") in (
            "email", "workspace"):
        from simulator.society import workload as WL
        m = WL.email_cost_min(sim, sender, "new", f"proc:{getattr(out, 'act_id', '')}")
        rt._spent += m
        charge(sim, sender, m)
    return out


# ------------------------------------------------------------------ queue outcomes: acknowledged vs resolved
def _queue_listen(sim) -> dict:
    """request act_id -> outcome record; an act listener marks the first reply (acknowledged) and the first work
    product, an answer or inform that is not an acceptance (resolved)."""
    d = sim.__dict__.get("queue_items")
    if d is None:
        d = sim.__dict__["queue_items"] = {}

        def listen(act, d=d):
            rec = d.get(act.in_reply_to)
            if rec is None or act.sender != rec["handler"]:
                return
            if rec["ack_t"] is None:
                rec["ack_t"] = act.t
            if rec["resolved_t"] is None and act.speech_act in ("answer", "inform") and act.intent != "accept":
                rec["resolved_t"] = act.t
        sim.act_listeners.append(listen)
    return d


def queue_summary(sim, end: float | None = None) -> dict:
    """Per process: requests, acknowledged and resolved shares, median hours to each, by medium."""
    out: dict = {}
    for rec in (sim.__dict__.get("queue_items") or {}).values():
        k = (rec["process"], rec["medium"])
        o = out.setdefault(k, {"process": rec["process"], "medium": rec["medium"], "requests": 0, "acknowledged": 0,
                               "resolved": 0, "ack_h": [], "resolved_h": [], "escalated": 0})
        o["requests"] += 1
        o["escalated"] += int(rec.get("escalated", False))
        if rec["ack_t"] is not None:
            o["acknowledged"] += 1
            o["ack_h"].append((rec["ack_t"] - rec["t"]) / 60.0)
        if rec["resolved_t"] is not None:
            o["resolved"] += 1
            o["resolved_h"].append((rec["resolved_t"] - rec["t"]) / 60.0)
    rows = []
    for o in out.values():
        for key in ("ack_h", "resolved_h"):
            v = sorted(o.pop(key))
            o[key.replace("_h", "_median_h")] = round(v[len(v) // 2], 2) if v else None
        n = o["requests"] or 1
        o["acknowledged_share"] = round(o["acknowledged"] / n, 3)
        o["resolved_share"] = round(o["resolved"] / n, 3)
        rows.append(o)
    return {"queues": sorted(rows, key=lambda r: (r["process"], r["medium"])),
            "note": "medium workspace = record system: acknowledged/resolved there are unobserved in the corpus"}


def channel_shares(sim) -> dict:
    """Observability: the share of people's acts on each channel. Only email reaches the corpus; meetings, calls,
    chat, the record system and the direct channel are real communication the corpus does not observe."""
    from collections import Counter
    human = {a for a in sim.profiles if sim.actor_types.get(a, "human") == "human"}
    n = Counter(a.channel for a in sim.acts.values() if a.sender in human and getattr(a, "status", None) != "rejected")
    tot = sum(n.values()) or 1
    return {"acts": dict(sorted(n.items())), "share": {k: round(v / tot, 4) for k, v in sorted(n.items())},
            "observed_share": round(n.get("email", 0) / tot, 4),
            "note": "acts by people (not automated identities); email is the observed channel"}


def summary(sim) -> dict:
    """Work-process record for the answer key and run stats (v14)."""
    tot = sim.__dict__.get("work_minutes_total") or {}
    disp = sim.__dict__.get("displaced_hours") or {}
    return {**queue_summary(sim), "channels": channel_shares(sim),
            "observation": sim.__dict__.get("observation_plan"),
            "assigned_work_hours": {"people": len(tot), "total": round(sum(tot.values()) / 60.0, 1)},
            "displaced_exposure_hours": {"people": len(disp), "total": round(sum(disp.values()), 1)}}


# ------------------------------------------------------------------ helpers
def _rng(sim, *key) -> random.Random:
    return random.Random(":".join(map(str, (sim.run_seed, "work", *key))))


def _poisson(r: random.Random, lam: float) -> int:
    if lam <= 0:
        return 0
    n, p, limit = 0, 1.0, math.exp(-min(lam, 30.0))
    while True:
        p *= r.random()
        if p <= limit:
            return n
        n += 1


def _tz(sim, a: str):
    p = sim.profiles.get(a)
    return p.schedule.tz if p is not None else None


def _date(sim, t: float, a: str) -> str:
    d = sim.calendar.local(t, _tz(sim, a))
    return f"{d:%B} {d.day}"


def _topics(sim, a: str, given) -> tuple[str, ...]:
    if given:
        return tuple(given)
    c = sim.profiles[a].concerns
    return tuple(t for t, _ in sorted(c.items(), key=lambda x: (-x[1], x[0]))[:1])


def hooks(sim) -> dict:
    """commitment_id -> callback(act) run by the life loop when that task commitment delivers (life.py)."""
    return sim.__dict__.setdefault("work_hooks", {})


def _pending(sim) -> dict:
    """request act_id -> (what counts, callback(reply act)), fired by the act listener on the first reply that
    counts: "reply" = any reply (an acknowledgement included), "delivered" = the work product itself."""
    d = sim.__dict__.get("work_pending")
    if d is None:
        d = sim.__dict__["work_pending"] = {}

        def listen(act, d=d):
            if act.in_reply_to not in d:
                return
            need, fn = d[act.in_reply_to]
            if need == "delivered" and not (act.speech_act in ("answer", "inform") and act.intent != "accept"):
                return
            del d[act.in_reply_to]
            fn(act)
        sim.act_listeners.append(listen)
    return d


def supervisor(sim, a: str) -> str | None:
    m = sim.profiles[a].manager
    return m if m in sim.profiles and m != a else None


def next_working(sim, who: str, t: float, limit_days: float = 4.0) -> float | None:
    """The person's next moment at work after t, in 15-minute steps (activity-level draw as meetings.py)."""
    ex = E.executor(sim, who)
    act = getattr(ex, "activity", None)
    p = sim.profiles.get(who)
    if p is None:
        return None
    rng = random.Random(f"{sim.run_seed}:worktime:{who}:{t:.3f}")
    ti, limit = t, t + limit_days * 1440
    while ti < limit:
        if E.mode_at(sim, who, ti) == "working":
            lvl = act.level(sim.calendar.local(ti, p.schedule.tz)) if act is not None else 1.0
            if rng.random() < 0.5 * lvl:
                return ti
        ti += 15.0
    return None


def working_slots(sim, who: str, day_start: float) -> list[float]:
    """The person's working 15-minute slots on the local day starting at day_start."""
    out, ti = [], day_start
    while ti < day_start + 1440:
        if E.mode_at(sim, who, ti) == "working":
            out.append(ti)
        ti += 15.0
    return out


def recipients(sim, spec, owner: str, people: list[str], positions: dict, key: str, list_id: str | None) -> list[str]:
    if spec in (None, "supervisor"):
        s = supervisor(sim, owner)
        return [s] if s else []
    if spec == "list":
        return [list_id] if list_id else [a for a in people if a != owner]
    if spec == "department":
        d = sim.profiles[owner].department
        return [a for a in people if a != owner and sim.profiles[a].department == d]
    if isinstance(spec, dict):
        return [a for a in E.select(sim, people, spec, positions, key) if a != owner]
    return []


def due_times(sim, cadence: dict, start: float, end: float, tz, calendars: dict) -> list[float]:
    """Due times of a cadence: meetings.occurrences, or the dates of a named scenario calendar at `hour`."""
    if cadence.get("calendar"):
        h = float(cadence.get("hour", 17.0))
        out = []
        from datetime import datetime
        for d in calendars.get(cadence["calendar"], []) or []:
            local = datetime.fromisoformat(str(d)).replace(hour=int(h), minute=int(round((h % 1) * 60)),
                                                           tzinfo=sim.calendar.zone(tz))
            t = sim.calendar.minutes(local)
            if start <= t < end:
                out.append(t)
        return sorted(out)
    return M.occurrences(sim, cadence, start, end, tz)


# ------------------------------------------------------------------ deliver a task: full or low fidelity
def give_task(sim, owner: str, *, due: float, description: str, deliverable: str, to: list[str], topics,
              key: str, weight: float = 0.6, medium: str = "email", intent: str = "proc_deliver",
              not_before: float | None = None, on_done=None, process: str = "") -> None:
    """A task for `owner`: a commitment in the life loop (full fidelity) or, for a low-fidelity person, the
    deliverable at a moment at work before it is due, with P = their reply rate."""
    to = [r for r in to if r and r != owner and r in sim.mailboxes]
    if owner in sim.runtimes:
        c = sim.add_commitment(owner, "task", deadline=due, description=description,
                               counterpart=to[0] if to else None, topics=tuple(topics), weight=weight, effort=1,
                               task=key, not_before=not_before, source_event=f"process.{key}")
        c.data.update({"deliver_to": list(to), "deliverable": deliverable, "medium": medium, "intent": intent,
                       "process": process})
        if on_done is not None:
            hooks(sim)[c.commitment_id] = on_done
        return
    lo = sim.lofi.get(owner)
    if lo is None or lo.promoted_at is not None or not to:
        return
    r = _rng(sim, "lofi_task", key)
    if r.random() >= float(getattr(lo, "reply_rate", 0.5) or 0.5):
        return
    lo_t = not_before if not_before is not None else sim.env.now
    at = lo_t + r.uniform(0.1, 0.9) * max(due - lo_t, 60.0)

    def done():
        busy = DU.busy_until(sim, owner, sim.env.now)
        if busy is not None:
            sim.at(DU.resume_at(sim, owner, busy, "task"), done)
            return
        cid = sim.originate(owner, deliverable, kind="deliverable", topics=tuple(topics))
        out = E.send(sim, owner, to, "inform", medium=medium, claims=(cid,), topics=tuple(topics), intent=intent)
        E.log(sim, process=process, step="deliver", agent=owner, key=key, t=sim.env.now, fidelity="low")
        if on_done is not None:
            on_done(out)
    sim.at(max(at, sim.env.now), done)


# ------------------------------------------------------------------ cycle
def install_cycle(sim, cfg, proc, oid, people, positions, start, end, calendars, list_id) -> int:
    owners = E.select(sim, people, proc.get("owner"), positions, f"{sim.run_seed}:cycle:{proc['id']}:{oid}")
    if proc.get("per", "person") == "scope":
        owners = owners[:1]
    lead = float(proc.get("lead_h", 4.0)) * 60.0
    n = 0
    for a in owners:
        to = recipients(sim, proc.get("to"), a, people, positions, f"{proc['id']}:{a}:to", list_id)
        if not to:
            continue
        topics = _topics(sim, a, proc.get("topics"))
        for T in due_times(sim, proc.get("cadence") or {}, start, end, _tz(sim, a), calendars):
            key = f"{proc['id']}:{a}@{int(T)}"
            date = _date(sim, T, a)
            name = sim.profiles[a].name
            fmt = {"date": date, "name": name, "scope": proc.get("scope_label", "")}

            def open_task(a=a, T=T, key=key, fmt=fmt, to=to, topics=topics):
                if E.mode_at(sim, a, sim.env.now) == "unavailable" and E.mode_at(sim, a, T) == "unavailable":
                    return  # away for the whole window (leave, vacation): someone else covers, unobserved
                give_task(sim, a, due=T, description=proc.get("task", proc["deliverable"]).format(**fmt),
                          deliverable=proc["deliverable"].format(**fmt), to=to, topics=topics, key=key,
                          weight=float(proc.get("weight", 0.6)), medium=proc.get("medium", "email"),
                          not_before=T - lead, process=proc["id"])
                E.log(sim, process=proc["id"], step="cycle_open", agent=a, key=key, due=T, t=sim.env.now)
            sim.at(max(T - lead, sim.env.now), open_task)
            n += 1
    return n


# ------------------------------------------------------------------ queue
def install_queue(sim, cfg, proc, oid, people, positions, start, end, calendars, list_id) -> int:
    key0 = f"{sim.run_seed}:queue:{proc['id']}:{oid}"
    handlers = E.select(sim, people, proc.get("handler"), positions, key0 + ":h")
    if not handlers:
        return 0
    reqs = E.select(sim, people, proc.get("requesters"), positions, key0 + ":r") if proc.get("requesters") else []
    if proc.get("outside"):  # outside contacts of the handlers, by relationship type (clients, vendors, partners)
        types = set(proc["outside"])
        for h in handlers:
            for o, r in sorted(sim.profiles[h].relationships.items()):
                if r.type in types and o in sim.profiles and sim.profiles[o].org != oid:
                    reqs.append(o)
    reqs = sorted(set(r for r in reqs if r not in handlers or len(handlers) > 1))
    if not reqs:
        return 0
    rate = float(proc.get("rate_per_day", 0.3))
    sla = float(proc.get("sla_h", 24.0)) * 60.0
    nouns = proc.get("nouns") or ["{t}"]
    n = 0
    day = start - (start % 1440)
    while day < end:
        for q in reqs:
            r = _rng(sim, "queue", proc["id"], q, int(day))
            k = _poisson(r, rate)
            if not k:
                continue
            slots = working_slots(sim, q, day)
            if not slots:
                continue
            for i in range(k):
                t = r.choice(slots) + r.uniform(0, 15.0)
                if not (start <= t < end):
                    continue
                own = [h for h in handlers if h != q]
                if not own:
                    continue
                h = own[int.from_bytes(f"{q}:{proc['id']}".encode(), "little") % len(own)]  # the requester's desk
                sim.at(t, lambda q=q, h=h, i=i, r=random.Random(r.random()):
                       _raise(sim, proc, q, h, i, r, sla, nouns))
                n += 1
        day += 1440
    return n


def _raise(sim, proc, q, h, i, r, sla, nouns) -> None:
    topics = _topics(sim, q, proc.get("topics"))
    noun = r.choice(nouns).format(t=(topics[0] if topics else "work").replace("_", " "))
    due = sim.env.now + float(proc.get("due_h", proc.get("sla_h", 24.0))) * 60.0
    out = _send(sim, q, [h], "request", medium=proc.get("medium", "email"), topics=topics,
                task={"noun": noun, "due": due, "effort": int(proc.get("effort", 1))},
                intent="proc_queue", category="routine")
    E.log(sim, process=proc["id"], step="request", agent=q, handler=h, t=sim.env.now)
    if out is None or getattr(out, "act_id", None) is None:
        return
    state = {"answered": False}
    _pending(sim)[out.act_id] = ("reply", lambda act, state=state: state.update(answered=True))
    _queue_listen(sim)[out.act_id] = {"process": proc["id"], "medium": getattr(out, "channel", "email"),
                                      "handler": h, "t": sim.env.now, "ack_t": None, "resolved_t": None}
    boss = supervisor(sim, h) if h in sim.profiles else None
    # escalation by email only for requests made by email; a request in a record system (an order or consult in
    # the health record) is chased by phone or page, off the record [E3]
    if boss and boss != q and proc.get("escalate", True) and getattr(out, "channel", "email") == "email":
        def escalate(out=out, state=state):
            if state["answered"]:
                return
            qi = sim.__dict__.get("queue_items", {}).get(out.act_id)
            if qi is not None:
                qi["escalated"] = True
            _send(sim, q, [boss], "request", medium="email", topics=topics, cc=(h,), refs=(),
                  task={"noun": f"help getting {noun} (asked of {sim.profiles[h].name}, still open)",
                        "due": sim.env.now + 1440, "effort": 1}, intent="proc_escalate", category="routine")
            E.log(sim, process=proc["id"], step="escalate", agent=q, handler=h, to=boss, t=sim.env.now)
        t2 = next_working(sim, q, sim.env.now + sla) or (sim.env.now + sla)
        sim.at(t2, escalate)


# ------------------------------------------------------------------ circulation
def install_circulation(sim, cfg, proc, oid, people, positions, start, end, calendars, list_id) -> int:
    key0 = f"{sim.run_seed}:circ:{proc['id']}:{oid}"
    authors = [a for a in E.select(sim, people, proc.get("author"), positions, key0 + ":a") if a in sim.runtimes]
    if proc.get("per", "scope") == "scope":
        authors = authors[:1]
    n = 0
    for a in authors:
        for T in due_times(sim, proc.get("cadence") or {}, start, end, _tz(sim, a), calendars):
            sim.at(T, lambda a=a, T=T: _circulate(sim, proc, a, T, people, positions, list_id))
            n += 1
    return n


def _circulate(sim, proc, author, T, people, positions, list_id) -> None:
    key = f"{proc['id']}:{author}@{int(T)}"
    fmt = {"date": _date(sim, T, author), "name": sim.profiles[author].name, "scope": proc.get("scope_label", "")}
    doc = proc["document"].format(**fmt)
    topics = _topics(sim, author, proc.get("topics"))
    chain: list[str] = []
    for j, step in enumerate(proc.get("chain") or ["supervisor"]):
        prev = chain[-1] if chain else author
        if step == "supervisor":
            nxt = supervisor(sim, prev)
        else:
            sel = recipients(sim, step, author, people, positions, f"{key}:c{j}", None)
            nxt = sel[0] if sel else None
        if nxt and nxt not in chain and nxt != author:
            chain.append(nxt)
    final_to = recipients(sim, proc.get("distribute", "department"), author, people, positions, f"{key}:d", list_id)
    draft_due = T + float(proc.get("draft_days", 3)) * 1440
    review_h = float(proc.get("review_days", 2)) * 1440
    E.log(sim, process=proc["id"], step="circulation_start", agent=author, chain=list(chain), t=sim.env.now)

    def step(j: int, _act=None):
        if j >= len(chain):
            if final_to:
                give_task(sim, author, due=sim.env.now + 1440, description=f"send out the final {doc}",
                          deliverable=f"The final {doc} is approved and attached", to=final_to, topics=topics,
                          key=f"{key}:final", process=proc["id"], intent="proc_distribute")
            E.log(sim, process=proc["id"], step="circulation_done", agent=author, t=sim.env.now)
            return
        who = chain[j]
        out = _send(sim, author, [who], "request", medium="email", topics=topics,
                    task={"noun": f"your review and approval of the {doc}", "due": sim.env.now + review_h,
                          "effort": 1}, intent="proc_review", category="routine")
        E.log(sim, process=proc["id"], step="review_request", agent=author, to=who, t=sim.env.now)
        if out is not None and getattr(out, "act_id", None):
            _pending(sim)[out.act_id] = ("delivered", lambda act, j=j: step(j + 1, act))

    # drafting is the author's own work (no mail); when it is done the first review request goes out
    give_task(sim, author, due=draft_due, description=f"draft the {doc}", deliverable=f"Draft {doc}",
              to=[], topics=topics, key=f"{key}:draft", process=proc["id"], intent="proc_draft",
              on_done=lambda act: step(0, act))


# ------------------------------------------------------------------ event responses
def install_event_responses(sim, cfg, oid, people, positions, list_id) -> int:
    """Register each responder's duties; the life loop calls respond() when the responder acquires an event."""
    duties = sim.__dict__.setdefault("event_duties", {})
    n = 0
    for er in cfg.get("event_responses") or []:
        for a in E.select(sim, people, er.get("responder"), positions, f"{sim.run_seed}:er:{er['id']}:{oid}"):
            to = recipients(sim, er.get("to", "department"), a, people, positions, f"{er['id']}:{a}", list_id)
            if to:
                duties.setdefault(a, []).append({**er, "_to": to, "_org": oid})
                n += 1
    return n


def respond(sim, agent: str, cid: str, claim, ev: dict, t: float, impact: float | None = None) -> None:
    """A responder acquired an event claim: take on the configured response once per event, if the event is of a
    listed category, severe enough, and close enough to them: its impact on this person (severity x closeness:
    scope, place, concerns; life.impact) reaches min_impact (default: the level at which news creates intents)."""
    from simulator.engine.priority import PRIORS
    for er in sim.__dict__.get("event_duties", {}).get(agent, ()):
        cats = er.get("categories")
        if cats and claim.category not in cats:
            continue
        if float(ev.get("severity", 0.0)) < float(er.get("min_severity", 0.5)):
            continue
        if impact is not None and impact < float(er.get("min_impact", PRIORS["intent_impact"])):
            continue
        orgs = ev.get("orgs") or ()
        if orgs and er["_org"] not in orgs:
            continue
        key = f"{er['id']}:{agent}:{ev.get('id', cid)}"
        done = sim.__dict__.setdefault("event_responded", set())
        if key in done:
            continue
        done.add(key)
        text = sim.world.claims[cid].content if hasattr(sim.world.claims[cid], "content") else cid
        ev_text = str(text).rstrip(".")
        if ev_text.split(" ", 1)[0] in ("The", "A", "An"):
            ev_text = ev_text[0].lower() + ev_text[1:]
        fmt = {"event": ev_text, "name": sim.profiles[agent].name}
        give_task(sim, agent, due=t + float(er.get("due_h", 4.0)) * 60.0,
                  description=er.get("task", "respond to {event}").format(**fmt),
                  deliverable=er["deliverable"].format(**fmt), to=list(er["_to"]),
                  topics=tuple(claim.topics) or _topics(sim, agent, er.get("topics")), key=key,
                  weight=float(er.get("weight", 0.8)), process=er["id"], intent="proc_event_response")
        E.log(sim, process=er["id"], step="event_response", agent=agent, event=ev.get("id", cid), t=t)


# ------------------------------------------------------------------ installation (institutions/engine.install)
def install(sim, cfg: dict, oid: str, members: list[str], positions: dict, start: float, end: float,
            depts: dict, calendars: dict, domain: str | None) -> int:
    n = 0
    for proc in cfg.get("work") or []:
        typ = proc.get("type")
        if typ not in WORK_TYPES:
            continue
        groups: dict[str, list[str]] = {}
        if proc.get("scope", "organization") == "department":
            rx = re.compile(proc["departments"]) if proc.get("departments") else None
            for a in members:
                d = sim.profiles[a].department
                if d and (rx is None or rx.search((depts.get(d) or d).lower())):
                    groups.setdefault(d, []).append(a)
        else:
            groups[oid] = list(members)
        for gid, people in sorted(groups.items()):
            if len(people) < int(proc.get("min_members", 1)):
                continue
            list_id = None
            if "list" in (proc.get("to"), proc.get("distribute")) and len(people) >= M.LIST_MIN:
                list_id = f"list_{proc['id']}_{gid}"
                if list_id not in sim.lists:
                    sim.add_list(list_id, f"{proc.get('name', proc['id'])} ({depts.get(gid, gid)})",
                                 subscribers=sorted(people), domain=domain or None, org=oid)
            p2 = {**proc, "scope_label": depts.get(gid, gid.replace("_", " "))}
            fn = {"cycle": install_cycle, "queue": install_queue, "circulation": install_circulation}[typ]
            k = fn(sim, cfg, p2, oid, people, positions, start, end, calendars, list_id)
            E.log(sim, process=f"{proc['id']}:{gid}", step="install", type=typ, people=len(people), planned=k,
                  t=start)
            n += k
    n += install_event_responses(sim, cfg, oid, members, positions, None)
    return n
