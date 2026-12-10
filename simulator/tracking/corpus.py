"""Corpus writer: D_observable (tracked mailboxes) plus G_ground_truth (answer key).

Layout under OUT/:
  mailboxes/<agent>/inbox/NNNNN.eml, sent/NNNNN.eml   RFC 822 messages (maildir-style files)
  mailboxes/<agent>/messages.jsonl                   the same messages as JSON (folder, headers, body)
  answer_key/world.json            every claim with its fluent versions (W over time), kinds, protected labels
  answer_key/events.jsonl          the complete event log
  answer_key/acts.jsonl            every semantic act on every channel, with per-recipient receptions
  answer_key/messages.jsonl        every email (tracked or not): headers, text (no claim tags, D1), the
                                   harness record (intended claims, refs), extracted codename claims,
                                   authorizing evidence, audit outcome
  answer_key/knowledge.jsonl       every H_i record (channel, mode, source, artifact, parents)
  answer_key/snapshots.jsonl       per agent per day: H, K*, B, open C
  answer_key/commitments.jsonl     every commitment with its lifecycle and outcome
  answer_key/missed.json           missed deadlines with their cause
  answer_key/provenance.json       the provenance DAG (nodes, edges, invalidated)
  answer_key/observability.json    per tracked agent and known claim: mailbox / background_only / self_only
  answer_key/protected.json        protected-fact labels
  answer_key/audit.jsonl, rejected.jsonl, reads.jsonl, meetings.json, calls.json, news.json
  stats.json, scenario.frozen.yaml, manifest.json (simulator.runlog.Run)

Tracking only decides which mailboxes are exported; the answer key covers everyone.
Email text carries no claim tags (D1); what each message conveys is the harness record in the answer key.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict
from email.message import EmailMessage
from email.utils import format_datetime
from pathlib import Path
from statistics import mean, median

import yaml

from simulator.slots.extractor import strip_markers
from simulator.tracking.observability import observability


def _jsonl(path: Path, rows) -> int:
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")
            n += 1
    return n


def _iso(sim, t: float) -> str:
    return sim.calendar.dt(t).isoformat()


def _eml(sim, msg, strip: bool) -> EmailMessage:
    m = EmailMessage()
    m["Message-ID"] = msg.message_id
    m["Date"] = format_datetime(sim.calendar.local(msg.date, sim.profiles[msg.sender].tz
                                                   if msg.sender in sim.profiles else None))
    m["From"] = f'"{sim.names.get(msg.sender, msg.sender)}" <{sim.address(msg.sender)}>'
    m["To"] = ", ".join(f'"{sim.names.get(a, a)}" <{sim.address(a)}>' for a in msg.to)
    if msg.cc:
        m["Cc"] = ", ".join(f'"{sim.names.get(a, a)}" <{sim.address(a)}>' for a in msg.cc)
    m["Subject"] = msg.subject
    if msg.in_reply_to:
        m["In-Reply-To"] = msg.in_reply_to
    if msg.references:
        m["References"] = " ".join(msg.references)
    m.set_content(strip_markers(msg.body) if strip else msg.body)
    return m


def write_mailboxes(sim, tracked, out: Path, *, include_warmup: bool = False, strip: bool = True) -> dict:
    counts = {}
    for a in tracked:
        base = out / "mailboxes" / a
        (base / "inbox").mkdir(parents=True, exist_ok=True)
        (base / "sent").mkdir(parents=True, exist_ok=True)
        rows, n = [], Counter()
        for e in sorted(sim.mailboxes[a].entries, key=lambda e: (e.delivered_at, e.message_id)):
            msg = sim.messages[e.message_id]
            if msg.warmup and not include_warmup:
                continue
            if getattr(e, "deleted_at", None) is not None:  # v14: deleted for a motive; kept in the answer key
                continue
            n[e.folder] += 1
            (base / e.folder / f"{n[e.folder]:05d}.eml").write_bytes(bytes(_eml(sim, msg, strip)))
            rows.append({"folder": e.folder, "message_id": msg.message_id, "date": _iso(sim, msg.date),
                         "from": sim.address(msg.sender), "to": [sim.address(x) for x in msg.to],
                         "cc": [sim.address(x) for x in msg.cc], "subject": msg.subject,
                         "in_reply_to": msg.in_reply_to, "references": list(msg.references),
                         "body": strip_markers(msg.body) if strip else msg.body,
                         "read_at": _iso(sim, e.read_at) if e.read_at is not None else None,
                         **({"tab": e.tab} if e.tab != "primary" else {})})
        _jsonl(base / "messages.jsonl", rows)
        counts[a] = dict(n)
    return counts


def snapshots(sim, start: float, end: float, agents) -> list[dict]:
    rows = []
    t = start + 1440.0
    while t <= end + 1e-6:
        for a in agents:
            rows.append({"t": _iso(sim, t), "agent": a, "H": sorted(sim.ledger.H(a, t)),
                         "K_star": sorted(sim.ledger.K_star(a, t, sim.world)), "B": sorted(sim.beliefs.B(a, t)),
                         "C": [c.commitment_id for c in sim.commitments.C(a, t)]})
        t += 1440.0
    return rows


def write_answer_key(sim, res, out: Path) -> dict:
    ak = out / "answer_key"
    ak.mkdir(parents=True, exist_ok=True)
    w = sim.world
    world = {cid: {"content": c.content, "predicate": c.predicate, "polarity": c.polarity, "kind": c.kind,
                   "topics": list(c.topics), "category": c.category, "protected": c.protected,
                   "origin_agent": c.origin_agent, "effect": c.effect,
                   "versions": [{"t_from": _iso(sim, f.t_from), "t_to": _iso(sim, f.t_to) if f.t_to is not None
                                 else None, "value": f.v, "origin_event": f.e_origin} for f in w.history(cid)]}
             for cid, c in w.claims.items()}
    (ak / "world.json").write_text(json.dumps(world, indent=1, default=str))
    _jsonl(ak / "events.jsonl", ({**asdict(e), "time": _iso(sim, e.timestamp)} for e in w.event_log))
    _jsonl(ak / "acts.jsonl", (a.to_dict() | {"time": _iso(sim, a.t)} for a in sim.acts.values()))
    audit_by_act = {x["act_id"]: x for x in sim.audit_log}
    in_box = defaultdict(list)  # message -> tracked agents whose mailbox holds it (list deliveries included)
    for a in res.tracked:
        if a in sim.mailboxes:
            for e in sim.mailboxes[a].entries:
                if a not in in_box[e.message_id]:
                    in_box[e.message_id].append(a)
    keep = None
    if "mailbox_keeping" in getattr(sim, "behavior", ()):
        from simulator.society import keeping as KP
        keep = KP.kept(sim, res.tracked, seed=getattr(sim, "run_seed", 0), start=res.start, end=res.end,
                       lag_days=getattr(sim, "collection_lag_days", 0.0))
    _jsonl(ak / "messages.jsonl", (
        {**m.to_dict(), "time": _iso(sim, m.date), "tracked_mailbox": in_box.get(m.message_id, []),
         **({"kept_mailbox": keep.get(m.message_id, [])} if keep is not None else {}),
         "intended_claims": list(sim.acts[m.act_id].claims), "refs": list(sim.acts[m.act_id].refs),
         "extracted_claims": sorted(sim.extractor.extract(m.body).asserted),
         "evidence": sim.acts[m.act_id].evidence, "audit": audit_by_act.get(m.act_id, {}).get("outcome")}
        for m in sim.messages.values()))
    _jsonl(ak / "knowledge.jsonl", (asdict(r) | {"time": _iso(sim, r.learned_at)}
                                    for a in sorted(w.agent_ids) for r in sim.ledger.records(a)))
    agents = sorted(w.agent_ids)
    _jsonl(ak / "snapshots.jsonl", snapshots(sim, res.start, res.end, agents))
    _jsonl(ak / "commitments.jsonl", (asdict(c) for c in sim.commitments.all()))
    promoted = {p["agent"]: p for p in sim.promotions}
    (ak / "agents.json").write_text(json.dumps([
        {"id": a, "fidelity": sim.fidelity(a), "actor_type": sim.actor_types.get(a), "tracked": a in res.tracked,
         "org": sim.org_of.get(a), "role": sim.profiles[a].role if a in sim.profiles else None,
         "group": sim.profiles[a].group if a in sim.profiles else None,
         "archetype": sim.profiles[a].archetype if a in sim.profiles else None,
         "subscribers": sim.lists.get(a), "promoted": promoted.get(a),
         "lofi_counters": dict(sim.lofi[a].counters) if a in sim.lofi else None} for a in agents], indent=0))
    (ak / "missed.json").write_text(json.dumps(sim.missed, indent=1, default=str))
    if getattr(sim, "duty_log", None):  # v11: every duty with the demand that waited (institutions/duties.py)
        with (ak / "duties.jsonl").open("w", encoding="utf-8") as f:
            for row in sim.duty_log:
                f.write(json.dumps(row, default=str) + "\n")
    if getattr(sim, "process_log", None):  # v11: every process step (simulator/institutions)
        with (ak / "processes.jsonl").open("w", encoding="utf-8") as f:
            for row in sim.process_log:
                f.write(json.dumps(row, default=str) + "\n")
    if getattr(sim, "deletion_log", None) is not None:  # v14 delivered vs stored (society/storage.py)
        _jsonl(ak / "deletions.jsonl", sim.deletion_log)
    if getattr(sim, "event_sources", None):  # v14: the source of every world event (scenario or public record)
        (ak / "event_sources.json").write_text(json.dumps(sim.event_sources, indent=1, default=str))
    if getattr(sim, "manner_log", None):  # v14 writer context: the E3 manner lines, once per person
        _jsonl(ak / "manners.jsonl", sim.manner_log)
    if "work_processes" in getattr(sim, "behavior", ()):  # v14: queue outcomes, channel observability, displacement
        from simulator.institutions import work as _W
        (ak / "work.json").write_text(json.dumps(_W.summary(sim), indent=1, default=str))
    (ak / "bounces.json").write_text(json.dumps([{**b, "time": _iso(sim, b["t"])} for b in sim.bounces], indent=1))
    g = sim.provenance
    (ak / "provenance.json").write_text(json.dumps({
        "nodes": [{"id": n.node_id, "type": n.node_type} for n in g._nodes.values()],
        "edges": [{"type": e.edge_type, "src": e.source_id, "dst": e.target_id} for es in g._parents.values()
                  for e in es],
        "invalidated": sorted(g._invalidated)}))
    obs = {a: observability(sim, a, res.end) for a in res.tracked if a in sim.mailboxes}
    (ak / "observability.json").write_text(json.dumps(obs, indent=1))
    (ak / "protected.json").write_text(json.dumps({cid: c.protected for cid, c in w.claims.items() if c.protected},
                                                  indent=1))
    _jsonl(ak / "audit.jsonl", sim.audit_log)
    if getattr(sim, "sendtime_audit", None):
        _jsonl(ak / "sendtime_audit.jsonl", sim.sendtime_audit)
    _jsonl(ak / "rejected.jsonl", sim.rejected)
    _jsonl(ak / "reads.jsonl", sim.read_log)
    if "meeting" in sim.channels:
        (ak / "meetings.json").write_text(json.dumps([asdict(m) for m in sim.channels["meeting"].meetings.values()],
                                                     default=list, indent=1))
    if "call" in sim.channels:
        (ak / "calls.json").write_text(json.dumps(sim.channels["call"].log, indent=1))
    if "news" in sim.channels:
        (ak / "news.json").write_text(json.dumps(sim.channels["news"].log, indent=1))
    return {"observability": {a: dict(Counter(v["label"] for v in o.values())) for a, o in obs.items()}}


def _pct(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def compute_stats(sim, res, *, include_warmup: bool = False) -> dict:
    start, end = res.start, res.end
    days = (end - start) / 1440.0
    humans = [a for a in sim.world.agent_ids if sim.actor_types.get(a) == "human"]
    msgs = [m for m in sim.messages.values() if include_warmup or not m.warmup]
    by_id = {m.message_id: m for m in sim.messages.values()}
    sent = Counter(m.sender for m in msgs)
    recv = Counter(r for m in msgs for r in (*m.to, *m.cc))
    per_agent = {a: {"sent_per_day": round(sent[a] / days, 2), "received_per_day": round(recv[a] / days, 2)}
                 for a in sorted(res.tracked)}
    # replies: a person-to-person message to a human To: recipient that recipient answered in-thread
    replies_to = defaultdict(list)
    for m in sim.messages.values():
        if m.in_reply_to:
            replies_to[(m.in_reply_to, m.sender)].append(m)
    eligible, replied, lat = 0, 0, []
    for m in msgs:
        if sim.actor_types.get(m.sender) != "human":
            continue
        act = sim.acts[m.act_id]
        for r in m.to:
            if sim.actor_types.get(r) != "human":
                continue
            eligible += 1
            rs = replies_to.get((m.message_id, r))
            if rs:
                replied += 1
                first = min(rs, key=lambda x: x.date)
                delivered = act.receptions[r].t_received or m.date
                lat.append((first.date - delivered) / 60.0)
    buckets = Counter()
    for h in lat:
        buckets["<1h" if h < 1 else "1-4h" if h < 4 else "4-24h" if h < 24 else "1-3d" if h < 72 else ">3d"] += 1
    threads = Counter(m.thread_id for m in msgs)
    tl = list(threads.values())
    fact_kinds = {"fact"}
    no_claims = sum(1 for m in msgs if not sim.acts[m.act_id].claims)
    no_fact = sum(1 for m in msgs if not any(sim.world.claims[c].kind in fact_kinds
                                             for c in sim.acts[m.act_id].claims))
    acts = [a for a in sim.acts.values() if include_warmup or a.t >= start]
    hours = Counter()
    for m in msgs:
        tz = sim.profiles[m.sender].tz if m.sender in sim.profiles else None
        hours[sim.calendar.local(m.date, tz).hour] += 1
    weekday = Counter(sim.calendar.local(m.date, sim.profiles[m.sender].tz if m.sender in sim.profiles else None)
                      .strftime("%a") for m in msgs)
    rpd_all = [sent[a] / days for a in humans]
    return {
        "days": days, "agents": len(sim.world.agent_ids), "humans": len(humans), "tracked": sorted(res.tracked),
        "emails": len(msgs), "acts_all_channels": len(acts),
        "channel_mix": dict(Counter(a.channel for a in acts)),
        "speech_act_mix_email": dict(Counter(sim.acts[m.act_id].speech_act for m in msgs)),
        "intent_mix_email": dict(Counter(sim.acts[m.act_id].intent for m in msgs)),
        "tracked_messages_per_day": per_agent,
        "all_humans_sent_per_day": {"mean": round(mean(rpd_all), 2) if rpd_all else 0,
                                    "median": round(median(rpd_all), 2) if rpd_all else 0,
                                    "max": round(max(rpd_all), 2) if rpd_all else 0},
        "recipients_per_email": round(mean([len(m.to) + len(m.cc) for m in msgs]), 2) if msgs else 0,
        "cc_share": round(sum(1 for m in msgs if m.cc) / max(len(msgs), 1), 3),
        "reply_rate": round(replied / max(eligible, 1), 3), "reply_eligible": eligible,
        "reply_latency_hours": {"n": len(lat), "p10": _pct(lat, 0.1), "p50": _pct(lat, 0.5), "p90": _pct(lat, 0.9),
                                "mean": round(mean(lat), 2) if lat else None, "buckets": dict(buckets)},
        "thread_length": {"threads": len(tl), "mean": round(mean(tl), 2) if tl else 0, "max": max(tl) if tl else 0,
                          "dist": dict(sorted(Counter(min(x, 10) for x in tl).items()))},
        "non_fact_share": {"no_claims": round(no_claims / max(len(msgs), 1), 3),
                           "no_world_fact_claims": round(no_fact / max(len(msgs), 1), 3)},
        "hour_of_day": dict(sorted(hours.items())), "weekday": dict(weekday),
        "uar": {k: v for k, v in sim.uar_report().items() if k != "details"},
        "rejected_acts": len(sim.rejected),
        "audit_outcomes": dict(Counter(x["outcome"] for x in sim.audit_log)),
        "writer_fallback": writer_fallback(sim),
        "malformed_attempts": dict(Counter(r for x in sim.audit_log for at in x["attempts"]
                                         for r in at.get("malformed", ()))),
        "sendtime_audit": sendtime_summary(sim),
        "missed_deadlines": len(sim.missed),
        "missed_causes": dict(Counter(m["cause"] for m in sim.missed)),
        "missed_calls": sum(1 for c in sim.channels.get("call").log if not c["answered"]) if "call" in sim.channels
        else 0,
        "meetings_held": sum(1 for m in sim.channels["meeting"].meetings.values() if m.held)
        if "meeting" in sim.channels else 0,
        "checkins": sum(len(rt.checkins) for rt in sim.runtimes.values()),
        "fidelity": dict(Counter(sim.fidelity(a) for a in sim.world.agent_ids)),
        "lofi": {k: sum(lo.counters.get(k, 0) for lo in sim.lofi.values())
                 for k in ("wakeups", "reads", "replies", "never_read", "initiations", "scheduled", "sent",
                           "rejected_or_dropped")},
        "promotions": len(sim.promotions),
        **({"inbox": inbox_summary(sim, res.tracked)} if "inbox_triage" in getattr(sim, "behavior", ()) else {}),
        "bounces": len(sim.bounces),
        "tracked_mailbox_messages": sum(1 for m in msgs if any(
            sim.mailboxes[a].entry(m.message_id, "inbox") or sim.mailboxes[a].entry(m.message_id, "sent")
            for a in res.tracked if a in sim.mailboxes)),
    }


def inbox_category(sim, msg) -> str:
    """Answer key: what a message really is (the reader never sees this). human | system (the organizations'
    operational reports and broadcasts) | gm_campaign | gm_digest | gm_notification | gm_calendar."""
    if sim.actor_types.get(msg.sender, "human") == "human":
        return "human"
    if not msg.sender.startswith("gm_"):
        return "system"
    if "calendar" in msg.sender:
        return "gm_calendar"
    act = sim.acts.get(msg.act_id)
    it = (act.intent or "") if act is not None else ""
    return "gm_" + (it.replace("graymail_", "") or "other")


STAGES = ("delivered", "scanned", "scanned_list", "scanned_folder", "chosen", "opened", "skimmed", "read", "replied")


def inbox_summary(sim, tracked) -> dict:
    """Answer key for inbox reading (simulator/society/inbox.py), tracked mailboxes. Stages per message:
    scanned (subject line seen: list view or a look into Other), chosen (decided to open), opened (clicked),
    skimmed (opened and closed), read (read through: acquisition), replied. By category (true kind) and tab;
    per person (graymail rates, with style and role context)."""
    gl = sim.__dict__.get("glances", {})
    by: dict = {}
    replied = {(x.sender, sim.acts[x.in_reply_to].message_id) for x in sim.acts.values()
               if x.channel == "email" and x.in_reply_to and x.in_reply_to in sim.acts}
    boxes = [a for a in tracked if a in sim.mailboxes]
    people = []
    for a in boxes:
        mine = Counter()
        for e in sim.mailboxes[a].folder("inbox"):
            msg = sim.messages[e.message_id]
            if msg.warmup:
                continue
            cat = inbox_category(sim, msg)
            g = gl.get((a, e.message_id))
            opened = e.opened_at is not None or e.read_at is not None
            row = {"delivered": 1, "scanned": g is not None, "scanned_list": bool(g and g["how"] == "list"),
                   "scanned_folder": bool(g and g["how"] == "folder"), "chosen": bool(g and g["open"]),
                   "opened": opened, "skimmed": opened and e.read_at is None, "read": e.read_at is not None,
                   "replied": (a, e.message_id) in replied}
            c = by.setdefault(cat, {}).setdefault(e.tab, Counter())
            c.update({k: int(v) for k, v in row.items()})
            if cat.startswith("gm_"):
                mine.update({k: int(row[k]) for k in ("delivered", "scanned", "opened", "read")})
        soc = getattr(sim.profiles.get(a), "society", None) or {}
        people.append({"id": a, "style": soc.get("style"), "context": (soc.get("role") or {}).get("context"),
                       "bulk_open": (soc.get("inbox") or {}).get("bulk_open"), **dict(mine)})

    def total(pred, key):
        out = Counter()
        for cat, tabs in by.items():
            if pred(cat):
                for tab, c in tabs.items():
                    if key(tab):
                        out.update(c)
        return out

    def legacy(pred):
        a, o = total(pred, lambda t: True), total(pred, lambda t: t == "other")
        return {"delivered": a["delivered"], "filed_other": o["delivered"], "glanced_list": a["scanned_list"],
                "glanced_folder": a["scanned_folder"], "opened": a["opened"], "read": a["read"],
                "other_never_seen": o["delivered"] - o["scanned"], "other_read": o["read"],
                "scanned": a["scanned"], "skimmed": a["skimmed"], "replied": a["replied"]}
    visits = sim.__dict__.get("other_visits", {})
    gm = lambda c: c.startswith("gm_")
    return {"graymail": legacy(gm), "human": legacy(lambda c: c == "human"),
            "system": legacy(lambda c: c == "system"),
            "by": {cat: {tab: dict(c) for tab, c in tabs.items()} for cat, tabs in by.items()},
            "people": people,
            "replies_to_graymail": total(gm, lambda t: True)["replied"],
            "other_visits": sum(visits.get(a, 0) for a in boxes),
            "boxes_visiting_other": sum(1 for a in boxes if visits.get(a, 0)), "boxes": len(boxes)}


def _shingles(text: str, n: int = 5) -> frozenset:
    toks = text.lower().split()
    if len(toks) < n:
        return frozenset([tuple(toks)])
    return frozenset(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))


def duplicate_stats(sim, msgs, *, threshold: float = 0.9, n: int = 5) -> dict:
    """Emails whose own text (quotes cut, whitespace normalized) is identical or nearly identical
    (word 5-gram Jaccard >= threshold) to an email from a DIFFERENT sender. Human senders only:
    automated identities, lists and bounce notices are excluded. Near-duplicates include exact ones;
    near_pairs counts pairs of distinct shingle sets."""
    import math
    from simulator.channels.email import own_text
    rows = []
    for m in msgs:
        if sim.actor_types.get(m.sender) != "human" or m.sender in sim.lists:
            continue
        text = " ".join(own_text(strip_markers(m.body)).split())
        if text:
            rows.append((m.message_id, m.sender, text))
    by_text: dict[str, list] = defaultdict(list)
    for mid, s, text in rows:
        by_text[text].append((mid, s))
    exact = [g for g in by_text.values() if len({s for _, s in g}) > 1]
    by_set: dict[frozenset, list] = defaultdict(list)
    for mid, s, text in rows:
        by_set[_shingles(text, n)].append((mid, s))
    uniq = list(by_set.items())
    df = Counter(x for S, _ in uniq for x in S)
    index: dict = defaultdict(list)
    flagged: set[str] = set()
    pairs = 0
    for i, (S, members) in enumerate(uniq):
        senders_i = {s for _, s in members}
        if len(senders_i) > 1:
            flagged.update(mid for mid, _ in members)
        toks = sorted(S, key=lambda x: (df[x], x))
        p = len(toks) - math.ceil(threshold * len(toks)) + 1
        cands: set[int] = set()
        for t in toks[:p]:
            cands.update(index[t])
            index[t].append(i)
        for j in cands:
            T, other = uniq[j]
            if min(len(S), len(T)) < threshold * max(len(S), len(T)):
                continue
            if len(S & T) / len(S | T) < threshold:
                continue
            if len(senders_i | {s for _, s in other}) == 1:
                continue  # one sender on both sides: a person repeating themselves is not a duplicate
            pairs += 1
            flagged.update(mid for mid, _ in members)
            flagged.update(mid for mid, _ in other)
    nm = max(len(rows), 1)
    exact_msgs = sum(len(g) for g in exact)
    # Diagnostic, no acceptance threshold. People repeat their own phrasings (idiolect) far more often than
    # they match another person verbatim; a shared phrase source (one bank, one model register) pushes the
    # two together. within_rate: messages whose text the same sender also wrote in another message;
    # idiolect_ratio = within / cross. by_lines: cross-sender exact rate per own-text line count;
    # top_shared: the texts most senders share.
    per_sender = Counter((s, t) for _, s, t in rows)
    within = sum(c for c in per_sender.values() if c > 1)
    lines_of = {t: len([x for x in re.split(r"(?<=[.!?])\s+", t) if x.strip()]) for _, _, t in rows}
    by_lines: dict = defaultdict(lambda: [0, 0])
    cross_texts = {t for t, g in by_text.items() if len({s for _, s in g}) > 1}
    for _, _, t in rows:
        k = str(min(lines_of[t], 3)) + ("+" if lines_of[t] >= 3 else "")
        by_lines[k][0] += 1
        by_lines[k][1] += t in cross_texts
    top = sorted(((len({s for _, s in by_text[t]}), len(by_text[t]), t) for t in cross_texts), reverse=True)[:15]
    exact_rate = exact_msgs / nm
    return {"messages": len(rows), "exact_groups": len(exact), "exact_messages": exact_msgs,
            "exact_rate": round(exact_rate, 4), "near_pairs": pairs, "near_messages": len(flagged),
            "near_rate": round(len(flagged) / nm, 4), "jaccard_threshold": threshold, "shingle_words": n,
            "within_rate": round(within / nm, 4),
            "idiolect_ratio": round(within / exact_msgs, 3) if exact_msgs else None,
            "by_sentences": {k: {"messages": v[0], "cross_rate": round(v[1] / max(v[0], 1), 4)}
                             for k, v in sorted(by_lines.items())},
            "top_shared": [{"senders": a, "messages": b, "text": t[:120]} for a, b, t in top]}


def writer_fallback(sim) -> dict:
    """How often a writer other than the certified template failed to write an act: of the acts it attempted,
    the share committed through a repair, through the certified fallback (voiced: in the sender's own form), or
    dropped. Fallback compromises writer comparisons, so it is reported on every run."""
    cert = getattr(getattr(sim, "certified_writer", None), "name", "template")
    acts = [x for x in sim.audit_log if any(at.get("writer") != cert and at.get("attempt") != "fallback"
                                            for at in x["attempts"])]
    n = max(len(acts), 1)
    out = Counter(x["outcome"] for x in acts)
    repaired = sum(1 for x in acts if x["outcome"] == "committed" and "repair" in x["attempts"][-1])
    voiced = sum(1 for x in acts if x["outcome"] == "fallback" and x["attempts"][-1].get("voiced"))
    first_ok = sum(1 for x in acts if x["attempts"][0].get("ok"))
    return {"acts": len(acts), "first_attempt_ok": round(first_ok / n, 4), "repaired": round(repaired / n, 4),
            "fallback": round(out["fallback"] / n, 4), "fallback_voiced": voiced,
            "dropped": round(out["dropped"] / n, 4)}


def sendtime_summary(sim) -> dict | None:
    """Send-time leak audit: checks, failures, labels of flagged points, and leaks in committed emails."""
    log = getattr(sim, "sendtime_audit", None)
    if getattr(sim, "leak_judge", None) is None and not log:
        return None
    committed = {x["act_id"]: x for x in sim.audit_log if x["outcome"] in ("committed", "fallback")}
    final = {}  # act -> the check of the attempt that was committed
    for e in log:
        a = committed.get(e["act_id"])
        if a is not None and a["outcome"] == "committed" and e["attempt"] == a["attempts"][-1]["attempt"]:
            final[e["act_id"]] = e
    return {"checks": len(log), "failed": sum(1 for e in log if not e["ok"]),
            "judge_errors": sum(1 for e in log if e.get("error")),
            "acts_checked": len({e["act_id"] for e in log}),
            "acts_regenerated": len({e["act_id"] for e in log if not e["ok"]}),
            "flagged_labels": dict(Counter(c for e in log for c in e["labels"])),
            "committed_with_failed_check": sum(1 for e in final.values() if not e["ok"]),
            "outcomes_of_checked_acts": dict(Counter(committed[a]["outcome"] for a in {e["act_id"] for e in log}
                                                     if a in committed))}


def write_corpus(res, out: str | Path, *, include_warmup: bool = False, strip: bool = True) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    sim = res.sim
    sim.finalize()
    counts = write_mailboxes(sim, res.tracked, out, include_warmup=include_warmup, strip=strip)
    extra = write_answer_key(sim, res, out)
    stats = compute_stats(sim, res, include_warmup=include_warmup)
    stats["mailbox_counts"] = counts
    stats["observability"] = extra["observability"]
    stats["duplicates"] = duplicate_stats(sim, [m for m in sim.messages.values() if include_warmup or not m.warmup])
    (out / "stats.json").write_text(json.dumps(stats, indent=1, default=str))
    if getattr(sim, "voices", None):  # the voices the writers used (sim-v1.1 LLM writer; sim-v1.2 template writer)
        (out / "answer_key" / "voices.json").write_text(json.dumps(sim.voices, indent=1, sort_keys=True))
    (out / "scenario.frozen.yaml").write_text(yaml.safe_dump(res.spec, sort_keys=False, allow_unicode=True))
    return stats
