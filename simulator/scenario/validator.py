"""Scenario consistency checker: every reference resolves, events fall inside
the horizon, every agent has a schedule, the taxonomy is used consistently."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from simulator.society import exposure as _EXP
from simulator.agents.profile import REL_TYPES
from simulator.scenario.schema import (
    AGENT_FIELDS, CHANNELS, COMMITMENT_KINDS, FIDELITY, GROUP_KINDS, REACTIVE_FIELDS, SCOPES, TOP_LEVEL,
    all_agent_entries, categories_of, topics_of,
)


class ScenarioError(ValueError):
    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("invalid scenario:\n  - " + "\n  - ".join(errors))


def _dt(v) -> datetime | None:
    if v is None:
        return None
    if isinstance(v, datetime):
        return v.replace(tzinfo=None)
    if isinstance(v, date):
        return datetime(v.year, v.month, v.day)
    try:
        return datetime.fromisoformat(str(v)).replace(tzinfo=None)
    except ValueError:
        return None


def validate(spec: dict) -> list[str]:
    errs: list[str] = []
    if not isinstance(spec, dict):
        return ["scenario must be a mapping"]
    for k in spec:
        if k not in TOP_LEVEL:
            errs.append(f"unknown top-level section {k!r}")
    setting = spec.get("setting") or {}
    tz = setting.get("timezone", "UTC")
    try:
        ZoneInfo(tz)
    except (ZoneInfoNotFoundError, ValueError):
        errs.append(f"setting.timezone {tz!r} is not a valid time zone")
    start = _dt(setting.get("start"))
    if start is None:
        errs.append("setting.start (a date) is required")
    days = setting.get("days", 30)
    end = start + timedelta(days=days) if start else None
    topics, cats = topics_of(spec), categories_of(spec)
    if not topics:
        errs.append("taxonomy.topics is required (one shared topic vocabulary)")

    def check_topics(where: str, ts) -> None:
        for t in ts or ():
            if topics and t not in topics:
                errs.append(f"{where}: topic {t!r} is not in taxonomy.topics")

    def check_cat(where: str, c) -> None:
        if c is not None and c not in cats:
            errs.append(f"{where}: category {c!r} is not in taxonomy.categories")

    orgs = {}
    for o in spec.get("organizations", []) or []:
        if "id" not in o:
            errs.append("organization without id")
            continue
        if o["id"] in orgs:
            errs.append(f"duplicate organization id {o['id']!r}")
        orgs[o["id"]] = o
        errs += _EXP.check(f"org {o['id']}", o.get("exposure"))

    claim_ids: set[str] = set()

    def add_claim_id(where: str, cid) -> None:
        if cid is None:
            errs.append(f"{where}: claim without id")
        elif cid in claim_ids:
            errs.append(f"{where}: duplicate claim id {cid!r}")
        else:
            claim_ids.add(cid)

    for c in spec.get("claims", []) or []:
        add_claim_id("claims", c.get("id"))
        if not c.get("content"):
            errs.append(f"claim {c.get('id')!r} has no content")
        check_topics(f"claim {c.get('id')}", c.get("topics"))
        check_cat(f"claim {c.get('id')}", c.get("category"))

    entries = all_agent_entries(spec)
    agent_ids: set[str] = set()
    for a, g in entries:
        aid = a.get("id")
        if not aid:
            errs.append("agent without id")
            continue
        if aid in agent_ids:
            errs.append(f"duplicate agent id {aid!r}")
        agent_ids.add(aid)
        for pf in a.get("personal_facts", []) or []:
            add_claim_id(f"agent {aid} personal_facts", pf.get("id"))
            check_topics(f"agent {aid} personal fact", pf.get("topics"))
    for ev in spec.get("timeline", []) or []:
        for c in ev.get("claims", []) or []:
            add_claim_id(f"timeline {ev.get('id')}", c.get("id"))
            check_topics(f"timeline {ev.get('id')} claim", c.get("topics"))
        for ch in ev.get("changes", []) or []:
            add_claim_id(f"timeline {ev.get('id')} change", ch.get("id"))

    store_ids = {s["id"] for o in orgs.values() for s in (o.get("records") or []) if "id" in s}
    groups = spec.get("groups", []) or []
    for g in groups:
        if g.get("kind", "people") not in GROUP_KINDS:
            errs.append(f"group {g.get('id')!r}: kind must be one of {sorted(GROUP_KINDS)}")
        if g.get("org") and g["org"] not in orgs:
            errs.append(f"group {g.get('id')!r}: unknown org {g['org']!r}")

    for a, g in entries:
        aid = a.get("id", "?")
        for k in a:
            if k not in AGENT_FIELDS:
                errs.append(f"agent {aid}: unknown field {k!r}")
        org = a.get("org") or (g or {}).get("org")
        if org and org not in orgs:
            errs.append(f"agent {aid}: unknown org {org!r}")
        if a.get("timezone"):
            try:
                ZoneInfo(a["timezone"])
            except (ZoneInfoNotFoundError, ValueError):
                errs.append(f"agent {aid}: invalid timezone {a['timezone']!r}")
        if a.get("manager") and a["manager"] not in agent_ids:
            errs.append(f"agent {aid}: unknown manager {a['manager']!r}")
        check_topics(f"agent {aid} concerns", (a.get("concerns") or {}).keys())
        for w in (a.get("concerns") or {}).values():
            if not 0 <= float(w) <= 1:
                errs.append(f"agent {aid}: concern weights must be in [0,1]")
        for r in a.get("relationships", []) or []:
            if r.get("to") not in agent_ids:
                errs.append(f"agent {aid}: relationship to unknown agent {r.get('to')!r}")
            if r.get("type", "colleague") not in REL_TYPES:
                errs.append(f"agent {aid}: unknown relationship type {r.get('type')!r}")
            for c in (r.get("relevance") or {}):
                check_cat(f"agent {aid} relationship relevance", c)
        for c in a.get("knowledge", []) or []:
            if c not in claim_ids:
                errs.append(f"agent {aid}: initial knowledge of unknown claim {c!r}")
        for c in a.get("commitments", []) or []:
            if c.get("kind", "task") not in COMMITMENT_KINDS:
                errs.append(f"agent {aid}: commitment kind {c.get('kind')!r} unknown")
            if c.get("counterpart") and c["counterpart"] not in agent_ids:
                errs.append(f"agent {aid}: commitment counterpart {c['counterpart']!r} unknown")
            d = _dt(c.get("deadline"))
            if c.get("deadline") is not None and d is None:
                errs.append(f"agent {aid}: unparseable commitment deadline {c.get('deadline')!r}")
            check_topics(f"agent {aid} commitment", c.get("topics"))
        for r in a.get("recurring", []) or []:
            if r.get("counterpart") and r["counterpart"] not in agent_ids:
                errs.append(f"agent {aid}: recurring counterpart {r['counterpart']!r} unknown")
        if (g or {}).get("kind") == "automated":
            for rule in a.get("rules", []) or []:
                if rule.get("type") not in ("relay", "periodic"):
                    errs.append(f"automated {aid}: rule type must be relay or periodic")
                for to in rule.get("to", []) or []:
                    if to not in agent_ids:
                        errs.append(f"automated {aid}: rule recipient {to!r} unknown")
        fid = a.get("fidelity") or (g or {}).get("fidelity")
        if fid is not None and fid not in FIDELITY:
            errs.append(f"agent {aid}: fidelity must be one of {sorted(FIDELITY)}")
        for k in (a.get("reactive") or {}):
            if k not in REACTIVE_FIELDS:
                errs.append(f"agent {aid}: unknown reactive field {k!r}")
        for rule in (a.get("reactive") or {}).get("schedule", []) or []:
            if rule.get("every", "weekly") not in ("weekly", "monthly"):
                errs.append(f"agent {aid}: reactive schedule 'every' must be weekly or monthly")
            for to in rule.get("to", []) or []:
                if to not in agent_ids:
                    errs.append(f"agent {aid}: reactive schedule recipient {to!r} unknown")
        if (g or {}).get("kind") == "list" or a.get("kind") == "list":
            for s in a.get("subscribers", []) or []:
                if s not in agent_ids:
                    errs.append(f"list {aid}: unknown subscriber {s!r}")
        sched = a.get("schedule") or {}
        for u in sched.get("unavailable", []) or []:
            if _dt(u.get("from")) is None or _dt(u.get("to")) is None:
                errs.append(f"agent {aid}: unavailable period needs from/to dates")

    for o in orgs.values():
        for s in o.get("records", []) or []:
            for role in ("readers", "writers", "watchers"):
                for x in s.get(role, []) or []:
                    if x not in agent_ids:
                        errs.append(f"org {o['id']} store {s.get('id')}: unknown {role[:-1]} {x!r}")
        for m in o.get("standing_meetings", []) or []:
            for x in [m.get("organizer"), *(m.get("attendees") or [])]:
                if x not in agent_ids:
                    errs.append(f"org {o['id']} meeting {m.get('id')}: unknown attendee {x!r}")

    low_ids = {a.get("id") for a, g in entries
               if (a.get("fidelity") or (g or {}).get("fidelity")) == "low"
               and (g or {}).get("kind") not in ("automated", "list")}
    ev_ids = set()
    for ev in spec.get("timeline", []) or []:
        eid = ev.get("id")
        if eid in ev_ids:
            errs.append(f"duplicate timeline id {eid!r}")
        ev_ids.add(eid)
        t = _dt(ev.get("at"))
        if t is None:
            errs.append(f"timeline {eid}: 'at' is required")
        elif start and end and not (start - timedelta(days=setting.get("warmup_days", 3)) <= t <= end):
            errs.append(f"timeline {eid}: {t} is outside the horizon {start}..{end}")
        if ev.get("channel", "news") not in CHANNELS:
            errs.append(f"timeline {eid}: channel must be one of {sorted(CHANNELS)}")
        if ev.get("scope", "world") not in SCOPES:
            errs.append(f"timeline {eid}: scope must be one of {sorted(SCOPES)}")
        if not 0 <= float(ev.get("severity", 0.3)) <= 1:
            errs.append(f"timeline {eid}: severity must be in [0,1]")
        errs += _EXP.check(f"timeline {eid}", ev.get("exposure"))
        check_cat(f"timeline {eid}", ev.get("category"))
        check_topics(f"timeline {eid}", ev.get("topics"))
        if ev.get("channel") == "records" and ev.get("store") not in store_ids:
            errs.append(f"timeline {eid}: unknown records store {ev.get('store')!r}")
        for x in [*(ev.get("visibility") or []), *(ev.get("affected") or [])]:
            if x not in agent_ids:
                errs.append(f"timeline {eid}: unknown agent {x!r}")
        for x in ev.get("promote") or []:
            if x not in low_ids:
                errs.append(f"timeline {eid}: promote needs a low-fidelity agent, got {x!r}")
        for o in ev.get("orgs") or []:
            if o not in orgs:
                errs.append(f"timeline {eid}: unknown org {o!r}")
        for ch in ev.get("changes", []) or []:
            if ch.get("old") not in claim_ids:
                errs.append(f"timeline {eid}: change of unknown claim {ch.get('old')!r}")

    for i, s in enumerate(spec.get("scripted", []) or []):
        who = s.get("from")
        if who not in agent_ids:
            errs.append(f"scripted[{i}]: unknown sender {who!r}")
        for x in [*(s.get("to") or []), *(s.get("cc") or [])]:
            if x not in agent_ids:
                errs.append(f"scripted[{i}]: unknown recipient {x!r}")
        for c in [*(s.get("claims") or []), *(s.get("refs") or [])]:
            if not isinstance(c, str):
                errs.append(f"scripted[{i}]: claims and refs are claim ids (strings), not {type(c).__name__}s")
            elif c not in claim_ids:
                errs.append(f"scripted[{i}]: unknown claim {c!r}")
        t = _dt(s.get("at"))
        if t is None or (start and end and not (start - timedelta(days=setting.get("warmup_days", 3)) <= t <= end)):
            errs.append(f"scripted[{i}]: 'at' missing or outside the horizon")
    for c in spec.get("claims", []) or []:
        for d in c.get("implies", []) or []:
            if d not in claim_ids:
                errs.append(f"claim {c.get('id')}: implies unknown claim {d!r}")
    if not any(a.get("tracked") for a, _ in entries):
        errs.append("no tracked agents (K must be non-empty)")
    return errs
