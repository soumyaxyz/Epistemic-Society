"""Load, validate and build a scenario: YAML spec -> a ready-to-run Simulation.

Building never consults the tracked flag except to record it; tracking is
instrumentation. Every default that fills a missing field is an author
prior; `BuildResult.priors_used` records which ones each agent relied on.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

import yaml

from simulator.agents.profile import AgentProfile, Relationship, Traits, DEFAULT_INTENT_MIX
from simulator.channels.background import install_channels
from simulator.engine.acts import SemanticAct
from simulator.engine.automated import AutomatedIdentity
from simulator.engine.calendar import Calendar, Schedule
from simulator.engine.game_master import GameMaster
from simulator.engine.simulation import Simulation
from simulator.epistemics.validator import evidence_only_policy
from simulator.scenario.schema import AUTHOR_PRIORS, all_agent_entries, parse_days
from simulator.scenario.validator import ScenarioError, validate
from simulator.slots.decision import make_decision_model
from simulator.slots.extractor import MarkerExtractor


@dataclass
class BuildResult:
    sim: Simulation
    spec: dict
    tracked: list[str]
    start: float
    end: float
    groups: dict[str, list[str]] = field(default_factory=dict)
    priors_used: dict[str, list[str]] = field(default_factory=dict)
    automated: dict[str, AutomatedIdentity] = field(default_factory=dict)
    fidelity: dict[str, str] = field(default_factory=dict)  # agent -> high | low | list | automated


def load_spec(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load(path: str | Path, **kw) -> BuildResult:
    return build(load_spec(path), **kw)


def _as_date(v) -> date:
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    return datetime.fromisoformat(str(v)).date()


def _merge(base: dict, over: dict | None) -> dict:
    out = dict(base)
    out.update(over or {})
    return out


def _is_llm(slot) -> bool:
    return slot is not None and type(slot).__name__.startswith("LLM")


def fidelity_of(a: dict, g: dict | None) -> str:
    """high (full life loop) | low (reactive, simulator/engine/lofi.py); lists and automated are separate."""
    if (g or {}).get("kind") == "list" or a.get("kind") == "list":
        return "list"
    if (g or {}).get("kind") == "automated" or a.get("kind") == "automated":
        return "automated"
    return a.get("fidelity") or (g or {}).get("fidelity") or "high"


def build(spec: dict, *, seed: int | None = None, days: float | None = None, decision=None, writer=None,
          reader=None, hawkes: bool | None = None, lofi_writer=None, lofi_reader="auto",
          lofi_params: dict | None = None) -> BuildResult:
    """Build the Simulation. Low-fidelity agents get `lofi_writer` (default:
    the template writer) and `lofi_reader` ("auto": the run's reader unless it
    is an LLM slot, then the identity reader): the cheap writer path."""
    errors = validate(spec)
    if errors:
        raise ScenarioError(errors)
    spec = copy.deepcopy(spec)
    if (spec.get("calibration") or {}).get("profile") and not spec["calibration"].get("applied"):
        from simulator.scenario.calibration import apply_calibration
        spec = apply_calibration(spec)
    st = _merge(AUTHOR_PRIORS["setting"], spec.get("setting"))
    gen = spec.get("generation") or {}
    seed = int(seed if seed is not None else gen.get("seed", 0))
    tz = st["timezone"]
    start_d = _as_date(st["start"])
    warm = float(st.get("warmup_days", 3))
    origin = datetime(start_d.year, start_d.month, start_d.day) - timedelta(days=warm)
    holidays = [_as_date(h) for h in st.get("holidays", []) or []]
    cal = Calendar(origin, holidays=holidays, tz=tz)
    codenames = {c["codename"]: c["id"] for c in spec.get("claims", []) or [] if c.get("codename")}
    sim = Simulation(seed=seed, calendar=cal, extractor=MarkerExtractor(codenames), domain=st["domain"])
    sim.warmup_end = cal.minutes(datetime(start_d.year, start_d.month, start_d.day))
    sim.voice_params.update(gen.get("writer_voice") or {})  # sim-v1.1 writer-voice spreads (slots/writer.py)
    wr = gen.get("writing") or {}  # the email form per speech act (slots/writer.email_form); the person's base form
    sim.voice_params["form"] = {k: wr[k] for k in ("act_words", "length_sigma", "question_scale", "repertoire") if k in wr}
    sim.typography = dict(wr.get("typography") or {})  # channels/typography.py: the medium's convention
    sim.typography_by_org = {o: dict(c) for o, c in (wr.get("typography_by_org") or {}).items()}
    horizon = float(days if days is not None else st["days"])
    end = sim.warmup_end + horizon * 1440.0
    install_channels(sim)
    if not st.get("chat", True):
        del sim.channels["chat"]
    if st.get("news"):  # D9: news-habit, media-lag and word-of-mouth distribution parameters
        sim.channels["news"].params.update(st["news"])
    sim.validator.register_policy("automated", "assertion", evidence_only_policy)

    tax_topics = (spec.get("taxonomy") or {}).get("topics", {})
    nouns = {t: (v or {}).get("nouns", []) for t, v in tax_topics.items()} if isinstance(tax_topics, dict) else {}
    orgs = {o["id"]: o for o in spec.get("organizations", []) or []}
    from simulator.scenario import org_archetypes as _OA
    sim.org_archetype = {oid: _OA.archetype_of(o) for oid, o in orgs.items()}  # society/sending.py
    sim.org_exposure = {oid: dict(o['exposure']) for oid, o in orgs.items() if o.get('exposure')}  # society/exposure.py
    sim.start_year = int(start_d.year)
    if st.get("send_later_adoption") is not None:  # world override of the era's send-later adoption
        sim.send_later_adoption = float(st["send_later_adoption"])
    defaults = spec.get("defaults") or {}
    d_traits = defaults.get("traits") or {}
    d_sched = _merge(AUTHOR_PRIORS_SCHEDULE, defaults.get("schedule"))

    # ---- world content
    sim.salience = {}  # claim id -> how share-worthy (Traits.claim_choice "sampled"); default 1
    for c in spec.get("claims", []) or []:
        if c.get("salience") is not None:
            sim.salience[c["id"]] = float(c["salience"])
        sim.add_claim(c["id"], c["content"], polarity=bool(c.get("true", True)), topics=tuple(c.get("topics", ())),
                      category=c.get("category", "routine"), kind=c.get("kind", "fact"), protected=c.get("protected"),
                      effect=_effect(c, cal, tz), predicate=c.get("predicate"))
        if c.get("implies"):
            sim.implicatures[c["id"]] = list(c["implies"])

    # ---- agents
    res = BuildResult(sim=sim, spec=spec, tracked=[], start=sim.warmup_end, end=end)
    entries = all_agent_entries(spec)
    profiles: dict[str, AgentProfile] = {}
    for a, g in entries:
        gid = (g or {}).get("id")
        if gid:
            res.groups.setdefault(gid, []).append(a["id"])
        fid = fidelity_of(a, g)
        res.fidelity[a["id"]] = fid
        if fid == "list":
            org = orgs.get(a.get("org") or (g or {}).get("org") or "")
            sim.add_list(a["id"], a.get("name"), subscribers=a.get("subscribers", []),
                         domain=(org or {}).get("domain"), org=(org or {}).get("id"))
            continue
        if (g or {}).get("kind") == "automated" or a.get("kind") == "automated":
            org = orgs.get(a.get("org") or (g or {}).get("org") or "")
            res.automated[a["id"]] = AutomatedIdentity(sim, a["id"], a.get("name"),
                                                       domain=(org or {}).get("domain"))
            if a.get("tracked"):
                res.tracked.append(a["id"])
            continue
        used = []
        atz = a.get("timezone") or tz
        sch = _merge(d_sched, a.get("schedule"))
        if not a.get("schedule"):
            used.append("schedule")
        schedule = Schedule.from_spec(atz, work=sch["work"], sleep=sch["sleep"], days=parse_days(sch.get("days")))
        for u in sch.get("unavailable", []) or []:
            schedule.unavailable.append((cal.parse(u["from"], atz), cal.parse(u["to"], atz), u.get("reason", "away")))
        traits = Traits(**_merge(d_traits, a.get("traits")))
        if not a.get("traits"):
            used.append("traits")
        org = a.get("org") or (g or {}).get("org")
        p = AgentProfile(a["id"], a.get("name", ""), role=a.get("role", "staff"), org=org,
                         department=a.get("department"), manager=a.get("manager"), tz=atz, city=a.get("city"),
                         schedule=schedule, concerns={k: float(v) for k, v in (a.get("concerns") or {}).items()},
                         traits=traits, style=a.get("style", "neutral"), ties_places=tuple(a.get("ties_places", ())),
                         tracked=bool(a.get("tracked")), intent_mix=a.get("intent_mix") or dict(DEFAULT_INTENT_MIX),
                         nouns={**nouns, **(a.get("nouns") or {})}, group=gid,
                         weekly_rates=a.get("weekly_rates"), archetype=a.get("archetype"),
                         activity=a.get("activity"), society=a.get("society"))
        if not a.get("concerns"):
            used.append("concerns")
        if not a.get("intent_mix"):
            used.append("intent_mix")
        for r in a.get("relationships", []) or []:
            p.relationships[r["to"]] = Relationship(r["to"], r.get("type", "colleague"), r.get("weight"),
                                                    dict(r.get("relevance") or {}))
        profiles[p.agent_id] = p
        if a.get("active_from") is not None or a.get("active_until") is not None:  # D13
            sim.active[p.agent_id] = (cal.parse(a["active_from"], atz) if a.get("active_from") is not None else None,
                                      cal.parse(a["active_until"], atz) if a.get("active_until") is not None else None)
        res.priors_used[p.agent_id] = used
        if p.tracked:
            res.tracked.append(p.agent_id)

    _auto_relationships(profiles, st.get("auto_relationships"))
    gen_decision = decision or gen.get("decision", "rule")
    hawkes = bool(gen.get("hawkes", False) if hawkes is None else hawkes)
    # engine behavior switches (generation.behavior; simulator/engine/life.py BEHAVIOR_V5); empty = sim-v1.2
    sim.behavior = frozenset(gen.get("behavior") or ())
    if "writer_context" in sim.behavior and not (gen.get("writer_voice") or {}).get("source"):
        # v14 (Decision 3): voices come from the person's own style archetype, never from Enron sender cards; the
        # cards stay available as the labeled adaptation condition writer_voice.source = enron_cards
        sim.voice_params["source"] = "archetype"
    sim.__dict__["org_info"] = orgs
    if "writer_context" in sim.behavior:  # v14: the writer's view of the sender, snapshot when the act is committed
        from simulator.slots import persona as _PS
        personas = sim.__dict__.setdefault("personas", {})

        def _snap(act, sim=sim, personas=personas):
            if act.channel == "email" and act.sender in sim.profiles and sim.actor_types.get(act.sender, "human") == "human":
                personas[act.act_id] = _PS.persona(sim, act)
        sim.act_listeners.append(_snap)
    sim.promote_decision = make_decision_model(gen_decision, sim.agents)
    if lofi_reader == "auto":
        lofi_reader = None if _is_llm(reader) else reader
    lofi_defaults = defaults.get("lofi") or {}
    lofi_cal = (spec.get("calibration") or {}).get("lofi") or {}
    from simulator.engine.lofi import LofiDecision, LofiParams
    for a, g in entries:
        p = profiles.get(a["id"])
        if p is None:
            continue
        dom = (orgs.get(p.org) or {}).get("domain") if p.org else st.get("personal_domain", "mail.example.net")
        if res.fidelity.get(p.agent_id) == "low":
            reactive = dict(a.get("reactive") or {})
            reactive["schedule"] = [dict(r, weekdays=parse_days(r.get("weekdays", r.get("weekday", "Mon"))))
                                    for r in reactive.get("schedule", []) or []]
            if "lofi_archetype" in ((spec.get("generation") or {}).get("behavior") or ()):
                # the person's own settings (organization archetype draws) win over the shared profile
                params = LofiParams.from_layers(lofi_defaults, lofi_cal, reactive, lofi_params)
            else:
                params = LofiParams.from_layers(lofi_defaults, reactive, lofi_cal, lofi_params)
            sim.add_lofi_agent(p, params, decision=LofiDecision(params.reply), writer=lofi_writer,
                               reader=lofi_reader, domain=dom)
            continue
        model = make_decision_model(a.get("decision") or gen_decision, sim.agents)
        rt = sim.add_agent(p, decision=model, writer=writer, reader=reader, hawkes=hawkes, domain=dom)
        for r in a.get("recurring", []) or []:
            rt.recurring.append({"id": f"{p.agent_id}.{r['id']}", "description": r["description"],
                                 "weekday": parse_days([r.get("weekday", "Fri")])[0], "hour": float(r.get("hour", 16)),
                                 "counterpart": r.get("counterpart"), "topics": r.get("topics", []),
                                 "weight": r.get("weight", 0.6), "effort": r.get("effort", 1),
                                 "lead_days": r.get("lead_days", 1)})
    # colleagues find each other in the company directory: Simulation._channel_policy checks sim.org_of
    sim.open_addressing = False
    if sim.behavior & {"offchannel", "graymail", "inbox_triage"}:  # simulator/society: era of the world
        from simulator.society import conduct as SC
        sim.era_year = int(start_d.year)
        sim.collection_lag_days = float(st.get("collection_lag_days", 0) or 0)  # society/keeping.py
        sim.era_shift = SC.era_shift(sim.era_year, st.get("era_offchannel"))
    if "processes" in sim.behavior:  # v11: institutional processes (simulator/institutions)
        from simulator.institutions import engine as PE
        res.processes = PE.install(sim, spec, sim.warmup_end - warm * 1440.0, end)
    if "motivated_deletion" in sim.behavior:  # v14: stored = delivered less motivated deletions (society/storage.py)
        from simulator.society import storage as _ST
        _ST.install(sim, spec)
    if "graymail" in sim.behavior:
        from simulator.society import graymail as GM
        srcs = GM.plan(spec, seed, int(start_d.year))
        srcs = {k: dict(v, subscribers={a: r for a, r in v["subscribers"].items() if a in sim.runtimes})
                for k, v in srcs.items()}
        res.graymail = GM.install(sim, spec, {k: v for k, v in srcs.items() if v["subscribers"]},
                                  sim.warmup_end - warm * 1440.0, end, tz,
                                  lambda s: (orgs.get(s.get("org") or "") or {}).get("domain")
                                  or s["id"].replace("_", "-")[:40] + ".example.com")

    # ---- personal facts, initial knowledge, commitments
    for a, g in entries:
        aid = a["id"]
        for pf in a.get("personal_facts", []) or []:
            sim.add_claim(pf["id"], pf["content"], topics=tuple(pf.get("topics", ("personal",))),
                          category=pf.get("category", "personal"), kind="personal", protected=pf.get("protected"),
                          origin_agent=aid)
            sim.give(aid, pf["id"], channel="self")
        for cid in a.get("knowledge", []) or []:
            sim.give(aid, cid)
        atz = a.get("timezone") or tz
        for c in a.get("commitments", []) or []:
            sim.add_commitment(aid, c.get("kind", "task"),
                               deadline=cal.parse(c["deadline"], atz) if c.get("deadline") is not None else None,
                               description=c.get("description", c.get("id", "")), counterpart=c.get("counterpart"),
                               topics=tuple(c.get("topics", ())), weight=float(c.get("weight", 0.6)),
                               effort=int(c.get("effort", 1)), task=c.get("task"),
                               not_before=cal.parse(c["not_before"], atz) if c.get("not_before") else None, at=0.0)

    # ---- organizations: record stores and standing meetings
    rec = sim.channels["records"]
    meet = sim.channels["meeting"]
    for o in orgs.values():
        for s in o.get("records", []) or []:
            rec.add_store(sim, s["id"], readers=s.get("readers", []), writers=s.get("writers", []),
                          watchers=s.get("watchers", []))
        for m in o.get("standing_meetings", []) or []:
            org_tz = m.get("timezone", tz)
            wd = parse_days([m.get("weekday", "Mon")])[0]
            day = datetime(origin.year, origin.month, origin.day)
            while cal.minutes(day.replace(tzinfo=cal.zone(org_tz))) < end:
                if day.weekday() == wd and day.date() not in cal.holidays:
                    h = float(m.get("hour", 10))
                    t = cal.minutes(day.replace(hour=int(h), minute=int(h % 1 * 60), tzinfo=cal.zone(org_tz)))
                    meet.schedule(sim, m["organizer"], list(m.get("attendees", [])), t,
                                  topics=tuple(m.get("topics", ())), duration=float(m.get("duration", 30)),
                                  recurring_id=m.get("id"))
                day += timedelta(days=1)

    # ---- automated identities
    for a, g in entries:
        bot = res.automated.get(a["id"])
        if bot is None:
            continue
        for rule in a.get("rules", []) or []:
            if rule["type"] == "relay":
                bot.relay(to=list(rule.get("to", [])), topics=tuple(rule.get("topics", ())),
                          categories=tuple(rule.get("categories", ())))
            else:
                bot.periodic(to=list(rule.get("to", [])), weekdays=parse_days(rule.get("days", "Mon-Fri")),
                             hour=float(rule.get("hour", 8)), tz=rule.get("timezone", tz),
                             content=rule.get("content", "Automated notice #{n} ({date})"),
                             topics=tuple(rule.get("topics", ())), category=rule.get("category", "routine"),
                             until=end)

    # ---- timeline (GameMaster: one global, one per organization)
    gms = {"global": GameMaster("global", sim.world, sim)}
    for oid in orgs:
        gms[oid] = GameMaster(oid, sim.world, sim)
    events = list(spec.get("timeline", []) or [])
    sources = {ev["id"]: ev.get("source") or {"kind": "scenario"} for ev in events}
    if "world_conditions" in getattr(sim, "behavior", ()) and spec.get("timeline_files"):
        # v14: sourced public series and events (scenario/timeline.py); conditions live in W(t)
        from simulator.scenario import timeline as TL
        lo = cal.local(sim.warmup_end - warm * 1440.0, tz).date().isoformat()
        hi = cal.local(end, tz).date().isoformat()
        imported, conditions = TL.load_files(spec, Path(__file__).resolve().parents[2], lo, hi)
        sim.world.__dict__["conditions"] = conditions
        known = {ev["id"] for ev in events}
        for ev in imported:
            if ev["id"] not in known:
                events.append(ev)
                sources[ev["id"]] = ev.get("source") or {"kind": "timeline_file"}
    sim.__dict__["event_sources"] = sources
    for ev in events:
        _schedule_event(sim, gms, ev, cal, tz, profiles, orgs, res)
    if "world_conditions" in getattr(sim, "behavior", ()) and spec.get("timeline_files"):
        # v14: people observe sourced conditions directly (local weather; market series on their work feed)
        from simulator.society import observation as OB
        obs = [ev for ev in events if ev.get("series")]  # derived from a series of W(t).conditions
        OB.install(sim, obs, {ev["id"]: cal.parse(ev["at"], ev.get("timezone", tz)) for ev in obs})

    # ---- scripted acts
    for i, s in enumerate(spec.get("scripted", []) or []):
        stz = s.get("timezone", tz)
        t = cal.parse(s["at"], stz)
        task = dict(s["task"]) if s.get("task") else None
        if task and task.get("due") is not None:
            task["due"] = cal.parse(task["due"], stz)
        act = SemanticAct(act_id=f"act.{s['from']}.scripted{i}", sender=s["from"], to=tuple(s.get("to", [])),
                          cc=tuple(s.get("cc", [])), channel=s.get("channel", "email"),
                          speech_act=s.get("speech_act", "inform"), claims=tuple(s.get("claims", [])),
                          refs=tuple(s.get("refs", [])), topics=tuple(s.get("topics", [])),
                          category=s.get("category", "routine"), task=task, intent="scripted",
                          importance=float(s.get("importance", 0.6)))
        sim.at(t, lambda act=act: sim.submit(act))
    return res


AUTHOR_PRIORS_SCHEDULE = {"work": "08:30-17:30", "sleep": "23:00-06:30", "days": "Mon-Fri"}


def _effect(c: dict, cal: Calendar, tz: str) -> dict | None:
    eff = c.get("effect")
    if not eff:
        return None
    eff = copy.deepcopy(eff)
    if "deadline" in eff and not isinstance(eff["deadline"].get("due"), (int, float)):
        eff["deadline"]["due"] = cal.parse(eff["deadline"]["due"], eff["deadline"].get("timezone", tz))
    return eff


AUTO_REL_DEFAULTS = {"manager": True, "same_department": True, "same_org": True, "reciprocal": True}


def _auto_relationships(profiles: dict[str, AgentProfile], opts: dict | None = None) -> None:
    """Org-structure defaults (author prior): manager/report ties, same
    department colleagues, same org acquaintances; explicit ties win.
    Explicit ties are made reciprocal when the other side has none.
    `setting.auto_relationships` switches each rule off (a sparse, partly
    one-way network authors every tie explicitly)."""
    from simulator.agents.profile import REL_TYPES
    o = {**AUTO_REL_DEFAULTS, **(opts or {})}
    ps = list(profiles.values())
    if o["manager"]:
        for p in ps:
            if p.manager and p.manager in profiles:
                p.relationships.setdefault(p.manager, Relationship(p.manager, "manager"))
                profiles[p.manager].relationships.setdefault(p.agent_id, Relationship(p.agent_id, "report"))
    if o["same_department"] or o["same_org"]:
        by_org: dict[str, list[AgentProfile]] = {}
        for p in ps:
            if p.org:
                by_org.setdefault(p.org, []).append(p)
        for members in by_org.values():
            for p in members:
                for q in members:
                    if p is q or q.agent_id in p.relationships:
                        continue
                    if p.department and p.department == q.department:
                        if o["same_department"]:
                            p.relationships[q.agent_id] = Relationship(q.agent_id, "colleague", 0.6)
                    elif o["same_org"]:
                        p.relationships[q.agent_id] = Relationship(q.agent_id, "colleague", 0.3)
    if o["reciprocal"]:
        for p in ps:
            for other, r in list(p.relationships.items()):
                q = profiles.get(other)
                if q is not None and p.agent_id not in q.relationships:
                    recip = REL_TYPES.get(r.type, {}).get("reciprocal", r.type)
                    q.relationships[p.agent_id] = Relationship(p.agent_id, recip, r.weight, dict(r.relevance))


def _schedule_event(sim, gms, ev: dict, cal: Calendar, tz: str, profiles, orgs, res: BuildResult) -> None:
    t = cal.parse(ev["at"], ev.get("timezone", tz))
    sev = float(ev.get("severity", AUTHOR_PRIORS["event"]["severity"]))
    meta_event = {"severity": sev, "scope": ev.get("scope", "world"), "places": list(ev.get("places", [])),
                  "topics": list(ev.get("topics", [])), "orgs": list(ev.get("orgs", [])),
                  "teams": list(ev.get("teams", [])), "affected": list(ev.get("affected", []))}
    if ev.get("exposure"):  # indirect channels (society/exposure.py); absent: the event is unchanged
        meta_event["exposure"] = {c: float(v) for c, v in ev["exposure"].items()}
    cat = ev.get("category", "routine")
    claims = []
    for c in ev.get("claims", []) or []:
        claims.append({"id": c["id"], "content": c["content"], "topics": tuple(c.get("topics", ev.get("topics", ()))),
                       "category": c.get("category", cat), "kind": c.get("kind", "fact"),
                       "protected": c.get("protected"),
                       "effect": _merge(_effect(c, cal, tz) or {}, {"event": meta_event})})
    channel = ev.get("channel", AUTHOR_PRIORS["event"]["channel"])
    scope_org = (ev.get("orgs") or [None])[0]
    gm = gms.get(scope_org) if channel == "org" and scope_org else gms["global"]
    witnesses = list(ev.get("visibility", []))
    if channel == "org":
        # the memo reaches the organization's full agents; low-fidelity members learn only by reading mail
        for o in ev.get("orgs", []):
            witnesses += [a for a, p in profiles.items() if p.org == o and res.fidelity.get(a, "high") == "high" and
                          (not ev.get("teams") or p.department in ev["teams"])]
    ids = gm.originate_event(ev["id"], t, claims, visibility=tuple(dict.fromkeys(witnesses)),
                             affected_entities=tuple(ev.get("affected", [])))
    changes = ev.get("changes", []) or []
    for aid in ev.get("promote", []) or []:  # the event makes these low-fidelity agents central
        sim.at(t, lambda aid=aid: sim.promote(aid, reason=ev["id"]))

    def at_time():
        new_ids = []
        for ch in changes:
            eff = _effect(ch, cal, tz) or {}
            old = sim.world.claims[ch["old"]]
            sim.change_claim(ch["old"], ch["id"], ch["content"], t=t, e_origin=ev["id"], topics=old.topics,
                             category=old.category, effect=eff or None)
            new_ids.append(ch["id"])
            for w in witnesses:
                sim.give(w, ch["id"], t, channel="direct")
        all_ids = ids + new_ids
        if channel == "news":
            sim.channels["news"].broadcast(sim, f"{ev['id']}.news", all_ids, severity=sev,
                                           topics=tuple(ev.get("topics", ())), places=tuple(ev.get("places", ())),
                                           reach=float(ev.get("reach", 1.0)), scope=ev.get("scope", "world"))
        elif channel == "records":
            for cid in all_ids:
                sim.channels["records"].publish(sim, ev["store"], cid, source_event=ev["id"])
    if changes or channel in ("news", "records"):
        sim.at(t, at_time)
