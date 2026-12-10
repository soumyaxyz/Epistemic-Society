"""Generic organization-world builder: a compact brief in, a full scenario spec out.

A brief (JSON or YAML, schema in `BRIEF_SCHEMA`, checked by `check_brief`)
names the organization, its departments (roles, concerns, external contact
mix), the kinds of outside organizations, topics, world facts, a timeline,
broadcast senders and lists. `build_world` expands it to Enron scale with the
procedure of the meridian_2001 builder: K tracked mailboxes over the
departments, untracked heads and executives at high fidelity, thousands of
low-fidelity contacts (internal staff, outside organizations' staff, family
and friends), mailing lists and broadcasters, and a sparse, partly one-way
tracked network. `builders/meridian_2001.py` is this builder on
`briefs/meridian_2001.json` and reproduces that scenario byte for byte.

References inside a brief (resolved after the population is drawn):
  @lead(dept)               the first (senior) tracked agent of a department
  @tracked(dept[,n])        the first n tracked agents of a department (a list)
  @head(dept)               the department's untracked head
  @execs                    the executives (a list)
  @ext(kind,role)           the first outside person of that kind with that role
  @person(KEY)              a named person pinned by the brief's `people` (see below)
  {org(@ext(kind,role))}    inside a string: that person's organization name

`people` pins named individuals into the tracked set: KEY -> {department, role,
sociability, concerns, manager (a reference)}. Each takes the next tracked slot
of its department, in order, so a pinned person listed first is that
department's senior agent. `builders/multi_world.py` composes several briefs
into one world and ties the pinned people across organizations.

The finished world is staffed (simulator/institutions/staffing.py): every member of a modeled organization
holds a position. `--staffing off` writes the unstaffed world.

Run: python -m simulator.scenario.builders.org_world BRIEF.json --out SPEC.yaml [--k 100] [--seed 0]
       [--staffing on|off] [--staffing-seed N]
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from pathlib import Path

import yaml

from simulator.agents.profile import REL_TYPES
from simulator.scenario.builders.names import Names, lognorm_int

DEFAULT_SCALE = {"k": 50, "internal_per_dept": 150, "p_in": 0.07, "p_out": 0.003, "p_head": 0.8, "hubs": 8,
                 "hub_out": 20}

BRIEF_SCHEMA: dict = {
    "type": "object",
    "required": ["id", "name", "setting", "org", "departments", "external_kinds", "topics", "claims"],
    "properties": {
        "id": {"type": "string", "description": "snake_case scenario id"},
        "name": {"type": "string"},
        "description": {"type": "string"},
        "scale": {"type": "object", "description": "k (tracked mailboxes), internal_per_dept (low-fidelity staff per department), p_in, p_out, p_head, hubs, hub_out"},
        "setting": {"type": "object", "required": ["place", "timezone", "start", "days", "domain"],
                    "properties": {"place": {"type": "string"}, "timezone": {"type": "string"},
                                   "start": {"type": "string", "description": "YYYY-MM-DD"},
                                   "days": {"type": "integer"}, "warmup_days": {"type": "integer"},
                                   "holidays": {"type": "array", "items": {"type": "string"}},
                                   "domain": {"type": "string"}, "personal_domain": {"type": "string"},
                                   "chat": {"type": "boolean"}}},
        "org": {"type": "object", "required": ["id", "name"],
                "properties": {"id": {"type": "string"}, "name": {"type": "string"},
                               "short": {"type": "string", "description": "short name used in list and sender names"}}},
        "departments": {"type": "object", "description": "dept id -> {title, roles (last = most senior), concerns {topic: weight}, external {kind: median contacts per tracked agent}}",
                        "additionalProperties": {"type": "object", "required": ["title", "roles", "concerns"],
                                                 "properties": {"title": {"type": "string"},
                                                                "roles": {"type": "array", "items": {"type": "string"}},
                                                                "concerns": {"type": "object", "additionalProperties": {"type": "number"}},
                                                                "external": {"type": "object", "additionalProperties": {"type": "number"}}}}},
        "executives": {"type": "array", "items": {"type": "string"}, "description": "executive roles; the first is the top"},
        "exec_concerns": {"type": "object", "additionalProperties": {"type": "number"}},
        "report_to_top": {"type": "array", "items": {"type": "string"}, "description": "departments whose heads report to the first executive (others report to the second)"},
        "internal_roles": {"type": "array", "items": {"type": "string"}},
        "external_kinds": {"type": "object", "description": "kind -> {group, name, n_orgs, staff, name_parts [[first words], [second words]], roles, concerns, rel_type (client|vendor|regulator), timezones, gov (bool)}",
                           "additionalProperties": {"type": "object"}},
        "topics": {"type": "array", "items": {"type": "string"}},
        "nouns": {"type": "object", "additionalProperties": {"type": "array", "items": {"type": "string"}}},
        "categories": {"type": "array", "items": {"type": "string"}},
        "family": {"type": "object", "description": "roles, cities of tracked agents' family and friends"},
        "personal_facts": {"type": "array", "items": {"type": "string"}, "description": "sentence endings after a first name"},
        "lists": {"type": "array", "description": "extra lists {id, name, departments [ids], internal_per_dept}"},
        "all_list": {"type": "object", "description": "{id, name} of the all-employees list"},
        "list_posters": {"type": "number"},
        "broadcasters": {"type": "array", "description": "{id, name, to [list ids or references], days, hour, content (may use {n}, {date}), topics, category}"},
        "claims": {"type": "array", "description": "world facts {id, content, topics, category, protected?}"},
        "knowledge": {"type": "object", "description": "dept id -> claim ids every tracked agent of the department knows"},
        "lead_knowledge": {"type": "array", "items": {"type": "string"}, "description": "claim ids the senior tracked agent of every department knows"},
        "weekly_report_share": {"type": "number"},
        "timeline": {"type": "array", "description": "events {id, at, category, severity, scope, topics, channel, claims [{id, content}], orgs?, places?, promote?}"},
        "scripted": {"type": "array"},
        "extra_ties": {"type": "array", "description": "{from, to, type, weight}"},
        "people": {"type": "object", "description": "KEY -> {department, role, sociability, concerns, manager}: named tracked people"},
        "cast": {"type": "array", "description": "the cast template (D12): roles each tracked person needs, from which the untracked "
                 "high-fidelity (N) and low-fidelity (M) agents emerge; replaces internal_per_dept and the outside "
                 "pools. Entry {role, kind (internal | family | an external kind), scope (person | department | "
                 "organization), count (median), sigma, regular (bool), fidelity (high | low; default high when "
                 "regular), tie (relationship type), departments [ids], tracked_first (bool), new_rate, new_org_rate}",
                 "items": {"type": "object", "required": ["role"]}},
        "calibration": {"type": "object"},
        "generation": {"type": "object", "description": "generation settings merged over the defaults; e.g. "
                       "writing (per-world writing form and typography; see scenario/schema.py)"},
    },
}

SCOPES = {"world", "nation", "city", "org", "team", "personal"}
CAST_SCOPES = {"person", "department", "organization"}
# rough guidance (D12): warn, never rescale
RATIO_GUIDE = {"N/K": (1.0, 3.0), "M/K": (10.0, 100.0)}
CHANNELS = {"news", "records", "direct", "org"}
REF = re.compile(r"@(lead|tracked|head|ext|execs|person)(?:\(([^)]*)\))?")
# relationship types an outside kind may have with the organization (its reciprocal comes from REL_TYPES)
EXT_REL_TYPES = sorted(set(REL_TYPES) - {"family", "friend", "list", "subscriber", "manager", "report"})


def check_brief(b: dict) -> list[str]:
    """Human-readable problems in a brief (the configurator feeds these back to the LLM)."""
    errs = []
    for k in BRIEF_SCHEMA["required"]:
        if k not in b:
            errs.append(f"missing top-level field {k!r}")
    if errs:
        return errs
    topics = set(b["topics"])
    depts = b["departments"]
    kinds = b["external_kinds"]
    if not depts:
        errs.append("departments is empty")
    for d, v in depts.items():
        if not re.fullmatch(r"[a-z][a-z0-9_]*", d):
            errs.append(f"department id {d!r} must be snake_case")
        if len(v.get("roles") or []) < 2:
            errs.append(f"department {d}: give at least 2 roles (last = most senior)")
        for t in v.get("concerns") or {}:
            if t not in topics:
                errs.append(f"department {d}: concern {t!r} is not in topics")
        for kd in v.get("external") or {}:
            if kd not in kinds:
                errs.append(f"department {d}: external kind {kd!r} is not in external_kinds")
    for kd, v in kinds.items():
        for f in ("group", "name", "n_orgs", "staff", "name_parts", "roles", "concerns", "rel_type", "timezones"):
            if f not in v:
                errs.append(f"external kind {kd}: missing {f!r}")
        if v.get("rel_type") not in (None, *EXT_REL_TYPES):
            errs.append(f"external kind {kd}: rel_type must be one of {EXT_REL_TYPES}")
        np_ = v.get("name_parts")
        if np_ is not None and (not isinstance(np_, list) or len(np_) != 2 or not all(isinstance(x, list) and x for x in np_)):
            errs.append(f"external kind {kd}: name_parts must be two non-empty lists of words")
        for t in v.get("concerns") or {}:
            if t not in topics:
                errs.append(f"external kind {kd}: concern {t!r} is not in topics")
        if v.get("gov") and np_ and len(np_[0]) < int(v.get("n_orgs", 0)):
            errs.append(f"external kind {kd}: gov kinds need one full name per org in name_parts[0] ({v.get('n_orgs')})")
    for t, ns in (b.get("nouns") or {}).items():
        if t not in topics:
            errs.append(f"nouns: topic {t!r} is not in topics")
    for t in ("family", "personal", "social"):
        if t not in topics:
            errs.append(f"topics must include {t!r} (personal mail)")
    cids = set()
    for c in b["claims"]:
        if "id" not in c or "content" not in c:
            errs.append(f"claim {c} needs id and content")
            continue
        cids.add(c["id"])
        for t in c.get("topics") or []:
            if t not in topics:
                errs.append(f"claim {c['id']}: topic {t!r} is not in topics")
    for d, ids in (b.get("knowledge") or {}).items():
        if d not in depts:
            errs.append(f"knowledge: unknown department {d!r}")
        for c in ids:
            if c not in cids:
                errs.append(f"knowledge[{d}]: unknown claim {c!r}")
    for c in b.get("lead_knowledge") or []:
        if c not in cids:
            errs.append(f"lead_knowledge: unknown claim {c!r}")
    cats = set(b.get("categories") or ["crisis", "market", "regulatory", "operations", "routine", "personal", "social"])
    for e in b.get("timeline") or []:
        for f in ("id", "at", "topics", "claims"):
            if f not in e:
                errs.append(f"timeline event {e.get('id', '?')}: missing {f!r}")
        if e.get("category", "routine") not in cats:
            errs.append(f"timeline event {e.get('id')}: category {e.get('category')!r} not in categories")
        if e.get("scope", "world") not in SCOPES:
            errs.append(f"timeline event {e.get('id')}: scope {e.get('scope')!r} must be one of {sorted(SCOPES)}")
        if e.get("channel", "news") not in CHANNELS:
            errs.append(f"timeline event {e.get('id')}: channel {e.get('channel')!r} must be one of {sorted(CHANNELS)}")
        for t in e.get("topics") or []:
            if t not in topics:
                errs.append(f"timeline event {e.get('id')}: topic {t!r} is not in topics")
    for i, e in enumerate(b.get("cast") or []):
        kd = e.get("kind", "internal")
        if "role" not in e:
            errs.append(f"cast[{i}]: missing 'role'")
        if kd not in ("internal", "family") and kd not in kinds:
            errs.append(f"cast[{i}] ({e.get('role')}): kind {kd!r} must be internal, family or an external kind")
        if e.get("scope", "person") not in CAST_SCOPES:
            errs.append(f"cast[{i}] ({e.get('role')}): scope must be one of {sorted(CAST_SCOPES)}")
        if e.get("fidelity") not in (None, "high", "low"):
            errs.append(f"cast[{i}] ({e.get('role')}): fidelity must be high or low")
        if e.get("tie") is not None and e["tie"] not in REL_TYPES:
            errs.append(f"cast[{i}] ({e.get('role')}): tie {e['tie']!r} is not a relationship type")
        for d in e.get("departments") or []:
            if d not in depts:
                errs.append(f"cast[{i}] ({e.get('role')}): unknown department {d!r}")
    people = b.get("people") or {}
    for key, pv in people.items():
        if pv.get("department") not in depts:
            errs.append(f"people[{key}]: unknown department {pv.get('department')!r}")
        for t in pv.get("concerns") or {}:
            if t not in topics:
                errs.append(f"people[{key}]: concern {t!r} is not in topics")
    for x in [*(b.get("broadcasters") or []), *(b.get("scripted") or []), *(b.get("timeline") or []),
              *(b.get("extra_ties") or []), *people.values()]:
        for m in REF.finditer(json.dumps(x)):
            kind, arg = m.group(1), [s.strip() for s in (m.group(2) or "").split(",") if s.strip()]
            if kind in ("lead", "tracked", "head") and (not arg or arg[0] not in depts):
                errs.append(f"reference {m.group(0)}: unknown department")
            if kind == "person" and (len(arg) != 1 or arg[0] not in people):
                errs.append(f"reference {m.group(0)}: unknown person (not in people)")
            if kind == "ext" and (len(arg) != 2 or arg[0] not in kinds or arg[1] not in kinds[arg[0]].get("roles", [])):
                errs.append(f"reference {m.group(0)}: needs @ext(kind,role) with a role listed for that kind")
    return errs


def build_world(b: dict, k: int | None = None, seed: int = 0, names: Names | None = None,
                keys_out: dict | None = None, **scale) -> dict:
    """Expand a brief to a scenario spec. `names` shares one name generator across several builds (so
    ids stay unique in a composed world); `keys_out` receives the pinned people's KEY -> agent id."""
    sc = {**DEFAULT_SCALE, **(b.get("scale") or {}), **{x: v for x, v in scale.items() if v is not None}}
    if k is not None:
        sc["k"] = k
    k, n_internal_per_dept = int(sc["k"]), int(sc["internal_per_dept"])
    p_in, p_out, p_head, n_hubs, hub_out = sc["p_in"], sc["p_out"], sc["p_head"], int(sc["hubs"]), int(sc["hub_out"])
    DEPTS = b["departments"]
    EXT = b["external_kinds"]
    org_id, org_name = b["org"]["id"], b["org"]["name"]
    short = b["org"].get("short") or org_name.split()[0]
    st = b["setting"]
    rng = random.Random(seed)
    names = Names(rng) if names is None else names
    depts = list(DEPTS)
    own_share = float(sc.get("own_dept_share", 0.8))
    pins: dict[str, list] = {d: [] for d in depts}
    for key, pv in (b.get("people") or {}).items():
        pins[pv["department"]].append((key, pv))
    keys: dict[str, str] = {}
    agents, groups, lists, autos = [], {}, [], []
    rel: dict[str, list[dict]] = {}
    meta: dict[str, dict] = {}

    def tie(a: str, c: str, typ: str, w: float) -> None:
        if a != c and not any(r["to"] == c for r in rel.setdefault(a, [])):
            rel[a].append({"to": c, "type": typ, "weight": round(w, 2)})

    # ---- high fidelity: department heads and executives (untracked key actors)
    heads = {}
    for d in depts:
        nm, aid = names.new()
        heads[d] = aid
        meta[aid] = {"id": aid, "name": nm, "org": org_id, "department": d,
                     "role": f"head of {DEPTS[d]['title'].lower()}", "concerns": dict(DEPTS[d]["concerns"]),
                     "traits": {"initiation_rate": 0.25}}
    execs = []
    exec_dept = "executive" if "executive" in DEPTS else depts[0]
    cast = b.get("cast")
    if cast is None and sc.get("pools") != "fixed":  # D12: only K is given; scale.pools "fixed" keeps the old pools
        cast = default_cast(b)
    ex_roles = b.get("executives") or ([] if cast and "executives" in b else
                                       ["chief executive officer", "chief operating officer", "chief financial officer"])
    for role in ex_roles:
        nm, aid = names.new()
        execs.append(aid)
        meta[aid] = {"id": aid, "name": nm, "org": org_id, "department": exec_dept, "role": role,
                     "concerns": dict(b.get("exec_concerns") or {t: 0.5 for t in list(b["topics"])[:4]}),
                     "traits": {"initiation_rate": 0.2}}
    top = set(b.get("report_to_top") or [])
    second = execs[1] if len(execs) > 1 else (execs[0] if execs else None)
    for d in depts:
        if execs:
            meta[heads[d]]["manager"] = execs[0] if d in top else second
    for x in execs[1:]:
        meta[x]["manager"] = execs[0]

    # ---- tracked K
    soc_sigma = float(sc.get("sociability_sigma", 0.0))
    soc_cut = float(sc.get("sociability_cutoff", 15.0))
    soc: dict[str, float] = {}
    per = {d: [] for d in depts}
    for i in range(k):
        d = depts[i % len(depts)]
        nm, aid = names.new()
        roles = DEPTS[d]["roles"]
        senior = len(per[d]) == 0
        role = roles[-1] if senior else rng.choice(roles[:-1])
        conc = {t: round(min(1.0, max(0.1, w + rng.uniform(-0.15, 0.1))), 2) for t, w in DEPTS[d]["concerns"].items()}
        conc.update({"personal": round(rng.uniform(0.2, 0.6), 2), "family": round(rng.uniform(0.3, 0.9), 2),
                     "sports": round(rng.uniform(0.0, 0.6), 2)} if "sports" in b["topics"] else
                    {"personal": round(rng.uniform(0.2, 0.6), 2), "family": round(rng.uniform(0.3, 0.9), 2)})
        mgr = heads[d] if senior or rng.random() < p_head else per[d][0]
        if soc_sigma > 0:
            # one sociability draw per person (D6): it scales every contact count below and sets the
            # activity rank, which calibration maps onto the empirical volume distribution
            # log-normal with a soft exponential cutoff (scale.sociability_cutoff, default 15x typical; 0 = none):
            # email contact counts are heavy-tailed but bend down at the top (Ebel et al. 2002; Clauset et al. 2009)
            while True:
                s_ = math.exp(rng.gauss(0.0, soc_sigma))
                if soc_cut <= 0 or rng.random() < math.exp(-s_ / soc_cut):
                    break
            soc[aid] = s_
            init = round(0.35 * soc[aid], 4)
        else:
            init = round(rng.uniform(0.15, 0.6), 3)
        meta[aid] = {"id": aid, "name": nm, "tracked": True, "org": org_id, "department": d, "role": role,
                     "manager": mgr, "concerns": conc, "traits": {"initiation_rate": init}}
        if pins[d]:
            key, pv = pins[d].pop(0)
            keys[key] = aid
            if pv.get("role"):
                meta[aid]["role"] = pv["role"]
            if pv.get("concerns"):
                meta[aid]["concerns"].update(pv["concerns"])
            if pv.get("sociability") is not None:
                soc[aid] = float(pv["sociability"])
                meta[aid]["traits"]["initiation_rate"] = round(0.35 * soc[aid], 4)
            if pv.get("traits"):
                meta[aid]["traits"].update(pv["traits"])
        per[d].append(aid)
    left = [key for d in depts for key, _ in pins[d]]
    if left:
        raise ValueError(f"people {left}: more pinned people than tracked slots in their department at k={k}")
    tracked = [a for d in depts for a in per[d]]
    if sc.get("disclosure_mean") is not None:
        # how readily each tracked person passes on what they know: log-normal around the mean (own stream, so the
        # population draws above are unchanged); pinned people keep a value the brief gives them
        drng = random.Random(f"{seed}:disclosure")
        mu, sd = float(sc["disclosure_mean"]), float(sc.get("disclosure_sigma", 0.0))
        for a in tracked:
            meta[a]["traits"].setdefault("disclosure", round(mu * math.exp(drng.gauss(-sd * sd / 2, sd)), 3))

    for a in tracked:
        for c in tracked:
            if a == c:
                continue
            same = meta[a]["department"] == meta[c]["department"]
            if rng.random() < (p_in if same else p_out):
                tie(a, c, "colleague", rng.uniform(0.3, 0.8))
    for hb in rng.sample(tracked, min(n_hubs, len(tracked))):
        for c in rng.sample([x for x in tracked if x != hb], min(hub_out, len(tracked) - 1)):
            tie(hb, c, "colleague", rng.uniform(0.3, 0.6))
    for a in tracked + execs + list(heads.values()):
        for h in [*execs, *heads.values()]:
            if h != a and meta[a].get("manager") != h and rng.random() < 0.05:
                tie(a, h, "colleague", rng.uniform(0.2, 0.5))

    fam = b.get("family") or {}
    fam_roles = fam.get("roles") or ["teacher", "nurse", "student", "retired", "engineer", "sales manager", "homemaker",
                                     "accountant", "attorney", "contractor"]
    fam_cities = fam.get("cities") or [st.get("place", "").split(",")[0] or "Springfield"]
    fam_members: list[str] = []
    org_tz: dict[str, str] = {}

    # ---- the cast (D12): the untracked people each tracked person's work and life demand
    def cast_population(entries: list[dict]) -> None:
        crng = random.Random(f"{seed}:cast")
        org_size: dict[str, dict[str, int]] = {}  # kind -> org id -> people placed
        made_names: set[str] = set()

        def new_org(kind: str) -> str:
            v = EXT[kind]
            pa, pb = v["name_parts"]
            gov = bool(v.get("gov"))
            have = org_size.setdefault(kind, {})
            for _ in range(50):
                oname = pa[len(have) % len(pa)] if gov else f"{crng.choice(pa)} {crng.choice(pb)}".strip()
                if oname not in made_names:
                    break
            made_names.add(oname)
            oid = re.sub(r"[^a-z0-9]+", "_", oname.lower()).strip("_")
            if oid in used_oids:
                n = 2
                while f"{oid}_{n}" in used_oids:
                    n += 1
                oid, oname = f"{oid}_{n}", f"{oname} {n}"
            used_oids.add(oid)
            orgs.append({"id": oid, "name": oname, "domain": oid.replace("_", "") + (".example.gov" if gov else ".example"),
                         "kind": kind, **({"archetype": v["archetype"]} if v.get("archetype") else {})})
            org_name_of[oid] = oname
            org_tz[oid] = crng.choice(v["timezones"])
            have[oid] = 0
            if v["group"] not in groups:
                gid_order.append(v["group"])
                groups[v["group"]] = {"id": v["group"], "name": v["name"], "kind": "institution_staff",
                                      "fidelity": "low", "members": []}
            return oid

        def place(kind: str, rate: float) -> str:
            """An outside person's organization: an existing one in proportion to its size, a new one at `rate`."""
            have = org_size.setdefault(kind, {})
            n = sum(have.values())
            gov_full = bool(EXT[kind].get("gov")) and len(have) >= len(EXT[kind]["name_parts"][0])
            if have and (gov_full or crng.random() >= rate / (n + rate)):
                oid = crng.choices(list(have), list(have.values()))[0]
            else:
                oid = new_org(kind)
            have[oid] += 1
            return oid

        def mk(e: dict, kind: str, fid: str, d: str | None, org_rate: float, reg: bool = True) -> str:
            nm, aid = names.new()
            m: dict = {"id": aid, "name": nm, "cast_role": e["role"]}
            if kind == "internal":
                src = DEPTS[d]["concerns"] if d else (b.get("exec_concerns") or DEPTS[depts[0]]["concerns"])
                m.update(org=org_id, role=f"{e['role']}, {DEPTS[d]['title'].lower()}" if d else e["role"])
                if d:
                    m["department"] = d
                internal.setdefault(d, []).append(aid) if d else None
            elif kind == "family":
                src = {"family": 0.9, "personal": 0.8, "social": 0.7}
                m.update(role=e["role"], city=crng.choice(fam_cities))
            else:
                v = EXT[kind]
                oid = place(kind, org_rate)
                src = v["concerns"]
                m.update(org=oid, role=e["role"] if e["role"] in v["roles"] else crng.choice(v["roles"]),
                         timezone=org_tz[oid], _org_peers=oid)
                ext.setdefault(kind, []).append(aid)
                gm.setdefault(v["group"], []).append(aid)
            m["concerns"] = {tp: round(w * crng.uniform(0.5, 1.0), 2) for tp, w in src.items()}
            if fid == "high":
                m["traits"] = {"initiation_rate": round(crng.uniform(0.1, 0.35), 3)}
                high_extra.append(aid)
            else:
                # how often they start mail follows the role's regularity: an occasional contact rarely writes first
                lo_, hi_ = (0.5, 2.0) if reg else (0.1, 0.6)
                m["reactive"] = {"activity": round(math.exp(crng.gauss(0, 1.2)), 4),
                                 "initiation_per_month": round(crng.uniform(lo_, hi_), 2)}
                if kind == "internal":
                    m1.append(aid)
                elif kind == "family":
                    fam_members.append(aid)
            meta[aid] = m
            return aid

        for ei, e in enumerate(entries):
            kind = e.get("kind", "internal")
            scope = e.get("scope", "person")
            reg = bool(e.get("regular", True))
            fid = e.get("fidelity") or ("high" if reg and kind != "family" else "low")
            typ = e.get("tie") or {"internal": "colleague", "family": "family"}.get(kind) or EXT[kind]["rel_type"]
            recip = REL_TYPES[typ]["reciprocal"]
            cnt, sg = float(e.get("count", 1)), float(e.get("sigma", 0.5))
            rate, org_rate = float(e.get("new_rate", 2.0)), float(e.get("new_org_rate", 1.0))
            dsel = [d for d in depts if d in (e.get("departments") or depts)]

            def link(a: str, x: str) -> None:
                w = (crng.betavariate(4, 2) + 0.1) if reg else (crng.betavariate(2, 4) + 0.05)
                tie(a, x, typ, w)
                tie(x, a, recip, w * crng.uniform(0.6, 1.2))

            if scope != "person":  # a shared role, filled once per department or per organization
                units = [[d] for d in dsel] if scope == "department" else [dsel]
                for ds in units:
                    who = [a for d in ds for a in per[d]]
                    if not who:
                        continue  # nobody tracked needs it
                    who += [heads[d] for d in ds]
                    n = lognorm_int(crng, cnt, sg, 1, max(1, int(4 * cnt))) if sg > 0 else max(1, round(cnt))
                    for _ in range(n):
                        x = mk(e, kind, fid, ds[0] if scope == "department" and kind == "internal" else None, org_rate, reg)
                        for a in who:
                            link(a, x)
                continue
            pools: dict[str | None, list[str]] = {}
            tf = bool(e.get("tracked_first", False))  # opt in: ties among tracked people come from p_in / p_out
            for a in tracked:
                d = meta[a]["department"]
                if d not in dsel:
                    continue
                s = soc.get(a, 1.0) if e.get("sociable", kind != "family") else 1.0
                n = lognorm_int(crng, cnt * s, sg, 0, max(1, int(6 * cnt * max(s, 1.0)))) if sg > 0 else round(cnt * s)
                mates = [x for x in per[d] if x != a] if tf else []
                crng.shuffle(mates)
                got: set[str] = set()
                pool = pools.setdefault(d if kind == "internal" else None, [])
                for _ in range(n):
                    if mates:  # tracked people fill the role first
                        x = mates.pop()
                    else:
                        avail = [y for y in pool if y not in got]
                        if avail and e.get("shared", kind != "family") and crng.random() < len(pool) / (len(pool) + rate):
                            x = crng.choice(avail)
                        else:
                            x = mk(e, kind, fid, d if kind == "internal" else None, org_rate, reg)
                            pool.append(x)
                    got.add(x)
                    link(a, x)

    if not cast:
        # ---- low fidelity: internal staff
        iroles = b.get("internal_roles") or ["analyst", "associate", "assistant", "specialist", "coordinator", "manager",
                                             "scheduler", "accountant"]
        internal = {d: [] for d in depts}
        m1 = []
        for d in depts:
            for _ in range(n_internal_per_dept):
                nm, aid = names.new()
                role = rng.choice(iroles)
                conc = {t: round(w * rng.uniform(0.5, 1.0), 2) for t, w in DEPTS[d]["concerns"].items()}
                meta[aid] = {"id": aid, "name": nm, "department": d, "role": f"{role}, {DEPTS[d]['title'].lower()}",
                             "concerns": conc, "reactive": {"activity": round(math.exp(rng.gauss(0, 1.2)), 4),
                                                            "initiation_per_month": round(rng.uniform(0.5, 3.0), 2)}}
                internal[d].append(aid)
                m1.append(aid)
        groups["M1"] = {"id": "M1", "name": f"{short} staff outside the tracked set", "kind": "people", "org": org_id,
                        "fidelity": "low", "members": m1}

        # ---- low fidelity: external organizations
        orgs = [{"id": org_id, "name": org_name, "domain": st["domain"], "departments": depts,
                 **({"archetype": b["org"]["archetype"]} if b["org"].get("archetype") else {}),
                 **({"exposure": dict(b["org"]["exposure"])} if b["org"].get("exposure") else {})}]
        org_name_of = {org_id: org_name}
        ext: dict[str, list[str]] = {}
        gm: dict[str, list[str]] = {}
        gid_order: list[str] = []
        used_oids = {org_id}
        for kind, v in EXT.items():
            gid, gname, n_org, staff = v["group"], v["name"], int(v["n_orgs"]), float(v["staff"])
            pa, pb = v["name_parts"]
            gov = bool(v.get("gov"))
            made = set()
            for j in range(n_org):
                for _ in range(50):
                    oname = pa[j % len(pa)] if gov else f"{rng.choice(pa)} {rng.choice(pb)}".strip()
                    if oname not in made:
                        break
                made.add(oname)
                oid = re.sub(r"[^a-z0-9]+", "_", oname.lower()).strip("_")
                if oid in used_oids:  # a small name pool (or two kinds sharing words) repeats a name: keep ids unique
                    n = 2
                    while f"{oid}_{n}" in used_oids:
                        n += 1
                    oid, oname = f"{oid}_{n}", f"{oname} {n}"
                used_oids.add(oid)
                dom = oid.replace("_", "") + (".example.gov" if gov else ".example")
                orgs.append({"id": oid, "name": oname, "domain": dom, "kind": kind,
                             **({"archetype": v["archetype"]} if v.get("archetype") else {})})
                org_name_of[oid] = oname
                tz = rng.choice(v["timezones"])
                for _ in range(lognorm_int(rng, staff, 0.4, 3, int(3 * staff))):
                    nm, aid = names.new()
                    meta[aid] = {"id": aid, "name": nm, "org": oid, "role": rng.choice(v["roles"]), "timezone": tz,
                                 "concerns": {t: round(w * rng.uniform(0.5, 1.0), 2) for t, w in v["concerns"].items()},
                                 "reactive": {"activity": round(math.exp(rng.gauss(0, 1.2)), 4),
                                              "initiation_per_month": round(rng.uniform(0.3, 2.0), 2)}}
                    ext.setdefault(kind, []).append(aid)
                    gm.setdefault(gid, []).append(aid)
                    meta[aid]["_org_peers"] = oid
            if gid not in groups:
                gid_order.append(gid)
            groups.setdefault(gid, {"id": gid, "name": gname, "kind": "institution_staff", "fidelity": "low",
                                    "members": []})
    high_extra: list[str] = []
    if cast:
        internal = {d: [] for d in depts}
        m1 = []
        orgs = [{"id": org_id, "name": org_name, "domain": st["domain"], "departments": depts,
                 **({"archetype": b["org"]["archetype"]} if b["org"].get("archetype") else {}),
                 **({"exposure": dict(b["org"]["exposure"])} if b["org"].get("exposure") else {})}]
        org_name_of = {org_id: org_name}
        ext, gm, gid_order, used_oids = {}, {}, [], {org_id}
        cast_population(cast)
        groups["M1"] = {"id": "M1", "name": f"{short} staff outside the tracked set", "kind": "people", "org": org_id,
                        "fidelity": "low", "members": m1}
    by_org: dict[str, list[str]] = {}
    for aid, m in meta.items():
        if m.get("_org_peers"):
            by_org.setdefault(m["_org_peers"], []).append(aid)

    # ---- contacts of the high-fidelity agents
    rtype = {kd: v["rel_type"] for kd, v in EXT.items()}
    vendors_with_invoice = []
    for a in tracked + list(heads.values()) + execs:
        d = meta[a]["department"]
        s = soc.get(a, 1.0)
        if not cast:
            n_int = lognorm_int(rng, (22 if a in tracked else 30) * s, 0.7, 4, 120 if s == 1.0 else 400)
            own = internal[d]
            other = [x for dd in depts if dd != d for x in internal[dd]]
            for x in (rng.sample(own, min(len(own), int(n_int * own_share)))
                      + rng.sample(other, min(len(other), int(n_int * round(1 - own_share, 6))))):
                w = rng.betavariate(2, 4) + 0.1
                tie(a, x, "colleague", w)
                tie(x, a, "colleague", w * rng.uniform(0.6, 1.2))
            for kind, med in (DEPTS[d].get("external") or {}).items():
                pool = ext.get(kind, [])
                n = lognorm_int(rng, med * s, 0.6, 0, len(pool))
                for x in rng.sample(pool, n):
                    w = rng.betavariate(2, 3) + 0.05
                    tie(a, x, rtype[kind], w)
                    tie(x, a, REL_TYPES[rtype[kind]]["reciprocal"], w * rng.uniform(0.6, 1.2))
                    if kind == "vendor" and rng.random() < 0.08:
                        vendors_with_invoice.append((x, a))
        if a in tracked and not (cast and any(e.get("kind") == "family" for e in cast)):
            for _ in range(lognorm_int(rng, 3, 0.5, 1, 8)):
                nm, fid = names.new()
                is_fam = rng.random() < 0.55
                meta[fid] = {"id": fid, "name": nm, "role": rng.choice(fam_roles), "city": rng.choice(fam_cities),
                             "concerns": {"family": 0.9, "personal": 0.8,
                                          **({"sports": round(rng.uniform(0, 0.8), 2)} if "sports" in b["topics"] else {}),
                                          "social": 0.7},
                             "schedule": {"work": "08:00-17:00", "sleep": "23:00-06:30", "days": "Mon-Fri"},
                             "reactive": {"activity": round(math.exp(rng.gauss(0.5, 1.0)), 4),
                                          "initiation_per_month": round(rng.uniform(1.0, 4.0), 2)}}
                w = 0.9 if is_fam else 0.7
                tie(a, fid, "family" if is_fam else "friend", w)
                tie(fid, a, "family" if is_fam else "friend", w)
                fam_members.append(fid)
    groups["M7"] = {"id": "M7", "name": "family and friends", "kind": "people", "fidelity": "low",
                    "members": fam_members}
    for members in [*by_org.values(), *internal.values()]:
        for x in members:
            for y in rng.sample(members, min(len(members) - 1, rng.choice([0, 1, 2, 3]))):
                tie(x, y, "colleague", rng.uniform(0.1, 0.3))
    fin = "finance" if "finance" in b["topics"] else None
    for x, a in vendors_with_invoice:
        meta[x]["reactive"]["schedule"] = [{
            "every": "monthly", "day": rng.choice([1, 10, 15, 20]), "hour": 10, "to": [a],
            "content": f"Invoice no. {{n}} from {meta[x]['name']} ({org_name_of[meta[x]['org']]}), issued {{date}}",
            "topics": [fin] if fin else [], "category": "routine"}]

    # ---- references
    def first_ext(kind: str, role: str) -> str:
        x = next((x for x in ext.get(kind, []) if meta[x]["role"] == role), None)
        if x is None and cast:  # the scenario names this person, so they exist
            nm, x = names.new()
            oid = (ext.get(kind) and meta[ext[kind][0]]["org"]) or None
            if oid is None:
                raise ValueError(f"@ext({kind},{role}): no organization of kind {kind} in the cast")
            meta[x] = {"id": x, "name": nm, "org": oid, "role": role, "timezone": org_tz.get(oid, st["timezone"]),
                       "concerns": dict(EXT[kind]["concerns"]), "cast_role": role,
                       "reactive": {"activity": 1.0, "initiation_per_month": 1.0}}
            ext[kind].append(x)
            gm.setdefault(EXT[kind]["group"], []).append(x)
        return x

    def resolve(v):
        if isinstance(v, list):
            out = []
            for x in v:
                r = resolve(x)
                out.extend(r if isinstance(r, list) and isinstance(x, str) and x.startswith("@") else [r])
            return out
        if isinstance(v, dict):
            return {kk: resolve(vv) for kk, vv in v.items()}
        if not isinstance(v, str):
            return v
        v = re.sub(r"\{org\((@ext\([^)]*\))\)\}", lambda m: org_name_of[meta[resolve(m.group(1))]["org"]], v)
        m = REF.fullmatch(v)
        if not m:
            return v
        kind, arg = m.group(1), [s.strip() for s in (m.group(2) or "").split(",") if s.strip()]
        if kind == "lead":
            if not per[arg[0]]:
                raise ValueError(f"{v}: department {arg[0]} has no tracked agent at k={k}")
            return per[arg[0]][0]
        if kind == "tracked":
            return per[arg[0]][: int(arg[1])] if len(arg) > 1 else list(per[arg[0]])
        if kind == "head":
            return heads[arg[0]]
        if kind == "execs":
            return list(execs)
        if kind == "person":
            return keys[arg[0]]
        return first_ext(arg[0], arg[1])

    # ---- mailing lists and broadcast senders
    def mklist(lid: str, name: str, subs: list[str]) -> None:
        lists.append({"id": lid, "name": name, "subscribers": sorted(set(subs))})
    lp = float(b.get("list_posters", 0.3))
    for d in depts:
        mklist(f"list_{d}", f"{DEPTS[d]['title']} (all)", per[d] + [heads[d]] + internal[d])
        posters = [a for a in per[d] if rng.random() < lp] + rng.sample(internal[d], min(8, len(internal[d])))
        for a in posters:
            tie(a, f"list_{d}", "list", rng.uniform(0.05, 0.2))
    everyone = tracked + list(heads.values()) + execs + m1 + [x for x in high_extra if meta[x].get("org") == org_id]
    al = b.get("all_list") or {"id": "list_all", "name": f"{short} (all employees)"}
    mklist(al["id"], al["name"], everyone)
    for L in b.get("lists") or []:
        n_i = int(L.get("internal_per_dept", 20))
        mklist(L["id"], L["name"], [a for d in depts if d in L.get("departments", []) for a in per[d] + internal[d][:n_i]])
    for a in execs:
        tie(a, al["id"], "list", 0.3)
    for bc in b.get("broadcasters") or []:
        rule = {"type": "periodic", "to": resolve(bc["to"]), "days": bc.get("days", "Mon-Fri"),
                "hour": bc.get("hour", 9), "content": bc["content"], "topics": bc.get("topics", []),
                "category": bc.get("category", "routine")}
        autos.append({"id": bc["id"], "name": bc["name"], "rules": [rule]})

    # ---- world content, commitments, timeline
    claims = [dict(c) for c in b["claims"]]
    know_by = b.get("knowledge") or {}
    lead_know = list(b.get("lead_knowledge") or [])
    wr = float(b.get("weekly_report_share", 0.5))
    pfacts = b.get("personal_facts") or ["is training for a fall marathon", "just bought a house",
                                          "has a daughter starting kindergarten", "is coaching a youth soccer team",
                                          "is taking evening classes", "is planning a family vacation"]
    for d, ids in per.items():
        for a in ids:
            know = list(know_by.get(d, []))
            if a == per[d][0]:
                know = know + lead_know
            if know:
                meta[a]["knowledge"] = know
            if rng.random() < wr:
                meta[a]["recurring"] = [{"id": "weekly_report", "description": f"Weekly {DEPTS[d]['title'].lower()} report",
                                         "weekday": "Fri", "hour": 15, "counterpart": meta[a]["manager"],
                                         "topics": [next(iter(DEPTS[d]["concerns"]))], "weight": 0.6}]
            meta[a]["personal_facts"] = [{"id": f"P-{a.upper()}", "content": f"{meta[a]['name'].split()[0]} " + rng.choice(pfacts),
                                          "topics": ["personal"]}]
    timeline = resolve(b.get("timeline") or [])
    for e in timeline:
        if "promote" in e and isinstance(e["promote"], str):
            e["promote"] = [e["promote"]]
    for t in b.get("extra_ties") or []:
        tie(resolve(t["from"]), resolve(t["to"]), t.get("type", "colleague"), float(t.get("weight", 0.5)))
    scripted = resolve(b.get("scripted") or [])
    for key, pv in (b.get("people") or {}).items():
        if pv.get("manager"):
            meta[keys[key]]["manager"] = resolve(pv["manager"])
    if keys_out is not None:
        keys_out.update(keys)

    # ---- assemble
    for aid, m in meta.items():
        m.pop("_org_peers", None)
        if rel.get(aid):
            m["relationships"] = rel[aid]
    for gid in gid_order:
        groups[gid]["members"] = gm.get(gid, [])
    group_list = [{"id": "M0", "name": "department heads and executives (untracked, high fidelity)", "kind": "people",
                   "org": org_id, "fidelity": "high", "members": [meta[a] for a in [*heads.values(), *execs, *high_extra]]}]
    for gid in ["M1", *gid_order, "M7"]:
        g = groups.get(gid)
        if g:
            group_list.append({**{kk: vv for kk, vv in g.items() if kk != "members"},
                               "members": [meta[a] for a in g["members"]]})
    group_list = [g for g in group_list if not cast or g["members"] or g["id"] in ("M0", "M1")]
    group_list.append({"id": "M8", "name": "mailing lists", "kind": "list", "org": org_id, "members": lists})
    if autos:
        group_list.append({"id": "M9", "name": "automated broadcast senders", "kind": "automated", "org": org_id,
                           "members": autos})
    n_lofi = sum(len(g["members"]) for g in group_list if g.get("fidelity") == "low")
    desc = b.get("description") or f"{org_name}: generated from a brief."
    spec = {
        "scenario": {"id": b["id"], "name": b["name"],
                     "description": desc.format(k=k, n_key=len(heads) + len(execs), n_lofi=n_lofi)},
        "setting": {"place": st["place"], "timezone": st["timezone"], "start": st["start"], "days": int(st["days"]),
                    "warmup_days": int(st.get("warmup_days", 3)), "holidays": list(st.get("holidays") or []),
                    "domain": st["domain"], "chat": bool(st.get("chat", False)),
                    "personal_domain": st.get("personal_domain", "homemail.example.net"), "observe": "tracked",
                    "auto_relationships": {"manager": True, "same_department": False, "same_org": False,
                                           "reciprocal": False}},
        "taxonomy": {"topics": {t: ({"nouns": b["nouns"][t]} if t in (b.get("nouns") or {}) else {}) for t in b["topics"]},
                     "categories": list(b.get("categories") or ["crisis", "market", "regulatory", "operations", "routine",
                                                                "personal", "social"])},
        "organizations": orgs,
        "defaults": {"traits": {"initiation_rate": 0.35}},
        "agents": [meta[a] for a in tracked],
        "groups": group_list,
        "claims": claims,
        "timeline": timeline,
        "scripted": scripted,
        "generation": {"seed": 0, "decision": "rule", "writer": "template", "reader": "identity",
                       **json.loads(json.dumps(b.get("generation") or {}))},
        "calibration": dict(b.get("calibration") or {}),
    }
    if not spec["setting"]["holidays"]:
        spec["setting"].pop("holidays")
    if st.get("collection_lag_days") is not None:  # when the corpus is taken (simulator/society/keeping.py)
        spec["setting"]["collection_lag_days"] = st["collection_lag_days"]
    for k in ("timeline_files", "calendars"):  # v14 world sections (scenario/timeline.py, institutions/work.py)
        if b.get(k):
            spec[k] = json.loads(json.dumps(b[k]))
    return spec


CAST_DEFAULT = {"colleagues": 2, "occasional": 6, "outside": 10.0, "family": 3}


def default_cast(b: dict, outward: float = 1.0, counts: dict | None = None) -> list[dict]:
    """The cast template a brief gets when it names none (D12): the roles around each tracked person. Counts are
    per tracked person (scope person) or per unit (department, organization); outside contacts split over the
    brief's outside kinds by the departments' relative external weights, scaled by the outward level. `counts`
    (colleagues, occasional, outside, family) come from the organization's archetype (org_archetypes.STRUCTURE);
    without them the template is CAST_DEFAULT."""
    c = {**CAST_DEFAULT, **(counts or {})}
    w: dict[str, float] = {}
    for v in (b.get("departments") or {}).values():
        for kd, x in (v.get("external") or {}).items():
            w[kd] = w.get(kd, 0.0) + float(x)
    tot = sum(w.values()) or 1.0
    kinds = b.get("external_kinds") or {}
    cast = [
        {"role": "close colleague", "kind": "internal", "scope": "person", "count": c["colleagues"], "regular": True,
         "new_rate": 1.0},
        {"role": "department administrator", "kind": "internal", "scope": "department", "count": 1, "sigma": 0,
         "regular": True},
        {"role": "staff member dealt with occasionally", "kind": "internal", "scope": "person", "count": c["occasional"],
         "regular": False, "new_rate": 3.0},
    ]
    for kd, x in sorted(w.items()):
        if kd in kinds and x > 0:
            cast.append({"role": f"contact at {kinds[kd].get('name', kd)}", "kind": kd, "scope": "person",
                         "count": round(float(c["outside"]) * outward * x / tot, 2), "regular": False})
    cast.append({"role": "family member or friend", "kind": "family", "scope": "person", "count": c["family"],
                 "regular": True, "fidelity": "low", "shared": False})
    return cast


def population_report(spec: dict) -> dict:
    """K (tracked), N (untracked high fidelity), M (low fidelity), their ratios, and warnings that name the cast
    roles driving a ratio outside the rough guidance (D12). Warnings only: nothing is rescaled."""
    from collections import Counter
    from simulator.scenario.schema import all_agent_entries
    k = n = m = 0
    by_role: dict[str, Counter] = {"high": Counter(), "low": Counter()}
    for a, g in all_agent_entries(spec):
        if (g or {}).get("kind") in ("list", "automated") or a.get("subscribers") is not None or a.get("rules"):
            continue
        fid = a.get("fidelity") or (g or {}).get("fidelity") or "high"
        if a.get("tracked"):
            k += 1
        elif fid == "high":
            n += 1
            by_role["high"][a.get("cast_role") or "head or executive"] += 1
        else:
            m += 1
            by_role["low"][a.get("cast_role") or (g or {}).get("name", "other")] += 1
    ratios = {"N/K": round(n / max(k, 1), 2), "M/K": round(m / max(k, 1), 2)}
    warn = []
    for r, (lo, hi) in RATIO_GUIDE.items():
        v = ratios[r]
        if not lo <= v <= hi:
            top = ", ".join(f"{x} {c}" for x, c in by_role["high" if r == "N/K" else "low"].most_common(3))
            warn.append(f"{r} = {v} (guide {lo:g}-{hi:g}); largest roles: {top}")
    return {"K": k, "N": n, "M": m, **ratios, "warnings": warn,
            "roles": {f: dict(c.most_common()) for f, c in by_role.items()}}


def load_brief(path: str | Path) -> dict:
    t = Path(path).read_text()
    return json.loads(t) if str(path).endswith(".json") else yaml.safe_load(t)


def dump_spec(spec: dict, out: Path, header: str) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(header + yaml.safe_dump(spec, sort_keys=False, allow_unicode=True, width=200))


# ---- staffing: part of building a world (simulator/institutions/staffing.py)
# Every builder entry point that writes a final spec staffs it after building and before validation, so every
# member of a modeled organization holds a position. `--staffing off` writes the world without staffing.

def add_staffing_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--staffing", choices=("on", "off"), default="on",
                    help="give every member of a modeled organization a position (simulator/institutions/staffing.py); "
                         "off reproduces the unstaffed builds (default: on)")
    ap.add_argument("--staffing-seed", type=int, default=None, help="staffing seed (default: --seed)")


def staffing_seed(a: argparse.Namespace, build_seed: int | None = None) -> int | None:
    """The staffing seed of parsed builder arguments (default: the build seed, `--seed` unless given), None when
    staffing is off."""
    if a.staffing == "off":
        return None
    if a.staffing_seed is not None:
        return a.staffing_seed
    return a.seed if build_seed is None else build_seed


def rebuild_flags(seed: int | None) -> str:
    """Staffing flags for a header's rebuild command (a deterministic builder at --seed 0, staffing on by default)."""
    return " --staffing off" if seed is None else ("" if seed == 0 else f" --staffing-seed {seed}")


def apply_staffing(spec: dict, seed: int | None) -> dict:
    """Staff the spec in place with `seed`; None leaves it unstaffed."""
    if seed is not None:
        from simulator.institutions.staffing import staff
        staff(spec, seed)
    return spec


def staffing_flags(a: argparse.Namespace) -> str:
    """The staffing flags for a generated header's command line (empty when off, as the unstaffed builds were)."""
    if a.staffing == "off":
        return ""
    return " --staffing on" + (f" --staffing-seed {a.staffing_seed}" if a.staffing_seed is not None else "")


def staffing_note(seed: int | None) -> str:
    """The header line that records staffing (empty when off)."""
    if seed is None:
        return ""
    return (f"# Staffing on (seed {seed}): every member of a modeled organization holds a position "
            f"(simulator/institutions/staffing.py).\n")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m simulator.scenario.builders.org_world")
    ap.add_argument("brief", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    add_staffing_args(ap)
    a = ap.parse_args(argv)
    b = load_brief(a.brief)
    errs = check_brief(b)
    if errs:
        raise SystemExit("\n".join(errs))
    sseed = staffing_seed(a)
    spec = apply_staffing(build_world(b, a.k, a.seed), sseed)
    from simulator.scenario.validator import validate
    errs = validate(spec)
    if errs:
        raise SystemExit("\n".join(errs[:20]))
    dump_spec(spec, a.out, f"# Generated by python -m simulator.scenario.builders.org_world {a.brief} --seed {a.seed}"
                           f"{staffing_flags(a)}\n" + staffing_note(sseed))
    print(json.dumps({"k": len(spec["agents"]), "groups": {g["id"]: len(g["members"]) for g in spec["groups"]},
                      "orgs": len(spec["organizations"]), "bytes": a.out.stat().st_size}))
    rep = population_report(spec)
    print(json.dumps({x: rep[x] for x in ("K", "N", "M", "N/K", "M/K")}))
    for w in rep["warnings"]:
        print("warning:", w)


if __name__ == "__main__":
    main()
