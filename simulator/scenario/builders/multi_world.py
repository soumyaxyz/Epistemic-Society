"""Multi-organization worlds: one org_world build per organization, composed into one scenario.

A composite brief names the shared setting (place, timezone, period, topics,
categories), one member brief per organization (an ordinary org_world brief:
departments, outside kinds, broadcasters, its own claims and events; a member
may pin named people with `people`), and what crosses the organizations:
ties between pinned people, their starting knowledge, shared claims, events
and scripted acts. Each member is built by `org_world.build_world` with one
shared name generator, so ids and names are unique across the world; its
group ids are prefixed with its organization id. Nothing in the simulator
knows a world was composed: the result is one ordinary scenario spec.

Composite brief:
  id, name, core_idea (the author's one-line seed, verbatim), description, setting {place, timezone, start, days, warmup_days, holidays, personal_domain},
  topics, categories, nouns, calibration, defaults {traits: world-wide trait defaults},
  members: [org_world brief (its setting gives only domain, and optionally place / personal_domain) | {brief: path}]
  ties: [{id?, from: KEY, to: KEY, type, weight, both (default true)}]   cross-organization core ties
  knowledge: {KEY | organization id | department id: [claim ids]}   (an organization or department: all its tracked)
  claims, timeline, scripted          may reference @person(KEY)

The tie weights are parameters of the world: `--tie cd=0.9` (or tie_weights={"cd": 0.9}) overrides the tie
with id cd, so one world can be run with a strong or a weak link between two people.

The composed world is staffed (simulator/institutions/staffing.py): every member of a modeled organization
holds a position. `--staffing off` writes the world without staffing.

Run: python -m simulator.scenario.builders.multi_world BRIEF.json --out SPEC.yaml [--seed 0] [--tie ID=W ...]
       [--staffing on|off] [--staffing-seed N]
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import re
from pathlib import Path

from simulator.agents.profile import REL_TYPES
from simulator.scenario.builders.names import Names
from simulator.scenario.builders.org_world import (add_staffing_args, apply_staffing, build_world, check_brief, dump_spec,
                                                   load_brief, staffing_flags, staffing_note, staffing_seed)

ROOT = Path(__file__).resolve().parents[3]
PERSON = re.compile(r"@person\(([^)]+)\)")


def member_brief(mb: dict, m: dict) -> dict:
    """A member brief with the composite's shared setting, topics and categories."""
    b = copy.deepcopy(load_brief(ROOT / m["brief"]) if set(m) == {"brief"} else m)
    own = b.get("setting") or {}
    b["setting"] = {**mb["setting"], **{x: own[x] for x in ("domain", "place", "personal_domain") if x in own}}
    b["topics"] = list(dict.fromkeys([*mb["topics"], *(b.get("topics") or [])]))
    if mb.get("categories"):
        b["categories"] = list(mb["categories"])
    b.setdefault("claims", [])
    b.pop("calibration", None)
    short = b["org"].get("short") or b["org"]["name"].split()[0]
    b.setdefault("all_list", {"id": f"list_all_{b['org']['id']}", "name": f"{short} (all)"})
    return b


def check_multi(mb: dict) -> list[str]:
    errs = []
    for f in ("id", "name", "setting", "topics", "members"):
        if f not in mb:
            errs.append(f"missing top-level field {f!r}")
    if errs:
        return errs
    seen: dict[str, str] = {}
    keys: set[str] = set()
    for m in mb["members"]:
        b = member_brief(mb, m)
        oid = b["org"]["id"]
        errs += [f"member {oid}: {e}" for e in check_brief(b)]
        for d in b["departments"]:
            if d in seen:
                errs.append(f"department id {d!r} is used by {seen[d]} and {oid} (department ids are world-wide)")
            seen[d] = oid
        for key in b.get("people") or {}:
            if key in keys:
                errs.append(f"person {key!r} is pinned by two members")
            keys.add(key)
    cids = {c["id"] for c in mb.get("claims") or []}
    for m in mb["members"]:
        cids |= {c["id"] for c in member_brief(mb, m)["claims"]}
    for t in mb.get("ties") or []:
        for end in ("from", "to"):
            if t.get(end) not in keys:
                errs.append(f"tie {t.get('id', '?')}: unknown person {t.get(end)!r}")
        if t.get("type", "colleague") not in REL_TYPES:
            errs.append(f"tie {t.get('id', '?')}: unknown type {t.get('type')!r}")
    holders = keys | {member_brief(mb, m)["org"]["id"] for m in mb["members"]} | set(seen)
    for key, ids in (mb.get("knowledge") or {}).items():
        if key not in holders:
            errs.append(f"knowledge: unknown person, organization or department {key!r}")
        for c in ids:
            if c not in cids:
                errs.append(f"knowledge[{key}]: unknown claim {c!r}")
    for x in [*(mb.get("timeline") or []), *(mb.get("scripted") or [])]:
        for key in PERSON.findall(json.dumps(x)):
            if key not in keys:
                errs.append(f"reference @person({key}): unknown person")
    return errs


def _resolve(v, keys: dict[str, str]):
    if isinstance(v, list):
        return [keys[PERSON.fullmatch(x).group(1)] if isinstance(x, str) and PERSON.fullmatch(x) else _resolve(x, keys)
                for x in v]
    if isinstance(v, dict):
        return {k: _resolve(x, keys) for k, x in v.items()}
    if isinstance(v, str) and PERSON.fullmatch(v):
        return keys[PERSON.fullmatch(v).group(1)]
    return v


def build_multi(mb: dict, seed: int = 0, tie_weights: dict[str, float] | None = None,
                staffing_seed: int | None = None) -> dict:
    """The composed world; staffed with `staffing_seed` (simulator/institutions/staffing.py), unstaffed when None."""
    errs = check_multi(mb)
    if errs:
        raise ValueError("\n".join(errs))
    names = Names(random.Random(seed))
    keys: dict[str, str] = {}
    parts = []
    for i, m in enumerate(mb["members"]):
        b = member_brief(mb, m)
        got: dict[str, str] = {}
        spec = build_world(b, seed=seed * 1000 + i, names=names, keys_out=got)
        oid = b["org"]["id"]
        for g in spec["groups"]:
            g["id"] = f"{oid}_{g['id']}"
        keys.update(got)
        parts.append(spec)

    orgs: dict[str, dict] = {}
    for sp in parts:
        for o in sp["organizations"]:
            orgs.setdefault(o["id"], o)
    topics: dict[str, dict] = {}
    for sp in parts:
        for t, v in sp["taxonomy"]["topics"].items():
            topics.setdefault(t, {}).update(v)
    for t, ns in (mb.get("nouns") or {}).items():
        topics.setdefault(t, {})["nouns"] = list(ns)
    st = mb["setting"]
    first = parts[0]["setting"]
    setting = {**first, "place": st["place"], "timezone": st["timezone"], "start": st["start"], "days": int(st["days"]),
               "warmup_days": int(st.get("warmup_days", 3)), "holidays": list(st.get("holidays") or [])}
    if not setting["holidays"]:
        setting.pop("holidays")
    spec = {
        "scenario": {"id": mb["id"], "name": mb["name"], "description": mb.get("description") or mb["name"],
                     **({"core_idea": mb["core_idea"]} if mb.get("core_idea") else {})},
        "setting": setting,
        "taxonomy": {"topics": topics, "categories": list(mb.get("categories") or parts[0]["taxonomy"]["categories"])},
        "organizations": list(orgs.values()),
        "defaults": {**parts[0]["defaults"], **(mb.get("defaults") or {}),
                     "traits": {**parts[0]["defaults"].get("traits", {}), **((mb.get("defaults") or {}).get("traits") or {})}},
        "agents": [a for sp in parts for a in sp["agents"]],
        "groups": [g for sp in parts for g in sp["groups"]],
        "claims": [c for sp in parts for c in sp["claims"]] + [dict(c) for c in mb.get("claims") or []],
        "timeline": [e for sp in parts for e in sp["timeline"]] + _resolve(copy.deepcopy(mb.get("timeline") or []), keys),
        "scripted": [x for sp in parts for x in sp["scripted"]] + _resolve(copy.deepcopy(mb.get("scripted") or []), keys),
        "generation": parts[0]["generation"],
        "calibration": dict(mb.get("calibration") or {}),
    }
    for k in ("timeline_files", "calendars"):  # v14 world sections (scenario/timeline.py, institutions/work.py)
        if mb.get(k):
            spec[k] = json.loads(json.dumps(mb[k]))
    for e in spec["timeline"]:
        if "promote" in e and isinstance(e["promote"], str):
            e["promote"] = [e["promote"]]

    def dupes(xs):
        seen, d = set(), set()
        for x in xs:
            (d if x in seen else seen).add(x)
        return sorted(d)
    every = [a["id"] for a in spec["agents"]] + [m["id"] for g in spec["groups"] for m in g["members"]]
    for what, ids in (("agent/list/sender", every), ("claim", [c["id"] for c in spec["claims"]]),
                      ("event", [e["id"] for e in spec["timeline"]]), ("organization", [o["id"] for o in spec["organizations"]])):
        if dupes(ids):
            raise ValueError(f"duplicate {what} ids across members: {dupes(ids)[:10]}")

    entry = {a["id"]: a for a in spec["agents"]}
    entry.update({m["id"]: m for g in spec["groups"] for m in g["members"]})

    def tie(a: str, c: str, typ: str, w: float) -> None:
        rel = entry[a].setdefault("relationships", [])
        for r in rel:
            if r["to"] == c:
                r.update(type=typ, weight=round(w, 2))
                return
        rel.append({"to": c, "type": typ, "weight": round(w, 2)})
    tw = tie_weights or {}
    unknown = set(tw) - {t.get("id") for t in mb.get("ties") or []}
    if unknown:
        raise ValueError(f"tie weight for unknown tie id(s) {sorted(unknown)}")
    for t in mb.get("ties") or []:
        w = float(tw.get(t.get("id"), t.get("weight", 0.5)))
        typ = t.get("type", "colleague")
        tie(keys[t["from"]], keys[t["to"]], typ, w)
        if t.get("both", True):
            tie(keys[t["to"]], keys[t["from"]], REL_TYPES[typ]["reciprocal"], w)
    for key, ids in (mb.get("knowledge") or {}).items():
        who = [keys[key]] if key in keys else [a["id"] for a in spec["agents"] if key in (a.get("org"), a.get("department"))]
        for aid in who:
            k = entry[aid].setdefault("knowledge", [])
            k.extend(c for c in ids if c not in k)
    spec["scenario"]["people"] = dict(keys)
    return apply_staffing(spec, staffing_seed)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m simulator.scenario.builders.multi_world")
    ap.add_argument("brief", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tie", action="append", default=[], metavar="ID=W", help="override a core tie's weight")
    add_staffing_args(ap)
    a = ap.parse_args(argv)
    tw = {k: float(v) for k, v in (x.split("=", 1) for x in a.tie)}
    sseed = staffing_seed(a)
    spec = build_multi(load_brief(a.brief), a.seed, tw, staffing_seed=sseed)
    from simulator.scenario.validator import validate
    errs = validate(spec)
    if errs:
        raise SystemExit("\n".join(errs[:20]))
    flags = "".join(f" --tie {k}={v}" for k, v in tw.items())
    dump_spec(spec, a.out, f"# Generated by python -m simulator.scenario.builders.multi_world {a.brief} --seed {a.seed}{flags}"
                           f"{staffing_flags(a)}\n" + staffing_note(sseed))
    print(json.dumps({"tracked": len(spec["agents"]), "people": spec["scenario"]["people"],
                      "orgs": len(spec["organizations"]), "groups": {g["id"]: len(g["members"]) for g in spec["groups"]},
                      "bytes": a.out.stat().st_size}))


if __name__ == "__main__":
    main()
