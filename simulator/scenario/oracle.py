"""Oracle replay: the scenario builder's deterministic steps fed with answers taken from an existing world.

  python -m simulator.scenario.oracle BRIEF.json --core-idea "..." --out REBUILT.yaml [--staffing-seed 0]

The oracle stands in for a perfect author and a perfect interpreter: it reads the settings the interview would
produce (SETTINGS_SCHEMA) off the existing brief, and each organization's draft is the existing member brief, so
no LLM runs. What the rebuilt world then lacks is what the builder itself cannot express: a slot it has no
question for, a word scale coarser than the value, or a fix-up that overwrites the draft. `losses` lists each
value the settings could not carry. The rebuilt spec goes to simulator.scenario.equivalence against the original.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
from pathlib import Path

from simulator.scenario import org_archetypes as OA
from simulator.scenario import scenario_builder as SB
from simulator.scenario.builders.org_world import dump_spec

KIND = {"university": "university", "hospital": "hospital", "energy_trading": "energy-trading firm"}
PERSON = re.compile(r"@person\(([^)]+)\)")


def nearest(levels: dict, x: float) -> str:
    return min(levels, key=lambda w: abs(float(levels[w]) - float(x)))


def members_of(brief: dict) -> list[dict]:
    """A multi-organization brief's members; a single-organization brief is its own one member."""
    return copy.deepcopy(brief["members"]) if brief.get("members") else [copy.deepcopy(brief)]


def _key(x: str) -> str:
    m = PERSON.fullmatch(x or "")
    return m.group(1) if m else x


def _words(levels: dict, values: dict, what: str, losses: list[str]) -> dict:
    out = {}
    for c, v in (values or {}).items():
        w = nearest(levels, v)
        if levels[w] != v:
            losses.append(f"{what} {c} {v} -> '{w}' ({levels[w]})")
        out[c] = w
    return out


def oracle_settings(brief: dict) -> tuple[dict, list[str]]:
    losses: list[str] = []
    st = brief["setting"]
    members = members_of(brief)
    single = not brief.get("members")
    s = {"setting": {k: st[k] for k in ("place", "timezone", "start", "days")},
         "topics": [t for t in brief.get("topics") or [] if t not in ("family", "personal", "social")],
         "organizations": [], "people": [], "ties": [], "facts": [], "events": [], "scripted": [], "outside_ties": []}
    for k in ("holidays", "collection_lag_days"):
        if st.get(k) is not None:
            s["setting"][k] = st[k]
    if brief.get("calendars"):
        s["setting"]["calendars"] = copy.deepcopy(brief["calendars"])
    if brief.get("timeline_files"):
        s["conditions"] = copy.deepcopy(brief["timeline_files"])
    s["fact_sharing"] = dict((brief.get("defaults") or {}).get("traits") or {})
    for k in st:
        if k not in ("place", "timezone", "start", "days", "warmup_days", "personal_domain", "domain", "chat", "holidays",
                     "collection_lag_days"):
            losses.append(f"setting.{k} = {st[k]!r}: no slot")
    title_of: dict[str, tuple[str, str]] = {}  # department id -> (org id, title)
    for m in members:
        org = m["org"]
        arch = OA.archetype_of({**org, "name": org.get("name") or m.get("name")})
        depts = m.get("departments") or {}
        sc = m.get("scale") or {}
        o = {"id": org["id"], "name": org.get("name") or m["name"], "kind": KIND.get(arch, arch), "n_tracked": int(sc["k"]),
             "departments": [v["title"] for v in depts.values()], "insularity": "medium", "outward": "medium",
             "outside": list((m.get("external_kinds") or {}).keys()), "network_spread": "medium",
             "disclosure": nearest(SB.LEVELS["disclosure"], sc.get("disclosure_mean", 1.0)),
             "disclosure_spread": "medium"}
        if org.get("exposure"):
            o["exposure"] = _words(SB.LEVELS["exposure"], org["exposure"], f"org {org['id']} exposure", losses)
        s["organizations"].append(o)
        title_of |= {d: (org["id"], v["title"]) for d, v in depts.items()}
        for key, pv in (m.get("people") or {}).items():
            soc = float(pv.get("sociability", 1.0))
            dis = float((pv.get("traits") or {}).get("disclosure", 1.0))
            net, dw = nearest(SB.LEVELS["network"], soc), nearest(SB.LEVELS["disclosure"], dis)
            for extra in set(pv) - {"department", "role", "sociability", "traits", "manager", "concerns"}:
                losses.append(f"person {key}: {extra} = {json.dumps(pv[extra])[:80]}: no slot")
            for extra in set(pv.get("traits") or {}) - {"disclosure"}:
                losses.append(f"person {key}: traits.{extra}: no slot")
            s["people"].append({"key": key, "org": org["id"], "department": depts.get(pv.get("department"), {}).get("title", pv.get("department")),
                                "role": pv.get("role") or "", "network": net, "disclosure": dw,
                                "network_value": soc if SB.LEVELS["network"][net] != soc else None,
                                "disclosure_value": dis if SB.LEVELS["disclosure"][dw] != dis else None,
                                **({"concerns": dict(pv["concerns"])} if pv.get("concerns") else {}),
                                "reports_to": _key(pv["manager"]) if PERSON.fullmatch(pv.get("manager") or "") else None})
            if pv.get("manager") and not PERSON.fullmatch(pv["manager"]):
                losses.append(f"person {key}: manager {pv['manager']}: only a named person")
    for t in brief.get("ties") or []:
        w = nearest(SB.LEVELS["strength"], t["weight"])
        s["ties"].append({"from": t["from"], "to": t["to"], "strength": w, "type": t.get("type"),
                          "weight": t["weight"] if SB.LEVELS["strength"][w] != t["weight"] else None})
        if not t.get("both", True):
            losses.append(f"tie {t['from']}-{t['to']}: one-directional: no slot")
    keys = {p["key"] for p in s["people"]}
    org_ids = {o["id"] for o in s["organizations"]}

    holders: dict[str, list[str]] = {}
    leads: dict[str, list[str]] = {}
    claims = [(c, None) for c in brief.get("claims") or []] if not single else []
    know = [(brief.get("knowledge") or {}, None)]
    for m in members:
        oid = m["org"]["id"]
        claims += [(c, oid) for c in m.get("claims") or []]
        if not single:
            know.append((m.get("knowledge") or {}, oid))
        for c in m.get("lead_knowledge") or []:
            leads.setdefault(c, []).append(oid)
    for kn, _ in know:
        for h, cids in kn.items():
            if h in keys or h in org_ids:
                ref = h
            elif h in title_of:
                ref = f"{title_of[h][0]}/{title_of[h][1]}"
            else:
                losses.append(f"knowledge held by {h!r}: unknown holder")
                continue
            for c in cids:
                holders.setdefault(c, []).append(ref)
    for c, _ in claims:
        sal = c.get("salience")
        if sal is None:
            sal = 1.0  # the engine default (loader.py: sim.salience, default 1) = the builder's 'low'
        if SB.LEVELS["salience"][nearest(SB.LEVELS["salience"], sal)] != sal:
            losses.append(f"claim {c['id']}: salience {sal} not on the word scale")
        s["facts"].append({"id": c["id"], "content": c["content"], "topics": c.get("topics") or [],
                           "salience": nearest(SB.LEVELS["salience"], sal) if sal is not None else "high",
                           "category": c.get("category") or "routine", "protected": bool(c.get("protected")),
                           "known_by": holders.get(c["id"], []), "leads_of": leads.get(c["id"], [])})

    events = [(e, None) for e in brief.get("timeline") or []] if not single else []
    for m in members:
        events += [(e, m["org"]["id"]) for e in m.get("timeline") or []]
    for e, owner in events:
        ev = {"id": e["id"], "at": e["at"], "scope": e.get("scope", "nation"),
              "content": (e.get("claims") or [{}])[0].get("content", ""), "claim_id": (e.get("claims") or [{}])[0].get("id"),
              "topics": e.get("topics") or [], "category": e.get("category") or "routine", "severity": e.get("severity", 0.4)}
        if owner and not single:
            ev["org"] = owner
        if e.get("scope") == "org":
            ev["orgs"] = list(e.get("orgs") or [])
            ev["org"] = ev["orgs"][0] if ev["orgs"] else owner
        if e.get("teams"):
            ev["teams"] = list(e["teams"])
        if e.get("scope") == "personal":
            ev["people"] = [_key(x) for x in e.get("affected") or [] if PERSON.fullmatch(str(x))]
        if e.get("places"):
            ev["places"] = list(e["places"])
        if e.get("exposure"):
            ev["exposure"] = _words(SB.LEVELS["exposure"], e["exposure"], f"event {e['id']} exposure", losses)
        if e.get("promote"):
            ev["promote"] = [_key(x) for x in ([e["promote"]] if isinstance(e["promote"], str) else e["promote"])]
        for extra in set(e) - {"id", "at", "scope", "category", "severity", "topics", "claims", "orgs", "teams", "affected",
                               "places", "channel", "exposure", "promote"}:
            losses.append(f"event {e['id']}: {extra}: no slot")
        if len(e.get("claims") or []) > 1:
            losses.append(f"event {e['id']}: {len(e['claims'])} claims: one per event")
        s["events"].append(ev)

    acts = [(x, None) for x in brief.get("scripted") or []] if not single else []
    for m in members:
        acts += [(x, m["org"]["id"]) for x in m.get("scripted") or []]
    for x, owner in acts:
        task = x.get("task") or {}
        s["scripted"].append({"at": x["at"], "org": owner, "from": _key(x["from"]), "to": [_key(y) for y in x.get("to") or []],
                              "cc": [_key(y) for y in x.get("cc") or []], "act": x.get("speech_act") or "request",
                              "noun": task.get("noun"), "due": task.get("due"), "effort": task.get("effort"),
                              "claims": list(x.get("claims") or []), "topics": list(x.get("topics") or []),
                              "category": x.get("category") or "routine"})
    for m in members:
        for t in m.get("extra_ties") or []:
            w = nearest(SB.LEVELS["strength"], t.get("weight", 0.5))
            s["outside_ties"].append({"org": m["org"]["id"], "from": _key(t["from"]), "to": _key(t["to"]),
                                      "type": t.get("type") or "colleague", "strength": w,
                                      "weight": t.get("weight") if SB.LEVELS["strength"][w] != t.get("weight") else None})
    for f in ("nouns", "lists", "list_posters"):
        if brief.get(f) and not single:
            losses.append(f"world {f}: no slot")

    def titled(x):  # the author names departments by title: @lead(credit) -> @lead(Credit)
        if isinstance(x, list):
            return [titled(y) for y in x]
        if isinstance(x, dict):
            return {k: titled(v) for k, v in x.items()}
        if isinstance(x, str):
            return re.sub(r"@(lead|tracked|head)\(([^,)]+)([,)])",
                          lambda m: f"@{m.group(1)}({title_of[m.group(2)][1] if m.group(2) in title_of else m.group(2)}{m.group(3)}", x)
        return x
    for f in ("events", "scripted", "outside_ties"):
        s[f] = titled(s[f])
    return s, losses


def replay(brief: dict, core_idea: str, staffing_seed: int | None = 0, seed: int = 0) -> tuple[dict, dict, list[str]]:
    """(composite brief, spec, losses)."""
    s, losses = oracle_settings(brief)
    s["core_idea"] = core_idea
    drafts = members_of(brief)
    members = []
    for o, d in zip(s["organizations"], drafts):
        people = [p for p in s["people"] if p["org"] == o["id"]]
        members.append(SB.fix_member(d, o, s, people))
    cb = SB.composite(core_idea, s, members)
    spec, errs = SB.try_compose(cb, staffing_seed, seed=seed)
    if spec is None:
        raise SystemExit("the replayed world does not validate:\n" + "\n".join(errs))
    return cb, spec, losses


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m simulator.scenario.oracle")
    ap.add_argument("brief", type=Path)
    ap.add_argument("--core-idea", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--staffing-seed", type=int, default=None, help="default: --seed")
    ap.add_argument("--seed", type=int, default=0, help="build seed (names, drawn casts)")
    a = ap.parse_args(argv)
    cb, spec, losses = replay(json.loads(a.brief.read_text()), a.core_idea,
                              a.seed if a.staffing_seed is None else a.staffing_seed, a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    dump_spec(spec, a.out, f"# Oracle replay of {a.brief} through the scenario builder's deterministic steps\n")
    a.out.with_suffix(".losses.json").write_text(json.dumps(losses, indent=1) + "\n")
    a.out.with_suffix(".brief.json").write_text(json.dumps(cb, indent=1) + "\n")
    print(json.dumps({"out": str(a.out), "losses": len(losses)}))
    for x in losses:
        print("  -", x)


if __name__ == "__main__":
    main()
