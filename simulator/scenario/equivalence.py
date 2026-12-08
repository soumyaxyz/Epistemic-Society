"""Structural equivalence of two built worlds (scenario specs): the static half of the builder's equivalence test.

  python -m simulator.scenario.equivalence ORIGINAL.yaml REBUILT.yaml [--json] [--severity-tol 0.1]

The rebuilt world comes from the scenario builder started at the original's core idea and answered by an oracle
(answers taken from the original world). Agent ids are drawn names and differ between builds, so people are
matched by their author key (scenario.people) and everyone else by a signature (org, department, role). Each
metric reports `match` (true/false) and, when false, the differences. N and M are reported, not judged here:
their rule (inside the rebuilt world's 5-95% band over build seeds) needs several builds (see `band`).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import yaml

from simulator.scenario import org_archetypes as OA
from simulator.scenario.builders.org_world import population_report
from simulator.scenario.schema import all_agent_entries


def load(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text())


class World:
    """Build-independent views of one spec."""

    def __init__(self, spec: dict) -> None:
        self.spec = spec
        self.agents = {a["id"]: a for a, _ in all_agent_entries(spec)}
        self.key_of = {v: k for k, v in ((spec.get("scenario") or {}).get("people") or {}).items()}
        self.modeled = [o for o in spec["organizations"] if o.get("departments")]
        self.outside = [o for o in spec["organizations"] if not o.get("departments")]
        self.kind_of = {o["id"]: o.get("kind") or "?" for o in self.outside}

    @staticmethod
    def dept(org: str | None, d: str | None) -> str | None:
        """Department id without the builder's organization prefix (ids are build-internal; titles are the content)."""
        return d[len(org) + 1:] if org and d and d.startswith(org + "_") else d

    def label(self, aid: str | None) -> str | None:
        """Author key for a named person, else (org/department/role)."""
        if aid is None:
            return None
        if aid in self.key_of:
            return self.key_of[aid]
        a = self.agents.get(aid)
        if a is None:
            return f"?{aid}"
        if a.get("org") in self.kind_of:  # an outside organization's person: the organization is drawn, its kind is not
            return f"{self.kind_of[a['org']]}/{a.get('role')}"
        return f"{a.get('org')}/{self.dept(a.get('org'), a.get('department'))}/{a.get('position') or a.get('role')}"

    def tracked(self) -> list[dict]:
        return [a for a in self.spec["agents"] if a.get("tracked")]


def _diff_sets(a, b) -> dict:
    a, b = Counter(a), Counter(b)
    return {k: v for k, v in {"only_original": sorted((a - b).elements(), key=str),
                              "only_rebuilt": sorted((b - a).elements(), key=str)}.items() if v}


def _metric(name: str, orig, rebuilt, **extra) -> dict:
    d = _diff_sets(orig, rebuilt)
    return {"metric": name, "match": not d, **({"diff": d} if d else {}), **extra}


def organizations(o: World, r: World) -> list[dict]:
    sig = lambda w: [(x["id"], x.get("kind"), OA.archetype_of(x)) for x in w.modeled]  # noqa: E731
    out_sig = lambda w: [x.get("kind") or "?" for x in w.outside]  # noqa: E731
    return [_metric("organizations (id, kind, archetype)", sig(o), sig(r)),
            _metric("outside kinds (set)", set(out_sig(o)), set(out_sig(r)),
                    counts={"original": dict(Counter(out_sig(o))), "rebuilt": dict(Counter(out_sig(r)))})]


def departments(o: World, r: World) -> list[dict]:
    def sig(w):
        st = (w.spec.get("staffing") or {}).get("organizations") or {}
        return [(x["id"], w.dept(x["id"], d), (st.get(x["id"]) or {}).get(d, {}).get("type"))
                for x in w.modeled for d in x["departments"]]
    return [_metric("departments (org, id, type)", sig(o), sig(r))]


def k_counts(o: World, r: World) -> list[dict]:
    by_org = lambda w: [a.get("org") for a in w.tracked()]  # noqa: E731
    by_dept = lambda w: [(a.get("org"), w.dept(a.get("org"), a.get("department"))) for a in w.tracked()]  # noqa: E731
    return [_metric("K per org", by_org(o), by_org(r)), _metric("K per department", by_dept(o), by_dept(r))]


def population(o: World, r: World) -> list[dict]:
    po, pr = population_report(o.spec), population_report(r.spec)
    keep = ("K", "N", "M", "N/K", "M/K")
    return [{"metric": "N, M (reported; judged with --band)", "match": None,
             "original": {k: po[k] for k in keep}, "rebuilt": {k: pr[k] for k in keep}}]


def positions(o: World, r: World) -> list[dict]:
    """Total-variation distance of the staffing composition per department."""
    def comp(w):
        out = {}
        for oid, depts in ((w.spec.get("staffing") or {}).get("organizations") or {}).items():
            for d, v in (depts or {}).items():
                pos = v.get("positions") or {}
                n = sum(pos.values()) or 1
                out[(oid, w.dept(oid, d))] = {p: c / n for p, c in pos.items()}
        return out
    co, cr = comp(o), comp(r)
    tv = {}
    for k in sorted(set(co) | set(cr), key=str):
        a, b = co.get(k, {}), cr.get(k, {})
        tv["/".join(k)] = round(0.5 * sum(abs(a.get(p, 0) - b.get(p, 0)) for p in set(a) | set(b)), 3)
    return [{"metric": "positions (TV distance per department; judged against staffing seeds)", "match": None, "tv": tv}]


def named_people(o: World, r: World) -> list[dict]:
    def sig(w):
        out = []
        for key, aid in ((w.spec.get("scenario") or {}).get("people") or {}).items():
            a = w.agents.get(aid, {})
            t = a.get("traits") or {}
            dflt = ((w.spec.get("defaults") or {}).get("traits") or {}).get("disclosure", 1.0)
            out.append((key, a.get("org"), w.dept(a.get("org"), a.get("department")), a.get("role"),
                        t.get("initiation_rate"), t.get("disclosure", dflt), w.label(a.get("manager"))))
        return out
    return [_metric("named people (key, org, dept, role, initiation_rate, disclosure, manager)", sig(o), sig(r))]


def core_ties(o: World, r: World) -> list[dict]:
    def sig(w):
        out = set()
        for aid, key in w.key_of.items():
            for rel in w.agents.get(aid, {}).get("relationships") or []:
                if rel["to"] in w.key_of:
                    out.add((key, w.key_of[rel["to"]], rel.get("type"), round(float(rel.get("weight", 0)), 2)))
        return out
    return [_metric("core ties (from, to, type, weight)", sig(o), sig(r))]


def claims(o: World, r: World) -> list[dict]:
    def sig(w):
        # named holders by key; everyone else by organization and department (department and lead knowledge reach
        # people whose positions are staffing draws)
        holders: dict[str, set] = {}
        for aid, a in w.agents.items():
            for c in a.get("knowledge") or []:
                h = w.key_of.get(aid) or f"{a.get('org')}/{w.dept(a.get('org'), a.get('department'))}"
                holders.setdefault(c, set()).add(h)
        return [(c["id"], float(c.get("salience", 1.0)), bool(c.get("protected")), c.get("category"),
                 tuple(sorted(holders.get(c["id"], set())))) for c in w.spec.get("claims") or []]
    return [_metric("claims (id, salience, protected, category, holders)", sig(o), sig(r))]


def events(o: World, r: World, tol: float) -> list[dict]:
    def sig(w):
        return {e["id"]: (e["at"], e.get("scope"), tuple(e.get("places") or ()), tuple(e.get("orgs") or ()),
                          tuple(sorted(w.label(x[8:-1]) if str(x).startswith("@person(") else w.label(x)
                                       for x in e.get("affected") or [])), e.get("category"))
                for e in w.spec.get("timeline") or []}
    so, sr = sig(o), sig(r)
    sev = lambda w: {e["id"]: float(e.get("severity", 0)) for e in w.spec.get("timeline") or []}  # noqa: E731
    vo, vr = sev(o), sev(r)
    bad_sev = {k: (vo[k], vr[k]) for k in set(vo) & set(vr) if abs(vo[k] - vr[k]) > tol}
    unsourced = [e["id"] for e in r.spec.get("timeline") or [] if e.get("lookup") and not e.get("source")]
    m = _metric("events (id, at, scope, places, orgs, affected, category)",
                [(k, *v) for k, v in so.items()], [(k, *v) for k, v in sr.items()])
    m["severity_out_of_tolerance"] = bad_sev
    m["lookup_events_without_source"] = unsourced
    m["match"] = m["match"] and not bad_sev and not unsourced
    return [m]


def scripted(o: World, r: World) -> list[dict]:
    def sig(w):
        return [(s["at"], w.label(s["from"]), tuple(sorted(map(w.label, s.get("to") or []))),
                 tuple(sorted(map(w.label, s.get("cc") or []))), s.get("speech_act"),
                 json.dumps(s.get("task"), sort_keys=True)) for s in w.spec.get("scripted") or []]
    return [_metric("scripted acts (at, from, to, cc, act, task)", sig(o), sig(r))]


def conditions(o: World, r: World) -> list[dict]:
    def sig(w):
        return [(Path(f["path"]).name, s, tuple(t)) for f in w.spec.get("timeline_files") or []
                for s, t in sorted((f.get("topics") or {}).items())]
    taxo = set((r.spec.get("taxonomy") or {}).get("topics") or {})
    off = sorted({t for _, _, ts in sig(r) for t in ts if t not in taxo})
    m = _metric("conditions (file, series, topics)", sig(o), sig(r))
    m["series_topics_outside_taxonomy"] = off
    m["match"] = m["match"] and not off
    return [m]


def calendars(o: World, r: World) -> list[dict]:
    cal = lambda w: [(k, str(d)) for k, ds in sorted((w.spec.get("calendars") or {}).items()) for d in ds]  # noqa: E731
    hol = lambda w: [str(d) for d in (w.spec["setting"].get("holidays") or [])]  # noqa: E731
    return [_metric("calendars", cal(o), cal(r)), _metric("holidays", hol(o), hol(r))]


def process_record(spec: dict, behavior: str = "v14") -> dict:
    """Installed institutional processes of a trial build (institutions/engine.py process_record), at the given
    engine behavior: per organization its archetype, instance count and position counts."""
    import copy

    from simulator.engine import life as L
    from simulator.scenario.loader import build
    spec = copy.deepcopy(spec)
    spec["generation"] = {**(spec.get("generation") or {}), "behavior": sorted(getattr(L, f"BEHAVIOR_{behavior.upper()}"))}
    res = build(spec, seed=0)
    return (getattr(res, "processes", None) or {}).get("organizations") or {}


def processes(o: World, r: World, noise: "World | None" = None) -> list[dict]:
    """Modeled organizations only (outside organizations are drawn). The archetype decides which processes are
    configured and is judged; instance counts follow the cast and staffing and are reported next to the original's
    spread over two seeds."""
    mod = lambda w, rec: {k: v for k, v in rec.items() if k in {x["id"] for x in w.modeled}}  # noqa: E731
    ro, rr = mod(o, process_record(o.spec)), mod(r, process_record(r.spec))
    rn = mod(noise, process_record(noise.spec)) if noise is not None else {}
    judged = _metric("processes: archetype per modeled org", [(k, v["archetype"]) for k, v in ro.items()],
                     [(k, v["archetype"]) for k, v in rr.items()])
    info = {"metric": "process instances per modeled org (reported)", "match": None,
            "instances": {k: {"original": ro[k]["instances"], **({"original_seed1": rn[k]["instances"]} if k in rn else {}),
                              "rebuilt": (rr.get(k) or {}).get("instances")} for k in ro}}
    return [judged, info]


def band(orig: dict, rebuilt_seeds: list[dict], lo: float = 0, hi: float = 100) -> dict:
    """The N, M rule: the original's N/K and M/K inside the lo-hi percentile band of the rebuilt world over build
    seeds. Default: the range (min-max). A 5-95% band over 10 seeds excludes the two extreme seeds and rejects a
    world compared with itself (Gulfstar: its seed-0 build is the lowest M/K of its ten seeds)."""
    import numpy as np
    po = population_report(orig)
    out = {"metric": f"N/K, M/K inside the rebuilt {lo:g}-{hi:g}% range over {len(rebuilt_seeds)} seeds", "match": True}
    for k in ("N/K", "M/K"):
        xs = [population_report(x)[k] for x in rebuilt_seeds]
        a, b = float(np.percentile(xs, lo)), float(np.percentile(xs, hi))
        out[k] = {"original": po[k], "band": [round(a, 2), round(b, 2)], "rebuilt_seeds": sorted(xs)}
        out["match"] = out["match"] and a <= po[k] <= b
    return out


def setting(o: World, r: World) -> list[dict]:
    keys = ("place", "timezone", "start", "days", "warmup_days")
    sig = lambda w: [(k, str(w.spec["setting"].get(k))) for k in keys]  # noqa: E731
    ci = (r.spec.get("scenario") or {}).get("core_idea")
    return [_metric("setting (place, timezone, start, days, warmup)", sig(o), sig(r)),
            {"metric": "core idea stored verbatim (rebuilt)", "match": bool(ci), "core_idea": ci}]


def _rows(o: "World", r: "World", severity_tol: float) -> list[dict]:
    return [*setting(o, r), *organizations(o, r), *departments(o, r), *k_counts(o, r), *population(o, r),
            *positions(o, r), *named_people(o, r), *core_ties(o, r), *claims(o, r), *events(o, r, severity_tol),
            *scripted(o, r), *conditions(o, r), *calendars(o, r)]


def _key(x) -> str:
    return json.dumps(x, default=str)


# how a difference is recognized as seed noise: for ties, the pair and type (the weight of a reporting-line tie is
# drawn); everything else as a whole
NOISE_KEY = {"core ties (from, to, type, weight)": lambda v: list(v)[:3]}


def compare(orig: dict, rebuilt: dict, severity_tol: float = 0.1, noise: dict | None = None,
            with_processes: bool = False, band_specs: list[dict] | None = None) -> dict:
    """noise: the original built with another seed. Differences the two original seeds already show are
    seed-dependent draws (tie weights of reporting lines, drawn outside organizations); they are removed from the
    rebuilt world's differences and listed under `seed_noise`."""
    o, r = World(orig), World(rebuilt)
    rows = _rows(o, r, severity_tol)
    if with_processes:
        rows += processes(o, r, World(noise) if noise is not None else None)
    if band_specs:
        rows.append(band(orig, band_specs))
    if noise is not None:
        nrows = {x["metric"]: x for x in _rows(o, World(noise), severity_tol)}
        for x in rows:
            nd = (nrows.get(x["metric"]) or {}).get("diff") or {}
            if not x.get("diff") or not nd:
                continue
            nk = NOISE_KEY.get(x["metric"], lambda v: v)
            # a seed-dependent item may move to either side (a drawn weight differs in both directions)
            drop = {_key(nk(v)) for side in ("only_original", "only_rebuilt") for v in nd.get(side, [])}
            kept, removed = {}, {}
            for side, vals in x["diff"].items():
                for v in vals:
                    (removed if _key(nk(v)) in drop else kept).setdefault(side, []).append(v)
            x["diff"] = kept
            if removed:
                x["seed_noise"] = removed
            if not kept:
                del x["diff"]
                if x["match"] is False and not any(x.get(k) for k in ("severity_out_of_tolerance",
                                                                       "lookup_events_without_source",
                                                                       "series_topics_outside_taxonomy")):
                    x["match"] = True
    judged = [x for x in rows if x["match"] is not None]
    return {"metrics": rows, "matched": sum(x["match"] for x in judged), "judged": len(judged),
            "processes": "compared (trial build, behavior v14)" if with_processes else "not compared (--processes)"}


def report(res: dict) -> str:
    lines = [f"matched {res['matched']} of {res['judged']} judged metrics"]
    for x in res["metrics"]:
        mark = {True: "ok  ", False: "DIFF", None: "info"}[x["match"]]
        lines.append(f"[{mark}] {x['metric']}" + (" (seed noise removed)" if x.get("seed_noise") else ""))
        if x["match"] is False:
            for k in ("diff", "severity_out_of_tolerance", "lookup_events_without_source", "series_topics_outside_taxonomy",
                      "N/K", "M/K"):
                if x.get(k):
                    lines.append(f"       {k}: {json.dumps(x[k], default=str)[:600]}")
        elif x["match"] is None:
            lines.append("       " + json.dumps({k: v for k, v in x.items() if k not in ("metric", "match")}, default=str)[:600])
    lines.append(f"processes: {res['processes']}")
    return "\n".join(lines)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m simulator.scenario.equivalence")
    ap.add_argument("original", type=Path)
    ap.add_argument("rebuilt", type=Path)
    ap.add_argument("--noise", type=Path, default=None, help="the original built with another seed (seed noise)")
    ap.add_argument("--processes", action="store_true", help="compare installed processes (trial builds, slower)")
    ap.add_argument("--band", type=Path, nargs="*", default=None, help="rebuilt world at several build seeds (N, M rule)")
    ap.add_argument("--severity-tol", type=float, default=0.1)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    res = compare(load(a.original), load(a.rebuilt), a.severity_tol, load(a.noise) if a.noise else None,
                  a.processes, [load(x) for x in a.band] if a.band else None)
    print(json.dumps(res, indent=1, default=str) if a.json else report(res))
    sys.exit(0 if res["matched"] == res["judged"] else 1)


if __name__ == "__main__":
    main()
