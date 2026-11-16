"""Staffing: every member of a modeled organization holds a position (engine v11, docs/process_spec.md 1).

The world builder (simulator/scenario/builders/org_world.py) casts the people each tracked person's work needs.
Their "role" is a relation ("close colleague", "staff member dealt with occasionally"), not a job. Staffing
gives every member of a modeled organization a position, applying the same procedure to every institution:

  department type   the first configured rule that matches the department's title (configs/<arch>.yaml)
  named people      tracked people, department heads, executives and every other member with a job title
                    keep their title and get the position its title rules give
  relational cast   positions by quota, so that the department's composition (named people included) matches
                    the configured staffing shares as closely as the counts allow (largest remainder, seeded);
                    each gets a title of that position; the relation stays in `cast_role`
  reporting line    a member whose position has a configured supervisor position in the same department reports
                    to one such person (seeded); otherwise their manager is unchanged

Department sizes are the builder's (org_archetypes.STRUCTURE, E3). Staffing changes who people are, not how many.
The result is written on each entry (`position`, `role`, `manager`) and summarized under spec["staffing"].

Run: python -m simulator.institutions.staffing IN.yaml --out OUT.yaml [--seed 0]
"""

from __future__ import annotations

import argparse
import random
import re
from pathlib import Path

import yaml

from simulator.institutions import engine as E

RELATIONAL = re.compile(r"^(close colleague|staff member dealt with occasionally)\b")


def department_type(title: str, rules: list[dict]) -> str | None:
    t = (title or "").lower()
    for r in rules:
        if re.search(r["title"], t):
            return r["type"]
    return None


def quota(shares: dict[str, float], n_total: int, have: dict[str, int], n_free: int) -> list[str]:
    """Positions for n_free people so the department (with `have` already placed) approaches the shares."""
    tot = sum(shares.values()) or 1.0
    target = {p: n_total * w / tot for p, w in shares.items()}
    need = {p: max(target[p] - have.get(p, 0), 0.0) for p in shares}
    s = sum(need.values())
    if s <= 0:
        need, s = dict(target), sum(target.values())
    want = {p: n_free * v / s for p, v in need.items()}
    out = {p: int(v) for p, v in want.items()}
    rest = sorted(shares, key=lambda p: (-(want[p] - out[p]), p))
    for p in rest[: n_free - sum(out.values())]:
        out[p] += 1
    return [p for p in sorted(out) for _ in range(out[p])]


def staff(spec: dict, seed: int = 0) -> dict:
    from simulator.scenario import org_archetypes as OA
    from simulator.scenario.schema import all_agent_entries
    orgs = {o["id"]: o for o in spec.get("organizations", []) or []}
    entries = [a for a, g in all_agent_entries(spec)
               if (g or {}).get("kind") not in ("list", "automated") and a.get("kind") not in ("list", "automated")]
    summary: dict = {}
    for oid, o in orgs.items():
        cfg = E.load_config(OA.archetype_of(o))
        if not cfg or not cfg.get("staffing"):
            continue
        titles = {d["id"]: (d.get("title") or d.get("name") or d["id"]) for d in o.get("departments", []) or []
                  if isinstance(d, dict)}
        by_dept: dict[str, list[dict]] = {}
        for a in entries:
            if a.get("org") == oid and a.get("department"):
                by_dept.setdefault(a["department"], []).append(a)
        rules = cfg.get("positions") or []
        org_sum = {}
        for d, people in sorted(by_dept.items()):
            dtype = department_type(titles.get(d, d.replace("_", " ")), cfg.get("department_types") or [])
            shares = (cfg["staffing"] or {}).get(dtype or "", {})
            rng = random.Random(f"{seed}:staffing:{oid}:{d}")
            named = [a for a in people if not RELATIONAL.match((a.get("role") or "").lower())]
            free = sorted((a for a in people if RELATIONAL.match((a.get("role") or "").lower())), key=lambda a: a["id"])
            have: dict[str, int] = {}
            for a in named:
                a["position"] = E.position_of(a.get("role"), rules)
                have[a["position"]] = have.get(a["position"], 0) + 1
            if shares and free:
                pos = quota(shares, len(people), have, len(free))
                rng.shuffle(pos)
                for a, p in zip(free, pos):
                    a["position"] = p
                    choices = (cfg.get("titles") or {}).get(p) or [p.replace("_", " ")]
                    a.setdefault("cast_role", a.get("role"))
                    a["role"] = rng.choice(choices)
            else:
                for a in free:
                    a["position"] = "unassigned"
            for a in sorted(people, key=lambda x: x["id"]):
                sup = (cfg.get("reports_to") or {}).get(a.get("position"))
                if a.get("tracked") or not sup:
                    continue
                cands = sorted(x["id"] for x in people if x.get("position") in sup and x["id"] != a["id"])
                if cands:
                    a["manager"] = rng.choice(cands)
            comp: dict[str, int] = {}
            for a in people:
                comp[a["position"]] = comp.get(a["position"], 0) + 1
            org_sum[d] = {"type": dtype, "size": len(people), "positions": dict(sorted(comp.items()))}
        summary[oid] = org_sum
    spec["staffing"] = {"seed": seed, "organizations": summary}
    return spec


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m simulator.institutions.staffing")
    ap.add_argument("spec")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    spec = yaml.safe_load(Path(a.spec).read_text(encoding="utf-8"))
    staff(spec, a.seed)
    from simulator.scenario.builders.org_world import dump_spec
    dump_spec(spec, Path(a.out), f"# Staffed by python -m simulator.institutions.staffing {a.spec} --seed {a.seed}\n")
    tot = {}
    for org in spec["staffing"]["organizations"].values():
        for d in org.values():
            for p, n in d["positions"].items():
                tot[p] = tot.get(p, 0) + n
    print({"out": a.out, "positions": dict(sorted(tot.items()))})


if __name__ == "__main__":
    main()
