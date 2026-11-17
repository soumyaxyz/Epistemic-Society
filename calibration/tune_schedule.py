"""Simulated-moments check of the per-person schedule population (D_G-train only).

Runs meridian_2001 (calibrated, archetypes sampled) on several seeds with a
given `schedule_population`, then compares the tracked agents' sends with
Enron custodians' sends in D_G-train on the statistics the population sets:
the 7x24 send rhythm (Jensen-Shannon divergence), weekend share, off-hours
share, and the per-person distribution of daily first and last send.

Run: python -m calibration.tune_schedule --pop '{"start_mean": 8.0, ...}' --seeds 0 1 2 3 --out /tmp/x
     python -m calibration.tune_schedule --pop none ...    (authored fixed schedules)
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from simulator.evaluation import structural as S

SCENARIO = Path("simulator/scenario/scenarios/meridian_2001_staffed.yaml")


def run_one(args: tuple) -> str:
    seed, pop, out, profile = args
    from simulator.tracking.corpus import write_corpus
    from simulator.scenario.loader import build, load_spec
    spec = load_spec(SCENARIO)
    c = {**(spec.get("calibration") or {}), "profile": profile, "archetypes": "sampled"}
    if pop is not None:
        c["schedule_population"] = pop
    spec["calibration"] = c
    res = build(spec, seed=seed)
    res.sim.run(until=res.end, plan_from=0.0)
    d = Path(out) / f"seed{seed}"
    write_corpus(res, d, include_warmup=False, strip=True)
    return str(d)


def person_days(t: S.Table, sim: bool) -> dict:
    """Per sender: daily first/last send (weekdays with >= 2 sends) and active weekday/weekend days."""
    days = defaultdict(list)
    wd = {}
    for r in t.rows:
        if not r["custodian"]:
            continue
        frac = (r["t"] % 3600) / 3600.0
        h = r["hour"] + frac
        d = (r.get("run", ""), int((r["t"] - r["hour"] * 3600) // 86400))
        days[(r["sender"], d)].append(h)
        wd[(r["sender"], d)] = r["weekday"]
    per = defaultdict(lambda: {"first": [], "last": []})
    for (s, d), hs in days.items():
        if wd[(s, d)] < 5 and len(hs) >= 2:
            per[s]["first"].append(min(hs))
            per[s]["last"].append(max(hs))
    rows = [{"mu_f": float(np.median(p["first"])), "sd_f": float(np.std(p["first"])),
             "mu_l": float(np.median(p["last"])), "sd_l": float(np.std(p["last"]))}
            for p in per.values() if len(p["first"]) >= 5]
    return {k: [r[k] for r in rows] for k in ("mu_f", "sd_f", "mu_l", "sd_l")}


def stats(t: S.Table, sim: bool) -> dict:
    sent = [r for r in t.rows if r["custodian"]]
    h = np.zeros(168)
    for r in sent:
        h[r["weekday"] * 24 + r["hour"]] += 1
    pd = person_days(t, sim)
    return {"rhythm": h / max(h.sum(), 1), "weekend_share": float(h[120:].sum() / max(h.sum(), 1)),
            "offhours_share": float(np.mean([S._offhours(r) for r in sent])) if sent else None,
            "persons": pd}


def compare(real: dict, sim: dict) -> dict:
    out = {"rhythm_js": round(S._js(real["rhythm"], sim["rhythm"]), 4),
           "weekend_share": [round(real["weekend_share"], 4), round(sim["weekend_share"], 4)],
           "offhours_share": [round(real["offhours_share"], 4), round(sim["offhours_share"], 4)]}
    for k in ("mu_f", "sd_f", "mu_l", "sd_l"):
        a, b = real["persons"][k], sim["persons"][k]
        out[k] = {"real_q50": round(float(np.median(a)), 2), "sim_q50": round(float(np.median(b)), 2) if b else None,
                  "real_iqr": [round(float(x), 2) for x in np.quantile(a, [.25, .75])],
                  "sim_iqr": [round(float(x), 2) for x in np.quantile(b, [.25, .75])] if b else None,
                  "ks": round(S._ks(a, b), 3) if b else None, "n_sim": len(b)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", required=True, help="JSON schedule_population, or 'none' for the authored schedules")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--profile", default="enron_v1")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    pop = None if a.pop == "none" else json.loads(a.pop)
    a.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as ex:
        dirs = list(ex.map(run_one, [(s, pop, str(a.out), a.profile) for s in a.seeds]))
    sim = S.concat([S.load_sim(d, observe="tracked") for d in dirs])
    real = S.load_real("enron", "G-train")
    res = {"pop": pop, "seeds": a.seeds, "split": "G-train", **compare(stats(real, False), stats(sim, True))}
    (a.out / "tune.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
