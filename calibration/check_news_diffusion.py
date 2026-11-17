"""News diffusion check against studies of how news of public events spreads (never Enron; D7, D9).

Injects one synthetic public event of a given severity into a built world on a weekday at 12:30 local
(the Kennedy assassination broke at 10:30 PST, 12:30 CST) and measures, over every human in the world:
the share aware after 1 h, 3 h, 24 h and 72 h, and the first source of those aware (news, word of mouth
(talk), email, other).

Anchor, extreme importance: Greenberg (1964), Public Opinion Quarterly 28(2):225-232, n = 419 adults in a
California city: 88% early knowers (within about an hour); among them half heard within 15 minutes and
more than 70% within 30; 50% of early and 68% of late knowers first heard from another person (about 52%
overall). Direction for lesser events: the interpersonal share falls with importance (news-diffusion
literature reviews); routine major news is learned mostly from the media (Deutschmann & Danielson 1960,
exact shares to verify from the full text).

Run: python -m calibration.check_news_diffusion --scenario simulator/scenario/scenarios/gulfstar_2026_staffed.yaml \
        --calibration enron_v2 --severity 1.0 0.5 [--set tell_p=0.6 habit_mean=0.5]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timedelta

from simulator.scenario.loader import build, load_spec


def run(scenario: str, calibration: str | None, severity: float, seed: int, overrides: dict) -> dict:
    spec = load_spec(scenario)
    if calibration:
        spec["calibration"] = {**(spec.get("calibration") or {}), "profile": calibration, "archetypes": "sampled"}
    spec.setdefault("setting", {})["news"] = {**(spec["setting"].get("news") or {}), **overrides}
    res = build(spec, seed=seed, days=12)
    sim = res.sim
    # the first Wednesday after the warm-up, 12:30 local
    start = sim.calendar.local(sim.warmup_end)
    d = start.date()
    while d.weekday() != 2:
        d += timedelta(days=1)
    t0 = sim.calendar.minutes(datetime(d.year, d.month, d.day, 12, 30))
    cid = "X-EVENT"
    sim.add_claim(cid, "A major public event has just been reported", t=t0, topics=(), category="crisis")
    sim.at(t0, lambda: sim.channels["news"].broadcast(sim, "x.news", [cid], severity=severity, scope="world"))
    sim.run(until=t0 + 72 * 60, plan_from=0.0)
    humans = [a for a, p in sim.profiles.items() if a not in sim.lists and sim.actor_types.get(a, "human") == "human"]
    first = {}
    for a in humans:
        r = sim.ledger.provenance(a, cid)
        if r is not None:
            first[a] = r
    n = len(humans)
    aware = {f"{h}h": round(sum(1 for r in first.values() if r.learned_at <= t0 + h * 60) / n, 3) for h in (1, 3, 24, 72)}
    src = Counter((r.channel or "direct") for r in first.values())
    tot = max(sum(src.values()), 1)
    return {"severity": severity, "humans": n, "aware": aware,
            "first_source": {k: round(v / tot, 3) for k, v in src.most_common()}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--calibration", default=None)
    ap.add_argument("--severity", type=float, nargs="+", default=[1.0, 0.5])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", nargs="*", default=[], help="news parameter overrides, key=value")
    a = ap.parse_args()
    ov = {k: float(v) for k, v in (x.split("=", 1) for x in a.set)}
    for s in a.severity:
        print(json.dumps({"overrides": ov, **run(a.scenario, a.calibration, s, a.seed, ov)}), flush=True)


if __name__ == "__main__":
    main()
