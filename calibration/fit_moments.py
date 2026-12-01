"""CLASS C UNDER THE EVIDENCE HIERARCHY (2026-12-01): this step sets engine scalars so that simulations reproduce
Enron statistics. The generic simulator no longer uses its output (profile enron_v10, calibration/
make_profile_b_only.py); the script is kept to reproduce earlier results.

Simulated-moments step of the structural calibration.

Three engine scalars have no closed-form corpus counterpart, because the
statistic they govern emerges from the whole life loop. Each is set so a
calibrated simulation reproduces its D_G-train target (never D_G-dev):

  volume_scale     initiation rate per unit of relative volume
                   -> median messages sent per actor per active 30-day window
                   = the D_G-train median
  responsiveness   check-in rate scale
                   -> median reply latency = D_G-train median latency
  intercept_shift  logit shift on the fitted reply model (the simulator's
                   feature distribution differs from Enron's)
                   -> reply rate (build_decisions rule) = D_G-train rate

Fixed-point iteration with multiplicative / logit updates on a few seeds
reserved for calibration (100+), separately for the pooled overlay
(profile["moments"]) and the archetype overlay (profile["moments_arch"]).

The scalars describe people, not a world: one fit serves every scenario.
Pass several scenarios and the fit pools their runs (seeds are dealt
round-robin across scenarios), so no world gets its own parameters.

Run: python -m calibration.fit_moments --name enron_v2 \
       --scenario simulator/scenario/scenarios/meridian_2001_staffed.yaml simulator/scenario/scenarios/gulfstar_2026_staffed.yaml
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from simulator.evaluation import structural as S

PROFILES = Path("calibration/profiles")


def _one(args) -> dict:
    scenario, profile_path, archetypes, seed, days, behavior, threads = args
    from simulator.generate import main as gen
    out = Path(tempfile.mkdtemp(prefix=f"es_mom_{seed}_"))
    try:
        argv = [scenario, "--seed", str(seed), "--out", str(out), "--no-index", "--calibration", profile_path,
                "--archetypes", archetypes]
        if days:
            argv += ["--days", str(days)]
        if behavior:
            argv += ["--behavior", behavior]
        gen(argv)
        t = S.load_sim(out, threads=threads)
        rp = S.reply_pairs(t)
        return {"rate": rp["rate"], "lat": rp["latency_h"], "per_window": S.volume(t)}
    finally:
        shutil.rmtree(out, ignore_errors=True)


def logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def conv_targets() -> dict:
    """Reply rate and median latency on D_G-train with the conversation rule (simulator/evaluation/conversations.py),
    the definition the generated runs are measured with under --threads conv."""
    rp = S.reply_pairs(S.load_real("enron", "G-train", threads="conv"))
    return {"rate": rp["rate"], "lat": float(np.median(rp["latency_h"]))}


def fit(scenarios: list[str], profile_path: Path, key: str, archetypes: str, seeds: list[int], iters: int,
        restart: bool = True, behavior: str = "", threads: str = "auto") -> dict:
    P = json.loads(profile_path.read_text())
    tgt = {"rate": P["targets"]["reply_rate"], "lat": P["targets"]["latency_h"]["p50"],
           "vol": P["pooled"]["volume_per_window"]["actor_windows"]["p50"]}
    if threads == "conv":
        tgt.update(conv_targets())
    start = {"volume_scale": 0.5, "responsiveness": 1.0, "intercept_shift": 0.0}
    base = P.get("moments_arch" if key.startswith("moments_arch") else "moments") or {}
    if P.get(key) or base:
        # warm start from the previous fit of this key, else from the base fit
        src = P.get(key) or base
        start = {k: float(src.get(k, v)) for k, v in start.items()}
    prev = P.get(key) or {}
    mom = {k: float(prev.get(k, v)) for k, v in start.items()} if not restart else start
    trace = []
    for it in range(iters):
        P[key] = mom
        profile_path.write_text(json.dumps(P, indent=1))
        with Pool(len(seeds)) as pool:
            res = pool.map(_one, [(scenarios[i % len(scenarios)], str(profile_path), archetypes, s, None, behavior,
                                   threads) for i, s in enumerate(seeds)])
        rate = float(np.mean([r["rate"] for r in res]))
        lat = float(np.median([x for r in res for x in r["lat"]])) if any(r["lat"] for r in res) else float("nan")
        vol = float(np.median([x for r in res for x in r["per_window"]]))
        trace.append({"iter": it, **{k: round(v, 5) for k, v in mom.items()}, "sim_rate": rate, "sim_lat_p50": lat,
                      "sim_vol_p50": vol})
        print(json.dumps(trace[-1]), flush=True)
        mom = {"volume_scale": mom["volume_scale"] * (tgt["vol"] / max(vol, 1e-3)) ** 0.8,
               "responsiveness": float(np.clip(mom["responsiveness"] * (lat / tgt["lat"]) ** 0.7, 0.05, 20.0))
               if lat == lat else mom["responsiveness"],
               "intercept_shift": mom["intercept_shift"] + 0.8 * (logit(tgt["rate"]) - logit(rate))}
    final = {**trace[-1]}
    out = {k: trace[-1][k] for k in ("volume_scale", "responsiveness", "intercept_shift")}
    out.update({"targets": tgt, "achieved": {"reply_rate": final["sim_rate"], "latency_p50_h": final["sim_lat_p50"],
                                              "volume_p50_per_window": final["sim_vol_p50"]},
                "scenarios": scenarios, "seeds": seeds, "behavior": behavior, "threads": threads, "trace": trace})
    P[key] = out
    profile_path.write_text(json.dumps(P, indent=1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True, nargs="+")
    ap.add_argument("--name", default="enron_v1")
    ap.add_argument("--iters", type=int, default=6)
    ap.add_argument("--seeds", type=int, nargs="+", default=[100, 101, 102, 103])
    ap.add_argument("--only", choices=["moments", "moments_arch"], default=None)
    ap.add_argument("--behavior", default="", help="engine behavior switches passed to generate (e.g. v5)")
    ap.add_argument("--threads", choices=("auto", "conv"), default="auto",
                    help="thread definition for the reply statistics; conv: reconstructed conversations on both sides")
    ap.add_argument("--suffix", default="",
                    help="store as moments<suffix> / moments_arch<suffix> (legacy; the default fit is world-invariant)")
    a = ap.parse_args()
    from simulator.runlog import Run
    path = PROFILES / f"{a.name}.json"
    with Run("fit_moments", vars(a), inputs=[path, *map(Path, a.scenario)],
             manifest_path=PROFILES / f"{a.name}.moments{a.suffix}.manifest.json", index=False) as run:
        for key, arch in (("moments", "off"), ("moments_arch", "sampled")):
            if a.only and key != a.only:
                continue
            run.metrics[key + a.suffix] = {k: v for k, v in fit(a.scenario, path, key + a.suffix, arch, a.seeds,
                                                                 a.iters, behavior=a.behavior,
                                                                 threads=a.threads).items() if k != "trace"}
        run.outputs = [path]
    print(json.dumps(run.metrics, indent=1))


if __name__ == "__main__":
    main()
