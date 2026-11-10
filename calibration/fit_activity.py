"""Joint fit of the personal-activity population (D_G-train only).

The population (calibration.sample_activity, life.py Activity) has five
parameters: personal shift sd, day-to-day shift (median and spread), weekend
multiplier spread, per-day busyness spread, and how much wider check-ins
spread than acting (rhythm_flatten). They interact with the simulated
moments (calibration/fit_moments.py: volume, responsiveness, reply
intercept), so the fit alternates:

  inner  Nelder-Mead over the activity parameters, moments fixed; loss =
         10 JS(7x24 send rhythm) + relative weekend-share error + relative
         off-hours-share error + mean KS of the per-person daily first/last
         send medians and sds (tracked agents vs Enron custodians)
  outer  refit the moments with the new population

Calibration seeds (100+) only; reporting seeds stay untouched.

Quarantined (docs/architecture.md D7): the fit chases a detailed Enron
match, so it never writes the default profile. It copies `--name` to
calibration/profiles/quarantine/<name>_activity_fit.json and fits that copy,
an opt-in profile used only if it holds in a more general setting.

Run: python -m calibration.fit_activity --name enron_v2 --outer 2 --evals 40
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from calibration.tune_schedule import compare, run_one, stats
from simulator.evaluation import structural as S

PROFILES = Path("calibration/profiles")
SCENARIO = "simulator/scenario/scenarios/meridian_2001.yaml"
NAMES = ("shift_sd", "day_sd_median", "weekend_sigma", "busy_sigma", "rhythm_flatten")
FIXED = {"day_sd_sigma": 0.4, "rhythm_kappa": 300}


def to_pop(x: np.ndarray) -> dict:
    sh, dsd, ws, bs, fl = x
    return {"shift_sd": math.exp(sh), "day_sd_median": math.exp(dsd), "weekend_sigma": math.exp(ws),
            "busy_sigma": math.exp(bs), "rhythm_flatten": 1 / (1 + math.exp(-fl)), **FIXED}


def from_pop(p: dict) -> np.ndarray:
    fl = min(max(p.get("rhythm_flatten", 0.3), 0.02), 0.98)
    return np.array([math.log(max(p.get("shift_sd", 1.0), 0.05)), math.log(max(p.get("day_sd_median", 1.0), 0.05)),
                     math.log(max(p.get("weekend_sigma", 1.0), 0.05)), math.log(max(p.get("busy_sigma", 0.5), 0.05)),
                     math.log(fl / (1 - fl))])


def loss(c: dict) -> float:
    rel = lambda k: abs(c[k][1] - c[k][0]) / max(c[k][0], 1e-6)
    ks = [c[k]["ks"] if c[k]["ks"] is not None else 1.0 for k in ("mu_f", "sd_f", "mu_l", "sd_l")]
    return 10 * c["rhythm_js"] + rel("weekend_share") + rel("offhours_share") + float(np.mean(ks))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="enron_v2")
    ap.add_argument("--outer", type=int, default=2)
    ap.add_argument("--evals", type=int, default=30)
    ap.add_argument("--seeds", type=int, nargs="+", default=[100, 101, 102, 103])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--work", type=Path, default=Path.home() / "es_sched_runs/fit_activity")
    a = ap.parse_args()
    qname = f"quarantine/{a.name}_activity_fit"
    path = PROFILES / f"{qname}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        P0 = json.loads((PROFILES / f"{a.name}.json").read_text())
        P0["quarantine"] = {"source": a.name, "why": "Enron-specific joint fit (D7); opt-in only if it generalizes"}
        path.write_text(json.dumps(P0, indent=1))  # P0["name"] stays the source's, so the lofi overlay resolves
    real = stats(S.load_real("enron", "G-train"), False)
    a.work.mkdir(parents=True, exist_ok=True)
    log = (a.work / "trace.jsonl").open("a")
    n = [0]

    def evaluate(x: np.ndarray) -> float:
        pop = to_pop(x)
        out = a.work / f"e{n[0]}"
        n[0] += 1
        with ProcessPoolExecutor(a.workers) as ex:
            dirs = list(ex.map(run_one, [(s, pop, str(out), qname) for s in a.seeds]))
        c = compare(real, stats(S.concat([S.load_sim(d, observe="tracked") for d in dirs]), True))
        L = loss(c)
        log.write(json.dumps({"eval": n[0] - 1, "loss": round(L, 4), "pop": pop, "rhythm_js": c["rhythm_js"],
                              "weekend": c["weekend_share"], "offhours": c["offhours_share"],
                              "ks": {k: c[k]["ks"] for k in ("mu_f", "sd_f", "mu_l", "sd_l")}}) + "\n")
        log.flush()
        subprocess.run(["rm", "-rf", str(out)])
        return L

    for it in range(a.outer):
        P = json.loads(path.read_text())
        x0 = from_pop(P.get("schedule_population") or {})
        # steps of 0.5 in the transformed space (a factor of ~1.6): large enough to move past seed noise
        simplex = np.vstack([x0] + [x0 + 0.5 * np.eye(len(x0))[i] for i in range(len(x0))])
        r = minimize(evaluate, x0, method="Nelder-Mead",
                     options={"maxfev": a.evals, "initial_simplex": simplex, "xatol": 0.05, "fatol": 0.005})
        P = json.loads(path.read_text())
        P["schedule_population"] = {**to_pop(r.x), "fit": {"loss": float(r.fun), "outer": it, "evals": int(r.nfev),
                                                          "split": "G-train", "seeds": a.seeds}}
        path.write_text(json.dumps(P, indent=1))
        print(json.dumps({"outer": it, "loss": float(r.fun), "pop": P["schedule_population"]}), flush=True)
        subprocess.run([sys.executable, "-m", "calibration.fit_moments", "--scenario", SCENARIO, "--name", qname,
                        "--only", "moments_arch", "--suffix", "_meridian", "--iters", "5"], check=True)


if __name__ == "__main__":
    main()
