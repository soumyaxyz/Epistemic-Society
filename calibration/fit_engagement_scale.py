"""CLASS C UNDER THE EVIDENCE HIERARCHY (2026-12-01): this step sets engine scalars so that simulations reproduce
Enron statistics. The generic simulator no longer uses its output (profile enron_v10, calibration/
make_profile_b_only.py); the script is kept to reproduce earlier results.

Simulated-moments step for thread engagement: the two person-level odds scales (continuation, reply-all) that
make a calibrated Meridian reproduce D_G-train's conversation tail and reply-all shares, with the fitted slopes
of calibration/fit_engagement.py held fixed. Calibration seeds 100+ only; test seeds (1000+) untouched; D_G-dev
never used.

Targets (D_G-train, event definitions of fit_engagement.py on both sides). With behavior v13 the simulated
conversations are observed as the Enron ones are: through what the tracked mailboxes kept
(simulator/society/keeping.py), so the scales no longer absorb the custodians' deletions.

  tail shape given a conversation of 3+: P(size >= 5 | >= 3), P(>= 10 | >= 3), P(>= 20 | >= 3); continuation
      governs how conversations grow once they exist; how many start is the reply decision's (calibrated apart)
  reply-all share at 2-3, 4-9, 10-29 recipients, each weighted by its share of the simulated replies
  reply share of what the observable senders send (custodians' sent folders are complete): continuation adds
      replies, so the conversation tail alone would trade this share away
Loss: squared log ratios (sim / target); tail terms with a pseudo-count of half a conversation.

Run: python -m calibration.fit_engagement_scale [--seeds 100 101] [--workers 4]
Writes the chosen scales into calibration/profiles/engagement_enron_gtrain.json under "scale".
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from calibration import fit_engagement as FE
from simulator.evaluation import structural as S

PROFILE = Path("calibration/profiles/engagement_enron_gtrain.json")
SCEN = "simulator/scenario/scenarios/meridian_2001_staffed.yaml"
GRID_C = [1.0, 1.5, 2.0, 3.0, 4.0]
GRID_RA = [0.5, 0.75]
BEHAVIOR = os.environ.get("ES_SCALE_BEHAVIOR", "v13")  # v13: both sides observed through mailbox keeping
POINTS = [3, 5, 10, 20]
BANDS = [(2, 3), (4, 9), (10, 29)]


def sent_reply(t) -> tuple[int, int]:
    """(replies, all mail) sent by the observable senders."""
    sent = [r for r in t.rows if r["custodian"]]
    return sum(r["status"] == "reply" for r in sent), len(sent)


def moments(X, y, RA, sizes, sr=(0, 0)) -> dict:
    s = np.asarray(sizes)
    n3 = float((s >= 3).sum())
    out = {"n3": n3, "reply_share": (sr[0] + 0.5) / (sr[1] + 1.0)}
    for p in (5, 10, 20):  # pseudo-count of half a conversation keeps empty tails finite
        out[f"tail{p}"] = (float((s >= p).sum()) + 0.5) / (n3 + 1.0)
    ra = np.array(RA) if RA else np.zeros((0, 2))
    n = np.expm1(ra[:, 0]).round() if len(ra) else np.array([])
    for lo, hi in BANDS:
        m = (n >= lo) & (n <= hi)
        out[f"ra{lo}-{hi}"] = float(ra[m, 1].mean()) if m.sum() >= 10 else float("nan")
        out[f"w{lo}-{hi}"] = float(m.sum())
    return out


def _run(args) -> dict:
    kc, kra, seed = args
    prof = json.loads(PROFILE.read_text())
    prof["scale"] = {"continue": kc, "reply_all": kra}
    d = Path(tempfile.mkdtemp(prefix=f"es_eng_{kc}_{kra}_{seed}_"))
    try:
        p = d / "engagement.json"
        p.write_text(json.dumps(prof))
        env = {**os.environ, "ES_ENGAGEMENT_PROFILE": str(p)}
        out = d / "run"
        subprocess.run([sys.executable, "-m", "simulator.generate", SCEN, "--seed", str(seed), "--out", str(out),
                        "--no-index", "--calibration", "enron_v6", "--archetypes", "sampled", "--behavior", BEHAVIOR],
                       env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        t = S.load_sim(out, threads="conv")
        X, y, RA, sizes, _ = FE.events(t)
        return {"kc": kc, "kra": kra, "seed": seed, "X": X, "y": y, "RA": RA, "sizes": sizes, "sr": sent_reply(t)}
    finally:
        shutil.rmtree(d, ignore_errors=True)


def loss(m: dict, tgt: dict) -> float:
    z = sum(math.log(m[f"tail{p}"] / tgt[f"tail{p}"]) ** 2 for p in (5, 10, 20))
    z += math.log(m["reply_share"] / tgt["reply_share"]) ** 2
    w = sum(m[f"w{lo}-{hi}"] for lo, hi in BANDS) or 1.0
    for lo, hi in BANDS:
        a, v = m[f"ra{lo}-{hi}"], tgt[f"ra{lo}-{hi}"]
        if not (math.isnan(a) or math.isnan(v)):
            z += m[f"w{lo}-{hi}"] / w * math.log(max(a, 1e-3) / max(v, 1e-3)) ** 2
    return z


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m calibration.fit_engagement_scale")
    ap.add_argument("--seeds", type=int, nargs="+", default=[100, 101, 102, 103])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    real = S.load_real("enron", "G-train", threads="conv")
    X, y, RA, sizes, _ = FE.events(real)
    tgt = moments(X, y, RA, sizes, sent_reply(real))
    jobs = [(kc, kra, s) for kc, kra in itertools.product(GRID_C, GRID_RA) for s in a.seeds]
    with Pool(a.workers) as p:
        rows = p.map(_run, jobs)
    grid = []
    for kc, kra in itertools.product(GRID_C, GRID_RA):
        rs = [r for r in rows if r["kc"] == kc and r["kra"] == kra]
        m = moments(np.vstack([r["X"] for r in rs]), np.concatenate([r["y"] for r in rs]),
                    [e for r in rs for e in r["RA"]], [s for r in rs for s in r["sizes"]],
                    tuple(map(sum, zip(*[r["sr"] for r in rs]))))
        grid.append({"continue": kc, "reply_all": kra, "loss": round(loss(m, tgt), 4),
                     "moments": {k: round(v, 6) for k, v in m.items()}})
        print(json.dumps(grid[-1]), flush=True)
    best = min(grid, key=lambda g: g["loss"])
    prof = json.loads(PROFILE.read_text())
    prof["scale"] = {"continue": best["continue"], "reply_all": best["reply_all"]}
    prof["scale_fit"] = {"method": "grid, simulated moments on " + SCEN + f" ({BEHAVIOR}, enron_v6, archetypes sampled)",
                         "seeds": a.seeds, "targets_split": "enron G-train core; G-dev never used",
                         "targets": {k: round(v, 6) for k, v in tgt.items()}, "grid": grid, "best": best}
    PROFILE.write_text(json.dumps(prof, indent=1))
    print("best", json.dumps(best))


if __name__ == "__main__":
    main()
