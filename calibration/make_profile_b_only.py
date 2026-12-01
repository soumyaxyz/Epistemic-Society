"""Class-B-only profile: the Enron D_G-train profile with every simulated-moments adjustment removed.

Evidence hierarchy: A (independent studies) first; B (direct estimates from Enron D_G-train) only where A is
missing, declared provisional; C (scalars set so that simulations reproduce Enron statistics) never. This script
derives `enron_v10` from `enron_v6` by replacing each C value with a direct B estimate or a neutral value:

  moments.volume_scale       C (fitted so simulated median volume = Enron's)  -> B direct: the D_G-train median
                             custodian's NEW messages per working hour = median sent per active 30-day window x
                             new share of custodian-sent mail / 190 working hours [E3: hours per month]. The
                             engine's processes, events and workload also create new mail; this estimate counts
                             all of Enron's new mail, so it is an upper bound for self-initiated mail.
  moments.responsiveness     C (fitted to Enron median latency)              -> 1.0 neutral: the check-in level is
                             the hand-set baseline [E3, provisional until an A source for checking at work].
  moments.intercept_shift    C (fitted to Enron reply rate)                  -> 0.0: the reply decision model as
                             estimated directly on D_G-train.
  threads.continue_p         C (grid on Meridian vs Enron thread tail)       -> B direct: the engagement reply model
                             (calibration/fit_engagement.py) evaluated at its reference point, so continuation is
                             the fitted logistic itself.
  threads.reply_odds         C (same grid)                                    -> 1.0 neutral (no adjustment).
  threads.fatigue            C (same grid; inactive with behavior engagement) -> 0.85 (class default, inactive).
  threads.recipient_beta     C (grid vs triangulation features)               -> 1.0 neutral: contacts are chosen in
                             proportion to their relevance [E3, provisional].
The Enron behavioral archetypes stay in the file for labeled Enron-adaptation experiments; the generic simulator
runs with archetypes off. Direct estimates (weekly shape, volume distribution, To/Cc, reply-all, question share,
reply decision weights, low-fidelity profile) are kept and are Class B.

  python -m calibration.make_profile_b_only            # writes enron_v10.json, enron_v10_threads.json, enron_v10_lofi.json
"""
from __future__ import annotations

import copy
import json
import math
import shutil
from pathlib import Path

import numpy as np

PROFILES = Path("calibration/profiles")
SRC, DST = "enron_v6", "enron_v10"
HOURS_PER_MONTH = 190.0
NEUTRAL_RECIPIENT_BETA = 1.0


def new_share() -> float:
    from simulator.evaluation import structural as S
    t = S.load_real("enron", "G-train")
    cs = [r for r in t.rows if r["custodian"]]
    return sum(r["status"] == "new" for r in cs) / len(cs)


def continue_at_ref() -> float:
    from simulator.society import engagement as EN
    e = json.loads((PROFILES / "engagement_enron_gtrain.json").read_text())
    z = e["reply"]["intercept"] + sum(e["reply"]["coef"][k] * EN.REF[k] for k in e["reply"]["coef"])
    return 1.0 / (1.0 + math.exp(-z))


def main() -> None:
    p = json.loads((PROFILES / f"{SRC}.json").read_text())
    q = copy.deepcopy(p)
    med = float(np.median(p["pooled"]["volume_per_window"]["sorted"]))
    ns = new_share()
    vscale = med * ns / HOURS_PER_MONTH
    removed = {k: p.get(k) for k in ("moments", "moments_arch")}
    neutral = {"volume_scale": round(vscale, 5), "responsiveness": 1.0, "intercept_shift": 0.0}
    q["moments"] = dict(neutral)
    q["moments_arch"] = dict(neutral)
    q.update({"name": DST, "version": 10,
              "provenance": {
                  "rule": "A first; B direct D_G-train estimates where A is missing (provisional); C never",
                  "derived_from": SRC, "script": "calibration/make_profile_b_only.py",
                  "volume_scale": {"class": "B", "value": round(vscale, 5), "median_sent_per_window": med,
                                   "new_share_custodian_sent": round(ns, 4), "hours_per_month": HOURS_PER_MONTH,
                                   "note": "upper bound for self-initiated mail: other engine mechanisms add new mail"},
                  "responsiveness": {"class": "neutral", "value": 1.0, "note": "hand-set check-in baseline, E3"},
                  "intercept_shift": {"class": "neutral", "value": 0.0},
                  "archetypes": "Enron-derived; for labeled Enron-adaptation experiments only (generic: off)",
                  "removed_class_c": {k: ({kk: v.get(kk) for kk in ("volume_scale", "responsiveness",
                                                                    "intercept_shift")} if v else None)
                                      for k, v in removed.items()}}})
    (PROFILES / f"{DST}.json").write_text(json.dumps(q, indent=1))

    th = json.loads((PROFILES / f"{SRC}_threads.json").read_text())
    cp = continue_at_ref()
    removed_t = {k: th.get(k) for k in ("continue_p", "reply_odds", "fatigue", "recipient_beta")}
    th2 = {k: v for k, v in th.items() if k not in ("fit", "fit_recipient_beta")}
    th2.update({"name": f"{DST}_threads", "profile": DST, "continue_p": round(cp, 4), "reply_odds": 1.0,
                "fatigue": 0.85, "recipient_beta": NEUTRAL_RECIPIENT_BETA,
                "provenance": {"continue_p": {"class": "B", "source": "engagement reply model at engagement.REF"},
                               "reply_odds": {"class": "neutral"}, "fatigue": {"class": "default, inactive"},
                               "recipient_beta": {"class": "neutral", "note": "E3 provisional"},
                               "forward_rate": {"class": "unverified prior", "note": "kept as in enron_v6"},
                               "removed_class_c": removed_t}})
    (PROFILES / f"{DST}_threads.json").write_text(json.dumps(th2, indent=1))
    shutil.copyfile(PROFILES / f"{SRC}_lofi.json", PROFILES / f"{DST}_lofi.json")
    print(json.dumps({"volume_scale": round(vscale, 5), "continue_p": round(cp, 4), "removed": removed_t}, indent=1))


if __name__ == "__main__":
    main()
