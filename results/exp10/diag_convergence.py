"""Diagnosis of the v10 Gulfstar-Academia convergence from saved runs only (nothing is re-simulated or tuned).
usage: diag.py OUT.json
  A composition   role x style of every person; effective settings of tracked people (institution vs person spread)
  B conversion    acts by intent / category (human senders, after warm-up) per tracked mailbox-day
  C channel       off-channel share by intent and tie
  D features      per-feature separation of the two worlds at mailbox and group scale (cache of exp10), v9 vs v10
"""
import json, math, pickle, sys, glob
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import simulator.evaluation.triangulation as T
import __main__
__main__.Packs = T.Packs
from simulator.scenario.schema import all_agent_entries

H = Path.home() / "es_sched_runs"
VERS = {"v10": H / "v10g26", "v9": H / "v9g26"}
WORLDS = {"gul": "gulfstar_2026", "aca": "academic_va_2026", "mer": "meridian_2001"}
SEEDS = range(1000, 1010)
out = {}


def frozen(run):
    return yaml.load((run / "scenario.frozen.yaml").read_text(), Loader=yaml.CSafeLoader)


# ---------------------------------------------------------------- A composition (v10; society entries)
KEYS = ["volume", "reply", "latency", "offhours", "weekend", "forward", "cc", "recipients", "external",
        "responsiveness", "start_h", "continuation", "reply_all"]
A = {}
setting_rows = {}
for w in ("gul", "aca", "mer"):
    style_t, style_all, ctx_all, rel_all = Counter(), Counter(), Counter(), Counter()
    rows = []
    for s in list(SEEDS)[:3]:
        spec = frozen(VERS["v10"] / w / f"s{s}")
        for a, g in all_agent_entries(spec):
            soc = a.get("society")
            if not soc:
                continue
            style_all[soc["style"]] += 1
            ctx_all[soc["role"]["context"]] += 1
            rel_all[soc["relation"] or "org_member"] += 1
            if a.get("tracked"):
                style_t[soc["style"]] += 1
                st = soc.get("settings") or {}
                rows.append({k: st.get(k) for k in KEYS} | {"style": soc["style"]})
    setting_rows[w] = rows
    A[w] = {"tracked_style": dict(style_t.most_common()), "all_style": dict(style_all.most_common()),
            "all_context": dict(ctx_all.most_common()), "relation": dict(rel_all.most_common()),
            "n_tracked_person_seeds": len(rows)}
# institution vs person: between-world gap in mean log setting / pooled within-world sd (tracked people)
eff = {}
for k in KEYS:
    def vals(w):
        v = [r[k] for r in setting_rows[w] if r[k] is not None]
        if k in ("recipients", "start_h"):
            return np.array(v, float)
        return np.log(np.clip(np.array(v, float), 1e-6, None))
    g, a_ = vals("gul"), vals("aca")
    if len(g) and len(a_):
        sd = math.sqrt((g.var() + a_.var()) / 2) or 1e-9
        eff[k] = {"gul_mean": round(float(g.mean()), 3), "aca_mean": round(float(a_.mean()), 3),
                  "within_sd": round(sd, 3), "d": round(float((g.mean() - a_.mean()) / sd), 2)}
A["setting_gap_tracked_log_scale"] = eff
out["A_composition"] = A

# ---------------------------------------------------------------- B conversion, C channel (acts)
def human_ids(spec):
    hum, tr = set(), set()
    for a, g in all_agent_entries(spec):
        if (g or {}).get("kind") in ("automated", "list") or a.get("kind") in ("automated", "list"):
            continue
        hum.add(a["id"])
        if a.get("tracked"):
            tr.add(a["id"])
    return hum, tr


BC = {}
for v in ("v10", "v9"):
    for w in ("gul", "aca"):
        intent, cat, sa = Counter(), Counter(), Counter()
        direct_by_intent, tot_by_intent = Counter(), Counter()
        tie = Counter()
        n_tr_days = 0.0
        email_h2h_tr = 0
        recips = []
        for s in SEEDS:
            run = VERS[v] / w / f"s{s}"
            spec = frozen(run)
            hum, tr = human_ids(spec)
            st = json.loads((run / "stats.json").read_text())
            ts = []
            with (run / "answer_key/acts.jsonl").open() as f:
                for line in f:
                    x = json.loads(line)
                    if x["sender"] not in hum:
                        continue
                    ts.append(x["t"])
                    if x["sender"] not in tr:
                        continue
                    i = x.get("intent") or "?"
                    intent[i] += 1
                    cat[x.get("category") or "?"] += 1
                    sa[x.get("speech_act") or "?"] += 1
                    tot_by_intent[i] += 1
                    ch = x.get("channel") or "email"
                    if ch == "direct":
                        direct_by_intent[i] += 1
                    elif all(r in hum for r in x["to"] + x["cc"]):
                        email_h2h_tr += 1
                        recips.append(len(x["to"]) + len(x["cc"]))
            span_days = (max(ts) - min(ts)) / 24.0 if ts else 0  # t is in hours
            n_tr_days += len(tr) * span_days
        n = sum(intent.values())
        BC[f"{v}_{w}"] = {
            "tracked_acts_rate_relative": round(n / n_tr_days, 3) if n_tr_days else None,
            "email_h2h_rate_relative": round(email_h2h_tr / n_tr_days, 3) if n_tr_days else None,
            "intent_share": {k: round(c / n, 4) for k, c in intent.most_common(20)},
            "category_share": {k: round(c / n, 4) for k, c in cat.most_common(12)},
            "speech_act_share": {k: round(c / n, 4) for k, c in sa.most_common(12)},
            "direct_share_by_intent": {k: round(direct_by_intent[k] / tot_by_intent[k], 3)
                                       for k, _ in intent.most_common(15)},
            "direct_share_all": round(sum(direct_by_intent.values()) / n, 3) if n else None,
            "mean_recipients_email_h2h": round(float(np.mean(recips)), 3) if recips else None}
out["BC_conversion_channel"] = BC

# ---------------------------------------------------------------- D features (exp10 caches)
D = {}
for v in ("v10", "v9"):
    c = pickle.loads((VERS[v] / "tri_cache.pkl").read_bytes())["by_world"]
    for unit in ("mailbox", "group"):
        names = T.FEATURES[unit]
        X = {w: c[WORLDS[w]]["packets"][unit].Xs for w in WORLDS}
        rows = {}
        for j, f in enumerate(names):
            g, a_, m = X["gul"][:, j], X["aca"][:, j], X["mer"][:, j]
            sd = math.sqrt((g.var() + a_.var()) / 2) or 1e-9
            from scipy.stats import ks_2samp
            rows[f] = {"gul": round(float(np.median(g)), 3), "aca": round(float(np.median(a_)), 3),
                       "mer": round(float(np.median(m)), 3),
                       "d_GA": round(float((g.mean() - a_.mean()) / sd), 2),
                       "ks_GA": round(float(ks_2samp(g, a_).statistic), 3)}
        D[f"{v}_{unit}"] = {"n": {w: int(X[w].shape[0]) for w in WORLDS}, "features": rows}
out["D_features"] = D

Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
print("wrote", sys.argv[1])
