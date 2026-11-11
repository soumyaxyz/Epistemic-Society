"""Structural calibration (C1) and behavioral archetypes (C2), D_G-train only.

Reads the text-free tables from calibration/structural_table.py and writes a
versioned calibration profile, calibration/profiles/<name>.json, that the
scenario loader applies as an overlay (simulator/scenario/calibration.py).
The profile holds aggregate statistics and fitted parameters only, never a
message, address or name.

What is fitted, and the engine parameter each statistic sets
(docs/calibration.md has the full table):

  weekly rhythm 7x24       custodian send-time intensity (local time), mean 1
                           -> AgentProfile.weekly_rates (check-in shape)
  reply probability        logistic P(reply within 7 days | m, B), the
                           build_decisions.py label on custodian recipients,
                           shared feature set es_v1, fitted by fit_weights
                           -> StatisticalDecision weights (gates obligating acts)
  reply latency            hours from m to B's reply: quantiles (target)
                           -> responsiveness scale, set by simulated moments
  recipients per email     To count of new mail (1..10), P(Cc | new),
                           Cc count given Cc, reply-all share
                           -> traits n_to_dist, cc_rate, n_cc_dist, reply_all
  thread length            messages per thread (target only; emerges)
  personal/outside share   share of custodian mail with no recipient inside
                           Enron (target only; the scenario's relationship
                           structure decides it)
  question share           share of new custodian mail whose own text asks a
                           question -> obligating share of the intent mix
  per-actor volume         messages sent per custodian per active 30-day window
                           (D_G-train core) -> initiation_rate
                           per agent (rank-preserving quantile map) times a
                           scale set by simulated moments
  graph statistics         per 30-day window among custodians: reciprocity,
                           clustering, density, path length, degree (target
                           only; the scenario's relationship set decides it)

Archetypes: custodians clustered (k-means on standardized per-custodian
features, k by silhouette) into behavioral archetypes with their own rhythm,
volume distribution, reply intercept (ra=<archetype> in a second logistic
fit), latency, recipients and Cc parameters.

Run: python -m calibration.fit_structural [--name enron_v1]
"""

from __future__ import annotations

import argparse
import json
import math
from bisect import bisect_left
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from simulator.evaluation import structural as S

OUT = Path("calibration/profiles")
SPLIT = "G-train"
MIN_SENT = 100  # custodians with fewer G-train sent messages are not clustered
MAX_FIT_ROWS = 200_000


def _q(xs, qs=(0.1, 0.25, 0.5, 0.75, 0.9)):
    return {f"p{int(q * 100)}": float(np.quantile(xs, q)) for q in qs} if len(xs) else {}


def _dist(xs, lo: int, hi: int) -> list[float]:
    c = Counter(min(max(x, lo), hi) for x in xs)
    tot = sum(c.values())
    return [c[k] / tot if tot else 0.0 for k in range(lo, hi + 1)]


def _shape(h: np.ndarray, floor: float = 0.05) -> list[list[float]]:
    """168-bin counts -> 7x24 multipliers with mean 1 and a floor."""
    m = h / max(h.mean(), 1e-12)
    m = np.maximum(m, floor)
    m = m / m.mean()
    return [[round(float(x), 4) for x in m[d * 24:(d + 1) * 24]] for d in range(7)]


def decision_rows(t: S.Table) -> tuple[list[dict], dict]:
    """(m, B) instances with the es_v1 features, plus reply-all evidence."""
    pair_times = defaultdict(list)
    for r in t.rows:
        for b in r["to"] + r["cc"]:
            pair_times[(r["sender"], b)].append(r["t"])

    def prior(a, b, ts):
        return bisect_left(pair_times.get((a, b), []), ts)

    by_thread = defaultdict(list)
    for r in t.rows:
        by_thread[r["thread"]].append(r)
    rows, reply_all = [], []
    for th in by_thread.values():
        for i, r in enumerate(th):
            rec = r["to"] + r["cc"]
            if not 1 <= len(rec) <= S.MAX_RECIPIENTS or r["n_words"] < 3:
                continue
            for b in rec:
                if b == r["sender"] or b not in t.observable:
                    continue
                lat, reply = None, None
                for x in th[i + 1:]:
                    if x["t"] - r["t"] > S.REPLY_WINDOW_S:
                        break
                    if x["t"] > r["t"] and x["sender"] == b and r["sender"] in (x["to"] + x["cc"]):
                        lat, reply = (x["t"] - r["t"]) / 3600.0, x
                        break
                if reply is not None and len(rec) > 1:
                    reply_all.append(len(reply["to"]) + len(reply["cc"]) > 1)
                rows.append({"sender": r["sender"], "recipient": b, "n_recipients": len(rec), "is_to": b in r["to"],
                             "hour": r["hour"], "weekday": r["weekday"], "status": r["status"], "q": bool(r.get("q")),
                             "prior_a_to_b": prior(r["sender"], b, r["t"]), "prior_b_to_a": prior(b, r["sender"], r["t"]),
                             "replied": lat is not None, "latency_h": lat})
    return rows, {"reply_all": float(np.mean(reply_all)) if reply_all else None, "reply_all_n": len(reply_all)}


def es_v1_row(r: dict, archetype: str | None = None) -> dict:
    """Corpus side of simulator.slots.decision.features_es_v1 (same names)."""
    f = {"log_nrec": math.log(max(r["n_recipients"], 1)), "is_to": float(r["is_to"]), f"hour={r['hour']}": 1.0,
         f"wd={r['weekday']}": 1.0, f"status={r['status']}": 1.0, "q": float(r["q"]),
         "log_ab": math.log1p(r["prior_a_to_b"]), "log_ba": math.log1p(r["prior_b_to_a"]),
         "never_ab": float(r["prior_a_to_b"] == 0), "never_ba": float(r["prior_b_to_a"] == 0)}
    if archetype is not None:
        f[f"ra={archetype}"] = 1.0
    return f


def fit_decision(rows: list[dict], arch_of: dict | None = None, seed: int = 0) -> dict:
    from simulator.slots.decision import fit_weights
    rng = np.random.default_rng(seed)
    if len(rows) > MAX_FIT_ROWS:
        rows = [rows[i] for i in sorted(rng.choice(len(rows), MAX_FIT_ROWS, replace=False))]
    if arch_of is None:
        fn = es_v1_row
    else:
        def fn(r):
            return es_v1_row(r, arch_of.get(r["recipient"], "other"))
    w = fit_weights(rows, feature_fn=fn)
    w.update({"feature_set": "es_v1", "gate_obligations": True, "label_rate": float(np.mean([r["replied"] for r in rows])),
              "label": "reply within 7 days in thread, custodian recipient (build_decisions rule)"})
    return w


def monthly_counts(t: S.Table) -> dict[str, list[int]]:
    """Sent messages per custodian per active 30-day window (the evaluation's volume unit)."""
    out = defaultdict(list)
    for rows in S.windows(t).values():
        for a, n in Counter(r["sender"] for r in rows if r["custodian"]).items():
            out[a].append(n)
    return out


def per_custodian(t: S.Table, rows: list[dict], frac: float) -> dict[str, dict]:
    months = monthly_counts(t)
    sent = defaultdict(list)
    for r in t.rows:
        if r["custodian"]:
            sent[r["sender"]].append(r)
    got = defaultdict(list)
    for r in rows:
        got[r["recipient"]].append(r)
    out = {}
    for a, msgs in sent.items():
        if len(msgs) < MIN_SENT:
            continue
        span = max((msgs[-1]["t"] - msgs[0]["t"]) / 86400.0, 30.0)
        new = [m for m in msgs if m["status"] == "new" and m["to"]]
        g = got.get(a, [])
        lat = [x["latency_h"] for x in g if x["replied"]]
        out[a] = {"per_window": float(np.median(months[a])), "per_day": len(msgs) / frac / span, "reply_rate": float(np.mean([x["replied"] for x in g])) if g else np.nan,
                  "latency_p50": float(np.median(lat)) if lat else np.nan,
                  "to_new": float(np.mean([min(len(m["to"]), 10) for m in new])) if new else np.nan,
                  "cc_share": float(np.mean([bool(m["cc"]) for m in msgs])),
                  "offhours": float(np.mean([S._offhours(m) for m in msgs])),
                  "weekend": float(np.mean([m["weekday"] >= 5 for m in msgs])),
                  "reply_share": float(np.mean([m["status"] == "reply" for m in msgs])),
                  "external": float(np.mean([bool(m["to"] + m["cc"]) and all(t.org(x) != t.org(a) for x in m["to"] + m["cc"])
                                             for m in msgs])),
                  "n_sent": len(msgs)}
    return out


ARCH_FEATURES = ["log_per_window", "reply_rate", "log_latency_p50", "to_new", "cc_share", "offhours", "weekend",
                 "reply_share", "external"]


def cluster(cust: dict[str, dict], seed: int = 0) -> tuple[dict[str, str], dict]:
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    names = sorted(cust)
    X = np.array([[math.log(cust[a]["per_window"]), cust[a]["reply_rate"], math.log1p(cust[a]["latency_p50"]),
                   cust[a]["to_new"], cust[a]["cc_share"], cust[a]["offhours"], cust[a]["weekend"],
                   cust[a]["reply_share"], cust[a]["external"]] for a in names])
    col_med = np.nanmedian(X, axis=0)
    X = np.where(np.isnan(X), col_med, X)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    best = None
    for k in range(3, 7):
        km = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(Z)
        s = silhouette_score(Z, km.labels_)
        if best is None or s > best[0]:
            best = (s, k, km)
    s, k, km = best
    # name each archetype by its two most distinctive standardized features
    labels = {}
    cent = km.cluster_centers_
    for c in range(k):
        top = np.argsort(-np.abs(cent[c]))[:2]
        labels[c] = "enron_" + "_".join(("high-" if cent[c][j] > 0 else "low-") + ARCH_FEATURES[j] for j in top)
    seen = Counter(labels.values())
    for c in range(k):
        if seen[labels[c]] > 1:
            labels[c] = f"{labels[c]}_{c}"
    arch_of = {a: labels[int(l)] for a, l in zip(names, km.labels_)}
    meta = {"k": k, "silhouette": float(s), "features": ARCH_FEATURES, "standardize_mean": mu.tolist(),
            "standardize_sd": sd.tolist(),
            "centroids": {labels[c]: dict(zip(ARCH_FEATURES, (cent[c] * sd + mu).round(4).tolist())) for c in range(k)}}
    return arch_of, meta


def block(t: S.Table, rows: list[dict], senders: set[str] | None, frac: float, cust: dict) -> dict:
    """Recipient, rhythm, latency and volume parameters for a sender subset."""
    sent = [r for r in t.rows if r["custodian"] and (senders is None or r["sender"] in senders)]
    new = [r for r in sent if r["status"] == "new" and r["to"]]
    h = np.zeros(168)
    for r in sent:
        h[r["weekday"] * 24 + r["hour"]] += 1
    rr = [r for r in rows if senders is None or r["recipient"] in senders]
    lat = [r["latency_h"] for r in rr if r["replied"]]
    vols = [c["per_window"] for a, c in cust.items() if senders is None or a in senders]
    pooled_windows = [n for a, ns in monthly_counts(t).items() if senders is None or a in senders for n in ns]
    qnew = [r for r in new if "q" in r]
    ccn = [len(r["cc"]) for r in new if r["cc"]]
    return {"n_sent": len(sent), "weekly_rates": _shape(h), "weekend_share": float(h[120:].sum() / max(h.sum(), 1)),
            "n_to_dist": _dist([len(r["to"]) for r in new], 1, 10),
            "cc_rate": float(np.mean([bool(r["cc"]) for r in new])) if new else None,
            "n_cc_dist": _dist(ccn, 1, 5) if ccn else [1.0, 0, 0, 0, 0],
            "question_share_new": float(np.mean([r["q"] for r in qnew])) if qnew else None,
            "reply_rate": float(np.mean([r["replied"] for r in rr])) if rr else None,
            "latency_h": {**_q(lat), "n": len(lat), "log_mean": float(np.mean(np.log(np.maximum(lat, 1e-3)))) if lat else None,
                          "log_sd": float(np.std(np.log(np.maximum(lat, 1e-3)))) if lat else None},
            "volume_per_window": {**_q(vols), "n_custodians": len(vols), "actor_windows": _q(pooled_windows),
                                  "unit": "sent messages per active 30-day window; per custodian: median over windows",
                               "log_mean": float(np.mean(np.log(vols))) if vols else None,
                               "log_sd": float(np.std(np.log(vols))) if vols else None,
                               "sorted": sorted(round(v, 3) for v in vols)}}


def apache_block(frac: float) -> dict:
    """Mailing-list statistics that apply to the engine: thread continuation
    latency (next message in thread by another sender within 7 days), thread
    length, per-participant monthly volume (thinning-corrected), UTC rhythm."""
    t = S.load_real("apache", SPLIT)
    by_thread = defaultdict(list)
    for r in t.rows:
        by_thread[r["thread"]].append(r)
    lat, n = [], 0
    for th in by_thread.values():
        for i, r in enumerate(th):
            n += 1
            for x in th[i + 1:]:
                if x["t"] - r["t"] > S.REPLY_WINDOW_S:
                    break
                if x["sender"] != r["sender"] and x["t"] > r["t"]:
                    lat.append((x["t"] - r["t"]) / 3600.0)
                    break
    tl = [len(v) for v in by_thread.values()]
    h = np.zeros(168)
    for r in t.rows:
        h[r["weekday"] * 24 + r["hour"]] += 1
    vol = [v / frac for v in S.volume(t)]
    return {"applies_to": ["latency_h", "thread_length", "volume_per_month", "weekly_rates_utc"],
            "not_applicable": "recipients, Cc, graph: list mail has the list as its only recipient",
            "messages": len(t.rows), "continuation_rate": len(lat) / max(n, 1), "latency_h": {**_q(lat), "n": len(lat)},
            "thread_length": {**_q(tl), "mean": float(np.mean(tl)), "dist_1_10": _dist(tl, 1, 10)},
            "volume_per_month": _q(vol), "weekly_rates_utc": _shape(h), "split_fraction": frac}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="enron_v1")
    ap.add_argument("--no-apache", action="store_true")
    ap.add_argument("--apache-only", action="store_true", help="add/refresh the Apache block of an existing profile")
    a = ap.parse_args()
    if a.apache_only:
        path = OUT / f"{a.name}.json"
        prof = json.loads(path.read_text())
        prof["apache"] = apache_block(1.0)
        path.write_text(json.dumps(prof, indent=1))
        print(json.dumps({k: prof["apache"][k] for k in ("messages", "continuation_rate")}))
        return
    from simulator.runlog import Run
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{a.name}.json"
    with Run("fit_structural", vars(a), inputs=[S.PROC / "structural_enron.jsonl"],
             manifest_path=OUT / f"{a.name}.manifest.json", index=False) as run:
        frac = 1.0  # D_G-train's dense core (to May 2001) holds complete mailboxes
        t = S.load_real("enron", SPLIT)
        rows, extra = decision_rows(t)
        cust = per_custodian(t, rows, frac)
        arch_of, ameta = cluster(cust)
        summ = S.summarize(t)
        pooled = block(t, rows, None, frac, cust)
        pooled.update(extra)
        pooled["decision"] = fit_decision(rows)
        archetypes = {}
        dec_arch = fit_decision(rows, arch_of)
        for name in sorted(set(arch_of.values())):
            members = {x for x, y in arch_of.items() if y == name}
            b = block(t, rows, members, frac, cust)
            b["n_custodians"] = len(members)
            b["share"] = len(members) / len(arch_of)
            lp = b["latency_h"].get("p50")
            b["responsiveness_rel"] = float(np.clip(pooled["latency_h"]["p50"] / lp, 0.5, 2.0)) if lp else 1.0
            b["centroid"] = ameta["centroids"][name]
            archetypes[name] = b
        g = summ["graph"]
        profile = {
            "name": a.name, "version": 1, "corpus": "enron", "split": SPLIT, "core_window": S.CORE_WINDOWS[("enron", SPLIT)],
            "time_zone_convention": "America/Chicago local time; Notes-era timestamps shift-corrected",
            "targets": {"reply_rate": summ["reply"]["rate"], "reply_n": summ["reply"]["n"],
                        "latency_h": _q(summ["reply"]["latency_h"]),
                        "thread_length": {**_q(summ["thread_lengths"]), "mean": float(np.mean(summ["thread_lengths"])),
                                          "dist_1_10": _dist(summ["thread_lengths"], 1, 10)},
                        "external_share": summ["external_share"],
                        "recipients_per_email_mean": float(np.mean(summ["recipients"]["n_rec"])),
                        "cc_share_all": summ["recipients"]["cc_share"],
                        "graph": {"note": "30-day windows over D_G-train's dense core (to May 2001)",
                                  **{k: float(np.mean(g[k])) for k in ("reciprocity", "clustering", "density",
                                                                        "path_length", "nodes")},
                                  "degree_norm": _q(g["degree_norm"]), "windows": g["windows"]}},
            "pooled": pooled,
            "archetypes": archetypes,
            "archetype_model": {**ameta, "decision": dec_arch, "assignment_custodians": len(arch_of)},
        }
        if not a.no_apache:
            profile["apache"] = apache_block(1.0)
        out.write_text(json.dumps(profile, indent=1))
        run.outputs = [out]
        run.metrics = {"reply_rate": profile["targets"]["reply_rate"], "k": ameta["k"],
                       "silhouette": ameta["silhouette"], "decision_rows": len(rows)}
    print(json.dumps(run.metrics))


if __name__ == "__main__":
    main()
