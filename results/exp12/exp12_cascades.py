"""exp12: conversation distributions and their tails, simulated vs Enron D_G-train, with the event definitions of
calibration/fit_engagement.py applied to both sides.
usage: exp12_cascades.py OUT.json LABEL=GLOB [LABEL=GLOB ...]
Per arm: reply rate by depth and by audience band, reply-all share by audience band, conversation-size CCDF,
largest conversation, conversations with >= 10 reply-alls, simulate seconds per run."""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from calibration import fit_engagement as FE  # noqa: E402
from simulator.evaluation import structural as S  # noqa: E402

BANDS = [(0, 1), (2, 3), (4, 9), (10, 29), (30, 10 ** 6)]
POINTS = [2, 3, 5, 10, 20, 50, 100]


def describe(X, y, RA, sizes):
    nrec = np.expm1(X[:, 1]).round() if len(X) else np.array([])
    ra = np.array(RA) if RA else np.zeros((0, 2))
    ra_n = np.expm1(ra[:, 0]).round() if len(ra) else np.array([])
    out = {"n_events": int(len(y)), "reply_rate": round(float(y.mean()), 5) if len(y) else None,
           "reply_rate_by_depth": {str(d): round(float(y[X[:, 0] == d].mean()), 4) for d in range(8)
                                   if len(X) and (X[:, 0] == d).sum() >= 30},
           "reply_rate_by_recipients": {f"{lo}-{hi}": round(float(y[(nrec >= lo) & (nrec <= hi)].mean()), 4)
                                        for lo, hi in BANDS if len(X) and ((nrec >= lo) & (nrec <= hi)).sum() >= 30},
           "reply_all_share_by_recipients": {f"{lo}-{hi}": round(float(ra[(ra_n >= lo) & (ra_n <= hi), 1].mean()), 4)
                                             for lo, hi in BANDS if len(ra) and ((ra_n >= lo) & (ra_n <= hi)).sum() >= 20},
           "thread_size_ccdf": {str(p): round(float((np.asarray(sizes) >= p).mean()), 5) for p in POINTS},
           "thread_size_max": int(max(sizes)) if sizes else 0, "n_threads": len(sizes)}
    return out


def storms(run):
    """Conversations with >= 10 reply-alls (replies to two or more people) in the answer key (every email)."""
    acts = {}
    roots = {}
    n_ra = {}
    with open(os.path.join(run, "answer_key/messages.jsonl")) as f:
        rows = [json.loads(l) for l in f]
    by = {m["message_id"]: m for m in rows}
    for m in rows:
        r, n = m, 0
        while r.get("in_reply_to") and r["in_reply_to"] in by and n < 500:
            r, n = by[r["in_reply_to"]], n + 1
        if m.get("in_reply_to") and len(m["to"]) + len(m["cc"]) >= 2:
            n_ra[r["message_id"]] = n_ra.get(r["message_id"], 0) + 1
        roots[r["message_id"]] = roots.get(r["message_id"], 0) + 1
    return sum(1 for v in n_ra.values() if v >= 10), max(roots.values()) if roots else 0


def main():
    res = {}
    t = S.load_real("enron", "G-train", threads="conv")
    res["enron_gtrain"] = describe(*FE.events(t)[:4])
    for spec in sys.argv[2:]:
        label, pat = spec.split("=", 1)
        runs = sorted(r for r in glob.glob(pat) if os.path.exists(os.path.join(r, "stats.json")))
        Xs, ys, RAs, sizes, st, mx, secs = [], [], [], [], [], [], []
        for r in runs:
            tab = S.load_sim(r, threads="conv")
            X, y, RA, sz, _ = FE.events(tab)
            if len(X):
                Xs.append(X)
                ys.append(y)
            RAs.extend(RA)
            sizes.extend(sz)
            s, m = storms(r)
            st.append(s)
            mx.append(m)
            secs.append(json.load(open(os.path.join(r, "stats.json")))["runtime_s"]["simulate"])
        d = describe(np.vstack(Xs) if Xs else np.zeros((0, 5)), np.concatenate(ys) if ys else np.zeros(0), RAs, sizes)
        d.update(n_runs=len(runs), storms_per_run=round(float(np.mean(st)), 3), storms_max=int(max(st or [0])),
                 largest_reply_tree_all_mail=int(max(mx or [0])), simulate_s_max=round(float(max(secs or [0])), 1))
        res[label] = d
        print(label, json.dumps({k: d[k] for k in ("reply_rate", "thread_size_max", "storms_per_run",
                                                   "largest_reply_tree_all_mail", "simulate_s_max")}), flush=True)
    open(sys.argv[1], "w").write(json.dumps(res, indent=1))
    print("wrote", sys.argv[1])


if __name__ == "__main__":
    main()
