"""Thread engagement fitted on Enron D_G-train (never D_G-dev): who answers a message in a conversation, and to
whom (engine v11: simulator/society/engagement.py).

Unit: a message m in a reconstructed conversation (structural.conversation_threads, the evaluation's own rule)
received by a custodian r (an observable mailbox: r's sent folder is complete, so r's replies are seen).
Outcome: r's next message in the conversation is a reply sent within REPLY_WINDOW_H of m and before the next
message r receives in it (m is what r answered).
Features of (m, r) at the time of m:
  depth          index of m in the conversation (0 = first message)
  log_rec        log(1 + recipients of m)
  participated   r had already sent a message in the conversation
  log_exposure   log(1 + conversation messages r had received before m)
  is_to          r is in To (else Cc)
Reply-all: for r's replies, whether they went to all of m's other recipients, as a function of log_rec.

Observation caveat: custodians deleted much received mail (only ~22% of their replies have a visible parent),
so exposure counts the retained messages only and is biased low; the fitted exposure slope is the corpus's.

Run: python -m calibration.fit_engagement [--out calibration/profiles/engagement_enron_gtrain.json]
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from simulator.evaluation import structural as S

REPLY_WINDOW_H = 7 * 24
FEATURES = ["depth", "log_rec", "participated", "log_exposure", "is_to"]


def events(t: S.Table):
    by = defaultdict(list)
    for r in t.rows:
        by[r["thread"]].append(r)
    X, y, RA = [], [], []
    sizes, depths = [], []
    for th, msgs in by.items():
        msgs.sort(key=lambda r: r["t"])
        sizes.append(len(msgs))
        sent = defaultdict(list)   # person -> times they sent in the thread
        for m in msgs:
            sent[m["sender"]].append((m["t"], m))
        received = defaultdict(list)  # custodian -> messages received in the thread, in order
        for i, m in enumerate(msgs):
            for r in set(m["to"]) | set(m["cc"]):
                if r in t.observable and r != m["sender"]:
                    received[r].append((i, m))
        for r, recs in received.items():
            mine = sent.get(r, [])
            for j, (i, m) in enumerate(recs):
                nxt = recs[j + 1][1]["t"] if j + 1 < len(recs) else float("inf")
                part = any(ts < m["t"] for ts, _ in mine)
                ans = [x for ts, x in mine if m["t"] < ts <= min(m["t"] + REPLY_WINDOW_H * 3600, nxt)
                       and x["status"] == "reply"]
                n_rec = len(set(m["to"]) | set(m["cc"]))
                X.append([i, math.log1p(n_rec), float(part), math.log1p(j), float(r in m["to"])])
                y.append(1.0 if ans else 0.0)
                if ans:
                    others = (set(m["to"]) | set(m["cc"]) | {m["sender"]}) - {r}
                    got = set(ans[0]["to"]) | set(ans[0]["cc"])
                    if len(others) >= 2:
                        RA.append((math.log1p(n_rec), float(others <= got | {r})))
                if ans:
                    depths.append(i + 1)
    return np.array(X), np.array(y), RA, sizes, depths


def logistic(X, y, l2=1e-3, iters=200):
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=1.0 / max(l2, 1e-9), max_iter=iters)
    m.fit(X, y)
    return float(m.intercept_[0]), [float(c) for c in m.coef_[0]]


def ccdf(xs, points):
    xs = np.asarray(xs)
    return {str(p): round(float((xs >= p).mean()), 5) for p in points}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m calibration.fit_engagement")
    ap.add_argument("--out", type=Path, default=Path("calibration/profiles/engagement_enron_gtrain.json"))
    a = ap.parse_args(argv)
    t = S.load_real("enron", "G-train", threads="conv")
    X, y, RA, sizes, depths = events(t)
    b0, b = logistic(X, y)
    ra = np.array(RA)
    rb0, rb = logistic(ra[:, :1], ra[:, 1]) if len(ra) > 50 else (0.0, [0.0])
    # reply rate by depth and by recipient-count band (descriptives for validation)
    by_depth = {str(d): round(float(y[(X[:, 0] == d)].mean()), 4) for d in range(0, 8) if (X[:, 0] == d).sum() >= 30}
    bands = [(0, 1), (2, 3), (4, 9), (10, 29), (30, 10 ** 6)]
    nrec = np.expm1(X[:, 1]).round()
    by_rec = {f"{lo}-{hi}": round(float(y[(nrec >= lo) & (nrec <= hi)].mean()), 4) for lo, hi in bands
              if ((nrec >= lo) & (nrec <= hi)).sum() >= 30}
    ra_n = np.expm1(ra[:, 0]).round() if len(ra) else np.array([])
    ra_by = {f"{lo}-{hi}": round(float(ra[(ra_n >= lo) & (ra_n <= hi), 1].mean()), 4) for lo, hi in bands
             if len(ra) and ((ra_n >= lo) & (ra_n <= hi)).sum() >= 20}
    out = {"name": "engagement_enron_gtrain", "split": "G-train (core window, physically de-duplicated)",
           "unit": "message x custodian recipient in reconstructed conversations",
           "n_events": int(len(y)), "reply_rate": round(float(y.mean()), 5),
           "reply": {"intercept": round(b0, 5), "coef": dict(zip(FEATURES, [round(c, 5) for c in b]))},
           "reply_all": {"intercept": round(rb0, 5), "coef": {"log_rec": round(rb[0], 5)}, "n": int(len(ra))},
           "descriptives": {"reply_rate_by_depth": by_depth, "reply_rate_by_recipients": by_rec,
                            "reply_all_share_by_recipients": ra_by,
                            "thread_size_ccdf": ccdf(sizes, [2, 3, 5, 10, 20, 50, 100]),
                            "thread_size_max": int(max(sizes)), "n_threads": len(sizes)},
           "observation_caveat": "received mail partly deleted by custodians: exposure counts retained messages"}
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("n_events", "reply_rate", "reply", "reply_all")}, indent=1))
    print(json.dumps(out["descriptives"], indent=1))


if __name__ == "__main__":
    main()
