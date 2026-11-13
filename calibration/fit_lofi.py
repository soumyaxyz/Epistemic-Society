"""Low-fidelity agent calibration (D_G-train core only).

Enron observes 147 custodians; everyone else (colleagues outside the
custodian set, counterparties, vendors, family, lists) is visible only
through custodian mailboxes. That is exactly what a low-fidelity agent of
the simulator is, so its parameters come from the same view:

  reply model     custodian-sent mail to a non-custodian To/Cc recipient B:
                  did B reply in-thread to the sender within 7 days (the
                  reply lands in the custodian's inbox, so it is observed)?
                  Logistic on is_to, q, log(1+n_recipients), internal
                  (B at enron.com), status (reply / forward).
  latency         hours from that message to B's reply (quantiles).
  inbound         non-custodian senders: messages per sender per 30-day
                  window (sorted quantiles), status mix, To count, Cc share
                  and count, 7x24 send shape, and the ratio of their new
                  messages to custodian-sent messages.

Run: python -m calibration.fit_lofi   (writes calibration/profiles/enron_v1_lofi.json)
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from simulator.evaluation import structural as S

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "calibration/profiles/enron_v1_lofi.json"
INTERNAL = "@enron.com"
QS = [round(x, 3) for x in np.linspace(0, 1, 41)]


def reply_rows(t: S.Table) -> tuple[list[dict], list[float]]:
    by_thread = defaultdict(list)
    for r in t.rows:
        by_thread[r["thread"]].append(r)
    rows, lat = [], []
    for th in by_thread.values():
        for i, r in enumerate(th):
            if not r["custodian"]:
                continue
            rec = r["to"] + r["cc"]
            if not 1 <= len(rec) <= S.MAX_RECIPIENTS or r["n_words"] < 3:
                continue
            for b in dict.fromkeys(rec):
                if b in t.observable or b == r["sender"]:
                    continue
                y = 0
                for x in th[i + 1:]:
                    if x["t"] - r["t"] > S.REPLY_WINDOW_S:
                        break
                    if x["t"] > r["t"] and x["sender"] == b and r["sender"] in (x["to"] + x["cc"]):
                        y = 1
                        lat.append((x["t"] - r["t"]) / 3600.0)
                        break
                rows.append({"is_to": float(b in r["to"]), "q": float(bool(r.get("q"))),
                             "log_n_rec": math.log1p(len(rec)), "internal": float(b.endswith(INTERNAL)),
                             "status_reply": float(r["status"] == "reply"),
                             "status_forward": float(r["status"] == "forward"), "y": y})
    return rows, lat


def fit_reply(rows: list[dict]) -> dict:
    from sklearn.linear_model import LogisticRegression
    names = ["is_to", "q", "log_n_rec", "internal", "status_reply", "status_forward"]
    X = np.array([[r[k] for k in names] for r in rows])
    y = np.array([r["y"] for r in rows])
    m = LogisticRegression(max_iter=2000, C=1.0).fit(X, y)
    return {"intercept": round(float(m.intercept_[0]), 4),
            "weights": {k: round(float(w), 4) for k, w in zip(names, m.coef_[0])},
            "rate": round(float(y.mean()), 4), "n": int(len(y)),
            "rate_to": round(float(y[X[:, 0] == 1].mean()), 4), "rate_cc": round(float(y[X[:, 0] == 0].mean()), 4)}


def inbound(t: S.Table) -> dict:
    nc = [r for r in t.rows if not r["custodian"]]
    sent = sum(r["custodian"] for r in t.rows)
    vol = []
    for rows in S.windows(t).values():
        vol.extend(Counter(r["sender"] for r in rows if not r["custodian"]).values())
    vol = np.sort(np.array(vol, dtype=float))
    to = Counter(min(len(r["to"]), 10) for r in nc if r["to"])
    n_to = sum(to.values())
    cc = [r for r in nc if r["cc"]]
    ncc = Counter(min(len(r["cc"]), 5) for r in cc)
    how = np.zeros(168)
    for r in nc:
        how[r["weekday"] * 24 + r["hour"]] += 1
    how = how / how.mean()
    status = Counter(r["status"] for r in nc)
    new = status["new"]
    return {"messages": len(nc), "custodian_sent": sent,
            "new_per_custodian_sent": round(new / max(sent, 1), 4),
            "all_per_custodian_sent": round(len(nc) / max(sent, 1), 4),
            "status_mix": {k: round(v / len(nc), 4) for k, v in status.items()},
            "internal_sender_share": round(float(np.mean([r["sender"].endswith(INTERNAL) for r in nc])), 4),
            "volume_per_window_quantiles": [round(float(np.quantile(vol, q)), 2) for q in QS],
            "volume_per_window_mean": round(float(vol.mean()), 3),
            "n_to_dist": [round(to[k] / n_to, 4) for k in range(1, 11)],
            "cc_share": round(len(cc) / max(len(nc), 1), 4),
            "n_cc_dist": [round(ncc[k] / max(len(cc), 1), 4) for k in range(1, 6)],
            "weekly_shape": [[round(float(x), 4) for x in how[d * 24:(d + 1) * 24]] for d in range(7)]}


def main() -> None:
    import argparse
    from simulator.runlog import Run
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="enron_v1_lofi", help="profile name; written to calibration/profiles/<name>.json")
    a = ap.parse_args()
    out = OUT.with_name(f"{a.name}.json")
    with Run("fit_lofi", {"split": "G-train", "window": list(S.CORE_WINDOWS[("enron", "G-train")]), "name": a.name},
             manifest_path=out.with_suffix(".manifest.json"), index=False) as run:
        t = S.load_real("enron", "G-train")
        rows, lat = reply_rows(t)
        prof = {"name": a.name, "version": 1, "source": t.source,
                "reply": fit_reply(rows),
                "latency_h_quantiles": [round(float(np.quantile(lat, q)), 4) for q in QS],
                "quantile_levels": QS, "inbound": inbound(t)}
        out.write_text(json.dumps(prof, indent=1))
        run.outputs = [out]
        run.metrics = {"reply_rate": prof["reply"]["rate"], "n": prof["reply"]["n"],
                       "latency_p50_h": float(np.median(lat)),
                       "new_per_custodian_sent": prof["inbound"]["new_per_custodian_sent"]}
    print(json.dumps(run.metrics))


if __name__ == "__main__":
    main()
