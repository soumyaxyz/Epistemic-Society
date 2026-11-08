"""Export the Enron decision instances as Laya fine-tuning rows.

Row format (laya.train.read_jsonl): {"state": ..., "questions": {...}, "expected": {...}}.
Two typed questions per instance, both from the policy factorization:
  replied  (noul)  pi_respond -- reply to the sender within 7 days?
  latency  (score) pi_delay   -- only on replied instances: <1h, 1-4h, 4-24h, 1-7 days
The state is exactly what decision_models.laya_state shows at evaluation time,
so fine-tuned and zero-shot Laya see identical inputs.

G-train is split once, deterministically: the last --holdout rows become
G-train-cal (decision format, natural reply rate), used only to recalibrate a
fine-tuned model; the rest is the fine-tuning set, optionally rebalanced by
upsampling replied instances to --balance (fraction of positives).

Run: python -m calibration.export_laya [--holdout 4000] [--balance 0.25]
Writes calibration/decisions/G-train-cal.jsonl and
calibration/decisions/laya/{ft-<tag>.jsonl, G-dev.jsonl}.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from simulator.evaluation.decision_models import DATA, QUESTION, laya_state, load

LATENCY_Q = {"latency": {"type": "score", "instructions": "How long after receiving this email does the recipient reply?",
                         "criteria": ["under 1 hour", "1 to 4 hours", "4 to 24 hours", "1 to 7 days"]}}
OUT = DATA / "laya"


def bucket(h: float) -> int:
    return 0 if h < 1 else 1 if h < 4 else 2 if h < 24 else 3


def row(r: dict) -> dict:
    q, exp = dict(QUESTION), {"replied": bool(r["replied"])}
    if r["replied"]:
        q.update(LATENCY_Q)
        exp["latency"] = bucket(r["latency_h"])
    return {"state": laya_state(r), "questions": q, "expected": exp}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", type=int, default=4000)
    ap.add_argument("--balance", type=float, default=0.0, help="target positive fraction via upsampling; 0 = natural")
    a = ap.parse_args()
    rng = random.Random(0)
    OUT.mkdir(parents=True, exist_ok=True)
    train = load("G-train")
    ft, cal = train[: -a.holdout], train[-a.holdout:]
    with (DATA / "G-train-cal.jsonl").open("w", encoding="utf-8") as f:
        for r in cal:
            f.write(json.dumps(r) + "\n")
    if a.balance > 0:
        pos = [r for r in ft if r["replied"]]
        neg = [r for r in ft if not r["replied"]]
        need = int(a.balance * len(neg) / (1 - a.balance))
        ft = neg + [rng.choice(pos) for _ in range(need)]
        rng.shuffle(ft)
    tag = f"bal{int(a.balance * 100)}" if a.balance > 0 else "natural"
    for name, rows in ((f"ft-{tag}", ft), ("G-dev", load("G-dev"))):
        with (OUT / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(row(r)) + "\n")
        print(f"{name}: {len(rows)} rows, reply rate {sum(r['replied'] for r in rows)/len(rows):.3f}")
    print(f"G-train-cal: {len(cal)} rows (natural rate {sum(r['replied'] for r in cal)/len(cal):.3f})")


if __name__ == "__main__":
    main()
