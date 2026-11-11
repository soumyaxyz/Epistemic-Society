"""Export the Enron decision instances as Laya fine-tuning rows.

Row format (laya.train.read_jsonl): {"state": ..., "questions": {...}, "expected": {...}}.
Two typed questions per instance, both from the policy factorization:
  replied  (noul)  pi_respond -- reply to the sender within 7 days?
  latency  (score) pi_delay   -- only on replied instances: <1h, 1-4h, 4-24h, 1-7 days
The state is exactly what decision_models.laya_state shows at evaluation time,
so fine-tuned and zero-shot Laya see identical inputs.

Run: python -m calibration.export_laya
"""

from __future__ import annotations

import json
from pathlib import Path

from simulator.evaluation.decision_models import QUESTION, laya_state, load

LATENCY_Q = {"latency": {"type": "score", "instructions": "How long after receiving this email does the recipient reply?",
                         "criteria": ["under 1 hour", "1 to 4 hours", "4 to 24 hours", "1 to 7 days"]}}
OUT = Path("calibration/decisions/laya")


def bucket(h: float) -> int:
    return 0 if h < 1 else 1 if h < 4 else 2 if h < 24 else 3


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for split in ("G-train", "G-dev"):
        n = 0
        with (OUT / f"{split}.jsonl").open("w", encoding="utf-8") as f:
            for r in load(split):
                q, exp = dict(QUESTION), {"replied": bool(r["replied"])}
                if r["replied"]:
                    q.update(LATENCY_Q)
                    exp["latency"] = bucket(r["latency_h"])
                f.write(json.dumps({"state": laya_state(r), "questions": q, "expected": exp}) + "\n")
                n += 1
        print(f"{split}: {n} rows -> {OUT / (split + '.jsonl')}")


if __name__ == "__main__":
    main()
