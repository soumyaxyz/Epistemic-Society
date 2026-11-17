"""Repair burden and first-draft fabrication of each Phase 1 writer, from the send-time audit log of its runs.

For every act an LLM wrote (answer_key/audit.jsonl): did the first draft pass, was it regenerated, or did it end in
the certified template; and what did the send-time check flag on the FIRST draft: (i) leak, (ii) fabrication,
(iii) a point the sender holds but the act did not authorize. Phase 1 ran the deterministic rule judge (no
--audit-url), the same judge for every backend, so the rates compare across writers.

  python results/phase1/repair_burden.py RUNS_DIR [--out results/phase1/repair_burden.json]
  (RUNS_DIR/<backend>/seed<s>/answer_key/audit.jsonl)
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def burden(backend_dir: Path) -> dict | None:
    oc, c, n = Counter(), Counter(), 0
    for p in sorted(backend_dir.glob("seed*/answer_key/audit.jsonl")):
        for line in p.open(encoding="utf-8"):
            a = json.loads(line)
            at = a.get("attempts", [])
            ws = [t for t in at if t.get("writer") == "llm"]
            if not ws:
                continue
            n += 1
            if a["outcome"] == "committed" and len(at) == 1:
                oc["first"] += 1
            elif a["outcome"] == "committed" and at[-1].get("writer") == "llm":
                oc["regen"] += 1
            else:
                oc["fallback"] += 1
            labs = set(ws[0].get("sendtime_labels") or [])
            c["leak"] += "i" in labs
            c["fabrication"] += "ii" in labs
            c["unauth_supported"] += "iii" in labs
            for t in ws:
                c["drafts"] += 1
                c["drafts_failed"] += not t.get("ok", True)
    if not n:
        return None
    return {"llm_acts": n, "first_pass": round(oc["first"] / n, 4), "regenerated": round(oc["regen"] / n, 4),
            "fallback": round(oc["fallback"] / n, 4), "drafts_per_act": round(c["drafts"] / n, 3),
            "failed_draft_rate": round(c["drafts_failed"] / max(c["drafts"], 1), 4),
            "first_draft": {k: round(c[k] / n, 4) for k in ("leak", "fabrication", "unauth_supported")}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/phase1/repair_burden.json"))
    a = ap.parse_args()
    out = {}
    for d in sorted(p for p in a.runs.iterdir() if p.is_dir() and not p.name.endswith("_h100")):
        r = burden(d)
        if r:
            out[d.name] = r
            f = r["first_draft"]
            print(f"{d.name:26s} first {r['first_pass']:.3f} regen {r['regenerated']:.3f} fallback {r['fallback']:.3f} "
                  f"| first draft: fabrication {f['fabrication']:.3f} leak {f['leak']:.3f} unauthorized {f['unauth_supported']:.3f}")
    a.out.write_text(json.dumps({"source": "Phase 1 answer_key/audit.jsonl; send-time judge = deterministic rule judge "
                                           "(no --audit-url), the same for every backend", "backends": out}, indent=1))


if __name__ == "__main__":
    main()
