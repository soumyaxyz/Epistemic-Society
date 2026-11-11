"""Writer grid v3, post-hoc conveyance score: does the simulator's own reader recover the facts?

Runs after the grid, on its finished outputs (results/writer_grid_v3/<label>.jsonl from
writer_grid --content sim), never inside a simulation. For every generated email the
LLM reader (simulator.slots.reader.LLMReader.conveys, the D4 reading) gets the subject
and body plus a shuffled candidate list: the facts the writer was told to convey, and
two decoy facts drawn from other skeletons' claim lists. Reported per (model, arm):

  conveyed        share of emails whose every intended fact the reader picks (the D4 gate)
  fact_recall     intended facts picked / intended facts (micro)
  decoy_rate      decoys picked / decoys offered (the reader's own false-pick rate)
  other_rate      share of emails in which the reader reports a concrete fact outside the list
                  (the reader-side view of fabrication)
  parse_fail      share of unparseable reader answers

The reader model should differ from the writer being scored, or the score is reported
with the self-reading flagged; use two readers (crossjudge) for the Tier 2 candidates.
Standard library plus the simulator package, so it runs as a client.sbatch client.

Run: python3 -m simulator.evaluation.score_conveyance --reader-label qwen3-32b --no-think \\
       --grid results/writer_grid_v3/*.jsonl --out results/writer_grid_v3_conveyance
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from simulator.evaluation.writer_grid import CLAIMS
from simulator.slots.reader import LLMReader

ASKS = ("request", "question")


def facts_of(claims: list[dict]) -> list[str]:
    return [c["text"] for c in claims if c.get("act") not in ASKS]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", type=Path, nargs="+", required=True)
    ap.add_argument("--claims-file", type=Path, default=CLAIMS)
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1/chat/completions")
    ap.add_argument("--served-name", default="pkg-sim")
    ap.add_argument("--reader-label", required=True)
    ap.add_argument("--hf-model", default=None)
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--n-decoys", type=int, default=2)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    claims = {}
    for l in a.claims_file.open(encoding="utf-8"):
        c = json.loads(l)
        if c.get("claims"):
            claims[c["skeleton_id"]] = c["claims"]
    pool = [(sid, t) for sid, cl in sorted(claims.items()) for t in facts_of(cl)]
    reader = LLMReader(a.url, a.served_name, no_think=a.no_think, max_tokens=600)

    def score(rec: dict) -> dict:
        sid = rec["skeleton_id"]
        facts = facts_of(claims.get(sid, []))
        intended = [(f"F{i}", t) for i, t in enumerate(facts)]
        rng = random.Random(f"decoy:{sid}:{rec['model']}:{rec['arm']}")
        other = [t for s, t in pool if s != sid]
        decoys = [(f"D{i}", t) for i, t in enumerate(rng.sample(other, min(a.n_decoys, len(other))))]
        if not (rec.get("text") or "").strip():
            res = {"ok": False, "missing": [c for c, _ in intended], "picked": [], "decoy_picks": [],
                   "other_facts": [], "parsed": False, "empty": True}
        else:
            res = reader.conveys(rec.get("subject") or "", rec["text"], f"{rec['model']}|{rec['arm']}|{sid}",
                                 intended, decoys)
        return {"model": rec["model"], "arm": rec["arm"], "skeleton_id": sid, "n_facts": len(intended),
                "n_decoys": len(decoys), **{k: res.get(k) for k in ("ok", "missing", "picked", "decoy_picks",
                                                                     "other_facts", "parsed", "empty")}}

    from simulator.runlog import Run

    a.out.mkdir(parents=True, exist_ok=True)
    cfg = {k: (str(v) if isinstance(v, Path) else [str(x) for x in v] if isinstance(v, list) else v)
           for k, v in vars(a).items()}
    summary, outs = {}, []
    with Run("score_conveyance", cfg, inputs=[*a.grid, a.claims_file], models=[a.hf_model] if a.hf_model else [],
             manifest_path=a.out / f"by_{a.reader_label}.manifest.json") as runlog:
        for g in a.grid:
            recs = [json.loads(l) for l in g.open(encoding="utf-8")]
            recs = [r for r in recs if r.get("content") == "sim" and r["skeleton_id"] in claims]
            with ThreadPoolExecutor(a.workers) as ex:
                rows = list(ex.map(score, recs))
            out = a.out / f"{g.stem}.by_{a.reader_label}.jsonl"
            with out.open("w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            agg = defaultdict(lambda: defaultdict(float))
            for r in rows:
                s = agg[f"{r['model']}|{r['arm']}"]
                s["n"] += 1
                s["ok"] += bool(r["ok"])
                s["facts"] += r["n_facts"]
                s["recalled"] += r["n_facts"] - len(r["missing"] or [])
                s["decoys"] += r["n_decoys"]
                s["decoy_picks"] += len(r["decoy_picks"] or [])
                s["other"] += bool(r["other_facts"])
                s["parse_fail"] += not r["parsed"] and not r.get("empty")
            for k, s in agg.items():
                summary[k] = {"n": int(s["n"]), "reader": a.reader_label,
                              "self_read": k.split("|")[0].startswith(a.reader_label),
                              "conveyed": round(s["ok"] / s["n"], 4),
                              "fact_recall": round(s["recalled"] / max(s["facts"], 1), 4),
                              "decoy_rate": round(s["decoy_picks"] / max(s["decoys"], 1), 4),
                              "other_rate": round(s["other"] / s["n"], 4),
                              "parse_fail": round(s["parse_fail"] / s["n"], 4)}
                print(k, json.dumps(summary[k]), flush=True)
            outs.append(out)
        (a.out / f"summary.by_{a.reader_label}.json").write_text(json.dumps(summary, indent=1))
        runlog.outputs, runlog.metrics = outs, summary


if __name__ == "__main__":
    main()
