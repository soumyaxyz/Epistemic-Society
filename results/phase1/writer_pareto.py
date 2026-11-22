"""Writer selection table and Pareto frontier over all Phase 1 backends (engine-v11, academic_va_2026_staffed).

Axes (direction):
  realism      copy-filtered text-auditor Delta on the engine-matched grid arm (results/phase1/realism_filtered.json),
               95% paired skeleton bootstrap; lower is better (0 = indistinguishable; < 0 is a cross-validation
               artifact of near-identical classes and is read as 0)
  copy         share of grid outputs that near-copy the paired real email (difflib ratio >= .8); lower is better
  fab_draft    first-draft fabrication: share of LLM acts whose first draft the deterministic send-time judge
               flags with an invented point (label ii), Phase 1 runs (results/phase1/repair_burden.json); lower
  fab_grid     closed-world judge fabrication (unauthorized / (stated + unauthorized) points) on the grid's
               engine-matched cell (Qwen3-32B judge); lower; optional until the judge has run
  fallback     share of LLM acts that end in the certified template (repair burden); lower
  conveyance   intended claims understood by the reader (Phase 1 ledger); higher
  cost         RTX-equivalent GPU-hours for 3 seeds x 35 days (Phase 1 ledger); lower
Post-validation epistemic validity (UAR, emails committed after a failed check) is 0 for every backend and does not
discriminate. Visible defects (wrong sign-off name, prompt echo, invented headers, exact duplicates) are reported and
used as a gate in the 'defect-gated' frontier; a wrong sign-off name is repairable by a deterministic sign-off.

  python results/phase1/writer_pareto.py [--cw-dir DIR] --out results/phase1/writer_pareto.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

AXES = [("realism", -1), ("fab_draft", -1), ("fallback", -1), ("conveyance", 1), ("cost", -1)]
DEFECT_MAX = 0.01  # base models sit at <= 0.9% wrong sign-off / 1.1% duplicates; adapters at 15-27% / up to 12%


def dominates(a: dict, b: dict, axes) -> bool:
    ge = all((a[k] * s) >= (b[k] * s) for k, s in axes)
    gt = any((a[k] * s) > (b[k] * s) for k, s in axes)
    return ge and gt


def frontier(rows: dict, axes) -> list[str]:
    return sorted(k for k in rows if not any(dominates(rows[j], rows[k], axes) for j in rows if j != k))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cw-dir", default=None, help="closed-world judge outputs of the v3 grid (*.cw.jsonl)")
    ap.add_argument("--out", type=Path, default=Path("results/phase1/writer_pareto.json"))
    ap.add_argument("--ledger", type=Path, default=Path("results/phase1/ledger.json"), help="Phase 1 ledger (collect.py)")
    ap.add_argument("--repair", type=Path, default=Path("results/phase1/repair_burden.json"), help="repair_burden.py output")
    a = ap.parse_args()
    led = json.loads(a.ledger.read_text())["backends"]
    rb = json.loads(a.repair.read_text())["backends"]
    rf = json.loads(Path("results/phase1/realism_filtered.json").read_text())["cells"]
    by_backend = {v["backend"]: (k, v) for k, v in rf.items()}
    cw = None
    if a.cw_dir:
        from simulator.evaluation.score_writer_grid import closed_world
        cw = closed_world(Path(a.cw_dir))
    rows = {}
    for b, v in led.items():
        if b.endswith("_h100") or b not in rb or b not in by_backend:
            continue
        q, cell, r = v["quality"], *by_backend[b]
        row = {"kind": "full fine-tune" if b.endswith("-simfull") else "LoRA" if b.endswith("-simlora") else "base",
               "grid_cell": cell, "realism": max(r["delta_filtered"], 0.0), "realism_raw": r["delta_filtered"],
               "realism_ci": r["delta_filtered_ci"], "realism_unfiltered": r["delta"], "copy": r["near_copy_share"],
               "fab_draft": rb[b]["first_draft"]["fabrication"], "leak_draft": rb[b]["first_draft"]["leak"],
               "first_pass": rb[b]["first_pass"], "regenerated": rb[b]["regenerated"], "fallback": rb[b]["fallback"],
               "conveyance": q["intended_conveyed"], "cost": v["rtx_equiv_hours"],
               "usd": [v["usd_est_low"], v["usd_est_high"]], "uar": q["uar"],
               "committed_with_failed_check": q["committed_with_failed_check"],
               "wrong_signoff": q["wrong_signoff_name"], "prompt_echo": q["prompt_echo"],
               "invented_headers": q["invented_headers"], "exact_dup": q["exact_dup_rate"], "words": q["words_median"]}
        if cw is not None and cell in cw and cw[cell]["n_judged"]:
            row["fab_grid"] = cw[cell]["fabrication"]
        row["defect_free"] = all(row[k] <= DEFECT_MAX for k in ("wrong_signoff", "prompt_echo", "invented_headers"))
        rows[b] = row
    axes = AXES + ([("fab_grid", -1)] if all("fab_grid" in r for r in rows.values()) else [])
    gated = {k: r for k, r in rows.items() if r["defect_free"]}
    out = {"axes": [k for k, _ in axes], "defect_max": DEFECT_MAX, "rows": rows,
           "frontier_all": frontier(rows, axes), "frontier_defect_gated": frontier(gated, axes),
           "frontier_realism_cost": frontier(rows, [("realism", -1), ("cost", -1)]),
           "frontier_realism_cost_gated": frontier(gated, [("realism", -1), ("cost", -1)]),
           "controls": ({k: v for k, v in cw.items() if k.startswith("real|")} if cw else None)}
    a.out.write_text(json.dumps(out, indent=1))
    cols = ["kind", "realism_raw", "copy", "fab_draft"] + (["fab_grid"] if "fab_grid" in out["axes"] else []) + \
           ["fallback", "conveyance", "cost", "wrong_signoff", "exact_dup"]
    print(f"{'backend':26s} " + " ".join(f"{c[:10]:>10s}" for c in cols) + "  frontier")
    for b in sorted(rows, key=lambda k: rows[k]["realism_raw"]):
        r = rows[b]
        tag = ("ALL " if b in out["frontier_all"] else "    ") + ("GATED" if b in out["frontier_defect_gated"] else "")
        print(f"{b:26s} " + " ".join(f"{r[c]:>10}" if isinstance(r[c], str) else f"{r[c]:10.3f}" for c in cols) + "  " + tag)
    for k in ("frontier_all", "frontier_defect_gated", "frontier_realism_cost", "frontier_realism_cost_gated"):
        print(k, out[k])


if __name__ == "__main__":
    main()
