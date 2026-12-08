"""Copy and rare-sequence audit of the writer-grid outputs.

Reuses simulator.evaluation.copy_audit with the generated side replaced by
results/writer_grid/*.jsonl. Each row's condition is "<model>|<arm>", so the
per-condition table compares every arm against that model's base arm (the
no-exposure control). The retrieval surface ("rag") is what the rag and
combined arms insert into the prompt; "lora" is the adapter training set.

    python -m simulator.evaluation.copy_audit_writer_grid [out.json] [--no-apache] [--grid-dir DIR]

--grid-dir reads another directory of <model>.jsonl rows, e.g. simulation runs converted by
simulator.evaluation.rundir_to_jsonl.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

from simulator.evaluation import copy_audit
from simulator.runlog import Run

ROOT = copy_audit.ROOT
GRID = ROOT / "results/writer_grid"


def load_writer_grid(grid: Path | None = None) -> list[dict]:
    rows = []
    for path in sorted((grid or GRID).glob("*.jsonl")):
        if path.name.endswith(".prerepair.jsonl"):
            continue
        model = path.stem
        with path.open(encoding="utf-8") as f:
            for i, line in enumerate(f):
                d = json.loads(line)
                if d.get("text"):
                    rows.append({"file": path.name, "row": i,
                                 "condition": f"{model}|{d.get('arm')}", "text": d["text"]})
    return rows


def summarize(out: dict) -> dict:
    """Per-arm rates pooled over models, per surface."""
    table = {}
    for surface, s in out["surfaces"].items():
        pooled = defaultdict(lambda: {"records": 0, "exact": 0, "rare": 0})
        for cond, c in s["by_condition"].items():
            arm = cond.split("|", 1)[1]
            for k in ("records", "exact", "rare"):
                pooled[arm][k] += c[k]
        table[surface] = {arm: {**c, "exact_rate": c["exact"] / max(c["records"], 1),
                                "rare_rate": c["rare"] / max(c["records"], 1)}
                          for arm, c in sorted(pooled.items())}
    return table


def main() -> None:
    argv = sys.argv[1:]
    include_apache = "--no-apache" not in argv
    grid = GRID
    if "--grid-dir" in argv:
        i = argv.index("--grid-dir")
        grid = Path(argv[i + 1])
        del argv[i:i + 2]
    paths = [a for a in argv if not a.startswith("--")]
    out_path = Path(paths[0]) if paths else ROOT / "results/copy_audit_writer_grid.json"
    inputs = [str(p) for p in sorted(grid.glob("*.jsonl")) if not p.name.endswith(".prerepair.jsonl")]
    with Run("copy_audit_writer_grid",
             config={"ngram": copy_audit.N, "rare_max": copy_audit.RARE_MAX, "include_apache": include_apache,
                     "grid_dir": str(grid)},
             inputs=inputs, models={},
             manifest_path=str(out_path.with_suffix(".manifest.json"))) as run:
        copy_audit.load_generated = lambda: load_writer_grid(grid)
        out = copy_audit.audit(include_apache)
        for s in out["surfaces"].values():
            s.pop("exact_match_detail", None)
        out["by_arm"] = summarize(out)
        out_path.write_text(json.dumps(out, indent=1))
        run.metrics = out["by_arm"]
    print(json.dumps(out["by_arm"], indent=1))


if __name__ == "__main__":
    main()
