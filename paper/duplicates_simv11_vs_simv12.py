"""Cross-sender duplicate rates, sim-v1.1 vs sim-v1.2 (the paper's duplicate-rate numbers).
Reads the `duplicates` block of each run's stats.json (written by simulator.generate) and records the
generating commit from the run's manifest.
  python paper/duplicates_simv11_vs_simv12.py OUT.json sim-v1.1=RUN_DIR sim-v1.2=RUN_DIR
Runs: meridian_2001, seed 0, rule mode (template writer, identity reader), --calibration enron_v3
--archetypes sampled, generated from the worktrees at each tag."""
import json
import sys
from pathlib import Path

sys.path.insert(0, ".")
from simulator.runlog import Run  # noqa: E402

out = Path(sys.argv[1])
runs = dict(a.split("=", 1) for a in sys.argv[2:])
with Run("duplicates_simv11_vs_simv12", {"runs": runs}, inputs=[Path(d) / "stats.json" for d in runs.values()],
         manifest_path=out.with_suffix(".manifest.json"), index=False) as run:
    res = {"definition": "simulator/tracking/corpus.py: human senders' emails, own text (quotes cut, whitespace "
                         "normalized); exact = identical to an email from a different sender; near = word 5-gram "
                         "Jaccard >= 0.9 with an email from a different sender (includes exact); rates over the "
                         "human-sent emails of the run",
           "scenario": "meridian_2001", "seed": 0, "versions": {}}
    for tag, d in runs.items():
        st = json.loads((Path(d) / "stats.json").read_text())
        man = json.loads((Path(d) / "manifest.json").read_text())
        res["versions"][tag] = {"run": d, "generator_commit": man["code"]["commit"], "command": man["command"],
                                "duplicates": st["duplicates"]}
    v = res["versions"]
    if {"sim-v1.1", "sim-v1.2"} <= set(v):
        a, b = v["sim-v1.1"]["duplicates"], v["sim-v1.2"]["duplicates"]
        res["change"] = {"exact_rate": [a["exact_rate"], b["exact_rate"]], "near_rate": [a["near_rate"], b["near_rate"]]}
    out.write_text(json.dumps(res, indent=1))
    run.outputs = [out]
    run.metrics = res.get("change", {})
print(json.dumps(res.get("change"), indent=1))
