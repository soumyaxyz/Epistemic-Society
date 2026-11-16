"""Run generation jobs (tab-separated: out, scenario, seed, behavior, override or -) four at a time."""
import os
import subprocess
import sys
from multiprocessing import Pool

PY = os.path.expanduser("~/miniconda3/envs/pkg-sim/bin/python")


def run(line: str) -> str:
    out, scen, seed, beh, ov = line.rstrip("\n").split("\t")
    if os.path.exists(os.path.join(out, "stats.json")):
        return ""
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cmd = [PY, "simulator/generate.py", scen, "--seed", seed, "--out", out, "--no-index", "--calibration",
           "enron_v6", "--archetypes", "sampled", "--behavior", beh]
    if ov != "-":
        cmd += ["--society-override", ov]
    with open(out + ".log", "w") as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        return f"FAIL {out}"
    if not out.endswith("s1000"):  # keep full logs for audits on seed 1000 only
        for f in HEAVY:
            p = os.path.join(out, "answer_key", f)
            if os.path.exists(p):
                os.remove(p)
    return ""


HEAVY = ("snapshots.jsonl", "events.jsonl", "provenance.json", "knowledge.jsonl", "audit.jsonl", "reads.jsonl",
         "world.json", "observability.json")


if __name__ == "__main__":
    jobs = [l for l in open(sys.argv[1]) if l.strip()]
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as p:
        for i, msg in enumerate(p.imap_unordered(run, jobs, chunksize=1)):
            if msg:
                print(msg, flush=True)
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(jobs)} done", flush=True)
    print("generation done", flush=True)
