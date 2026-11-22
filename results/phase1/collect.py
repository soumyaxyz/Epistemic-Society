"""Phase 1 ledger: one row per writer backend (and per hardware-reference rerun), quality and cost kept apart.

usage: ES_REMOTE_HOST=host ES_REMOTE_BASE=/path/to/checkout python results/phase1/collect.py [--fetch]
(run from the repo root; the jobs ran under Slurm on ES_REMOTE_HOST; --fetch rsyncs the runs first)

Per job, measured (never replaced): hardware (partition, GPU type, GPUs), wall time, GPU-hours, requests, prompt and
generated tokens, generated tokens per second, estimated money from results/phase1/prices.json (a range: Spot to
on-demand list price; the institution's actual charge is not visible). Per backend, quality from results/exp13/smoke_check.py
over its seeds. Normalized compute (RTX PRO 6000-equivalent hours) only for jobs on other hardware, from paired
reference reruns (label + "_h100") at the nearest model size; the band spans all reference ratios and the column
is marked approximate. Selection uses observed quality against actual cost; the normalized column compares
computational efficiency only.
"""
import argparse
import json
import os
import re
import statistics as st
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "results/exp13"))
import smoke_check  # noqa: E402

REMOTE = os.environ.get("ES_REMOTE_HOST", "")
B = os.environ.get("ES_REMOTE_BASE", "")
# ES_PHASE1_DIR: the matrix being collected (phase1_v11 = engine-v11, phase1_rc1 = v1.0-rc1); ES_PHASE1_MINJOB: its
# first job id, so a failed rerun never falls back to an older engine's job. Hardware references (label + "_h100")
# measure GPUs, not the engine, and stay in phase1_v11.
RUNDIR = os.environ.get("ES_PHASE1_DIR", "phase1_v11")
MINJOB = int(os.environ.get("ES_PHASE1_MINJOB", "0"))
LOCAL_ROOT = Path(os.environ.get("ES_RUNS", "runs"))
LOCAL = LOCAL_ROOT / RUNDIR
OUT = ROOT / "results/phase1"
LEDGER = OUT / ("ledger.json" if RUNDIR == "phase1_v11" else f"ledger_{RUNDIR.removeprefix('phase1_')}.json")
GPU_OF = {"rtxp6000": "rtx-pro-6000", "h100": "h100-80gb"}
SIZE = re.compile(r"(\d+(?:\.\d+)?)b")
PHI4_B = 14.0


def ssh(cmd: str) -> str:
    r = subprocess.run(["ssh", REMOTE, cmd], capture_output=True, text=True, timeout=300)
    return "\n".join(l for l in r.stdout.splitlines() if not re.search(r"warning:|quantum|store now", l, re.I))


def secs(t: str) -> int:
    d, _, hms = t.rpartition("-")
    h, m, s = (int(x) for x in hms.split(":"))
    return (int(d) if d else 0) * 86400 + h * 3600 + m * 60 + s


def size_b(label: str) -> float:
    if label.startswith("phi-4"):
        return PHI4_B
    m = SIZE.search(label)
    return float(m.group(1)) if m else float("nan")


def rundir(label: str) -> str:
    return "phase1_v11" if label.endswith("_h100") else RUNDIR


def jobs() -> dict:
    """The last COMPLETED job per p1-* name (pilot and resubmissions superseded)."""
    rows = ssh("sacct -u $USER -X -S 2026-11-15 -n -P -o JobID,JobName%60,Partition,Elapsed,AllocTRES%80,NodeList,State")
    best = {}
    for r in rows.splitlines():
        f = r.split("|")
        if len(f) < 7 or not f[1].startswith("p1-") or f[6] != "COMPLETED":
            continue
        label = f[1][3:]
        if not label.endswith("_h100") and int(f[0]) < MINJOB:
            continue
        if label not in best or int(f[0]) > int(best[label]["job"]):
            gpus = int(re.search(r"gres/gpu=(\d+)", f[4]).group(1)) if "gres/gpu" in f[4] else 1
            gpu = next((v for k, v in GPU_OF.items() if f[2].startswith(k)), f[2])
            best[label] = {"job": f[0], "partition": f[2], "gpu_type": gpu, "gpus": gpus, "node": f[5],
                           "wall_s": secs(f[3])}
    return best


def metrics(label: str) -> dict:
    txt = ssh(f"cat {B}/results/{rundir(label)}/{label}/metrics.txt")  # login shell is csh: no 2>/dev/null
    g = lambda k: sum(float(x) for x in re.findall(rf"^vllm:{k}\S*\s+(\S+)$", txt, re.M))  # noqa: E731
    return {"prompt_tokens": g("prompt_tokens_total"), "generated_tokens": g("generation_tokens_total"),
            "requests": g("request_success_total"),
            "length_stops": sum(float(x) for x in re.findall(r'finished_reason="length"[^}]*}\s+(\S+)', txt))}


def quality(label: str) -> dict | None:
    seeds = sorted((LOCAL / label).glob("seed*/stats.json"))
    if not seeds:
        return None
    cs = [smoke_check.check(p.parent) for p in seeds]
    m = lambda f: round(st.mean(f(c) for c in cs), 4)  # noqa: E731
    return {"seeds": len(cs), "uar": max(c["uar"]["uar"] for c in cs),
            "committed_with_failed_check": sum(c["sendtime_audit"]["committed_with_failed_check"] for c in cs),
            "fallback_share": m(lambda c: c["llm_to_template_fallbacks"] / max(1, c["sendtime_audit"]["acts_checked"])),
            "intended_conveyed": m(lambda c: c["reading"]["intended_conveyed"] or 0),
            "parent_missing": sum(c["provenance"]["parent_missing"] for c in cs),
            "sent_inside_own_duty": sum(sum(c["availability"]["emails_sent_inside_own_duty"].values()) for c in cs),
            "words_median": m(lambda c: c["text"]["words_median"]),
            "exact_dup_rate": m(lambda c: c["duplicates"]["exact_rate"]),
            **{k: m(lambda c, k=k: c["writer_defects"][k]) for k in
               ("prompt_echo", "invented_headers", "wrong_signoff_name", "numeric_tuple")},
            "llm_messages": sum(c["writer_defects"]["llm_messages"] for c in cs),
            "thread_max": max(c["thread_max"] for c in cs), "emails_mean": m(lambda c: c["emails"])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true")
    a = ap.parse_args()
    prices = json.loads((OUT / "prices.json").read_text())
    js = jobs()
    if a.fetch:
        for d in {rundir(x) for x in js}:
            (LOCAL_ROOT / d).mkdir(parents=True, exist_ok=True)
        for label in js:
            subprocess.run(["rsync", "-az", "--exclude", "*.cache.jsonl", "--exclude", "snapshots.jsonl",
                            "--exclude", "events.jsonl", f"{REMOTE}:{B}/results/{rundir(label)}/{label}", str(LOCAL_ROOT / rundir(label))],
                           capture_output=True, timeout=1800)
    rows = {}
    for label, j in sorted(js.items()):
        mt = metrics(label)
        gh = j["wall_s"] / 3600 * j["gpus"]
        p = prices.get(j["gpu_type"], {})
        rows[label] = {**j, **mt, "size_b": size_b(label.replace("_h100", "")), "gpu_hours": round(gh, 3),
                       "gen_tokens_per_s": round(mt["generated_tokens"] / j["wall_s"], 1) if j["wall_s"] else None,
                       "usd_est_low": round(gh * p.get("spot_per_gpu_hour", float("nan")), 2),
                       "usd_est_high": round(gh * p.get("on_demand_per_gpu_hour", float("nan")), 2),
                       "quality": None if label.endswith("_h100") else quality(label)}
    # paired references: wall-time ratio rtx/h100 (same model, seeds, settings, engine) per model size. A rerun matrix
    # (RUNDIR != phase1_v11) has no H100 reruns of its own: it takes the references measured on engine-v11, where both
    # halves of each pair ran on the same engine, and drops the H100 rows from its table.
    if RUNDIR != "phase1_v11":
        rows = {k: v for k, v in rows.items() if not k.endswith("_h100")}
        refs = json.loads((OUT / "ledger.json").read_text())["references"]
    else:
        refs = []
    for label, r in rows.items() if RUNDIR == "phase1_v11" else ():
        if label.endswith("_h100") and label[:-5] in rows and rows[label[:-5]]["gpu_type"] == "rtx-pro-6000":
            base = rows[label[:-5]]
            refs.append({"model": label[:-5], "size_b": base["size_b"], "rtx_wall_s": base["wall_s"],
                         "h100_wall_s": r["wall_s"], "rtx_per_h100": round(base["wall_s"] / r["wall_s"], 3),
                         "tok_s_ratio_h100_rtx": round(r["gen_tokens_per_s"] / base["gen_tokens_per_s"], 3)
                         if base["gen_tokens_per_s"] else None})
    for label, r in rows.items():
        if r["gpu_type"] == "rtx-pro-6000" or label.endswith("_h100") or not refs:
            r["rtx_equiv_hours"] = None if r["gpu_type"] != "rtx-pro-6000" else r["gpu_hours"]
            continue
        near = min(refs, key=lambda x: abs(x["size_b"] - r["size_b"]))
        ratios = [x["rtx_per_h100"] for x in refs]
        r["rtx_equiv_hours"] = round(r["gpu_hours"] * near["rtx_per_h100"], 3)
        r["rtx_equiv_band"] = [round(r["gpu_hours"] * min(ratios), 3), round(r["gpu_hours"] * max(ratios), 3)]
        r["rtx_equiv_note"] = (f"approximate: nearest reference {near['model']} ({near['size_b']}B); "
                               f"band over {len(refs)} paired references")
    out = {"prices": "results/phase1/prices.json", "matrix": RUNDIR, "min_job": MINJOB,
           "references": refs, "references_from": "results/phase1/ledger.json" if RUNDIR != "phase1_v11" else RUNDIR,
           "backends": rows}
    LEDGER.write_text(json.dumps(out, indent=1))
    print(f"{'backend':32s} {'gpu':12s} {'wall h':>7s} {'GPU-h':>6s} {'tok/s':>6s} {'USD est':>13s} "
          f"{'echo':>5s} {'hdr':>5s} {'sig':>5s} {'words':>5s} {'fallbk':>6s} {'conv':>5s}")
    for label, r in rows.items():
        q = r["quality"] or {}
        print(f"{label:32s} {r['gpu_type']:12s} {r['wall_s']/3600:7.2f} {r['gpu_hours']:6.2f} "
              f"{r['gen_tokens_per_s'] or 0:6.1f} {r['usd_est_low']:6.2f}-{r['usd_est_high']:<6.2f} "
              + (f"{q['prompt_echo']:5.3f} {q['invented_headers']:5.3f} {q['wrong_signoff_name']:5.3f} "
                 f"{q['words_median']:5.0f} {q['fallback_share']:6.3f} {q['intended_conveyed']:5.3f}" if q else ""))
    print("references:", json.dumps(refs))


if __name__ == "__main__":
    main()
