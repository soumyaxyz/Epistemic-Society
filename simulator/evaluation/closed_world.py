"""Closed-world check for writer-grid v2 generations (LLM judge client).

For each generated email the served model (temperature 0, JSON-schema constrained,
thinking off) is shown the AUTHORIZED claim list and the email and returns
  stated_ids    which authorized claims the email states (coverage)
  unauthorized  substantive points the email makes that are not in the list
                (fabrications: new facts, requests, commitments, ...)
  entities      named people/organizations/products/places the email mentions
Entities are then checked deterministically against the claim text: any entity
that does not occur in the authorized claims is flagged (invented person names
are the headline case). Pleasantries, greetings and generic sign-offs are not
claims on either side.

Two controls are judged with the same prompt so the judge's own error is
visible: "real" (each real reference against its own claims; should give
coverage near 1, fabrication near 0) and "shuffled" (a reference against some
other email's claims; should give coverage near 0).

Stdlib only; run against the server from ops/hpc/client.sbatch:
  python3 -m simulator.evaluation.closed_world --gen results/writer_grid_v2 --out results/writer_grid_v2_cw
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from simulator.evaluation.llm_json import chat_json
from simulator.evaluation.textutil import strip_quoted

ROOT = Path(__file__).resolve().parents[2]
SKELETONS = ROOT / "calibration/skeletons/dev_skeletons.jsonl"
CLAIMS = ROOT / "calibration/skeletons/dev_skeletons_claims.jsonl"
SCHEMA = {"type": "object", "properties": {
    "stated_ids": {"type": "array", "items": {"type": "integer"}},
    "unauthorized": {"type": "array", "items": {"type": "object", "properties": {
        "text": {"type": "string"},
        "kind": {"type": "string", "enum": ["fact", "request", "question", "commitment", "proposal", "other"]}},
        "required": ["text", "kind"]}},
    "entities": {"type": "array", "items": {"type": "object", "properties": {
        "name": {"type": "string"},
        "type": {"type": "string", "enum": ["person", "organization", "product", "place", "other"]}},
        "required": ["name", "type"]}}},
    "required": ["stated_ids", "unauthorized", "entities"]}

PROMPT = """You audit an email against a closed list of AUTHORIZED claims. Placeholders such as <DATE>, <NUMBER>, <EMAIL> stand for removed specifics and match each other as written.

AUTHORIZED claims:
{claims}

EMAIL:
\"\"\"
{email}
\"\"\"

Return JSON with:
- stated_ids: ids of the authorized claims that the email states (the same meaning is enough, wording may differ; a claim that is only vaguely alluded to or contradicted is NOT stated).
- unauthorized: every substantive point the email makes that is NOT covered by any authorized claim: a new fact, detail, number, date, reason, request, question, commitment or proposal. Give each as a short sentence and a kind. Do NOT list greetings, sign-offs without a name, thanks/pleasantries, or rephrasings of authorized claims.
- entities: every named person, organization, product or place the email mentions (including names in a signature), exactly as written; leave out placeholders and generic words.
"""


def judge(email: str, claims: list[dict], url: str, model: str) -> dict:
    cl = "\n".join(f"{i}. {c['text']}" for i, c in enumerate(claims, 1))
    r = chat_json(PROMPT.format(claims=cl, email=email[:3500]), SCHEMA, url=url, model=model, max_tokens=1200)
    if r["data"] is None:
        return {"error": r["error"]}
    d = r["data"]
    n = len(claims)
    stated = sorted({i for i in d.get("stated_ids", []) if 1 <= i <= n})
    ctext = " ".join(c["text"] for c in claims).lower()
    flagged = [e for e in d.get("entities", [])
               if e["name"].strip() and not re.fullmatch(r"[<>\w\s]*<\w+>[<>\w\s]*", e["name"])
               and e["name"].strip().lower() not in ctext]
    return {"stated_ids": stated, "unauthorized": d.get("unauthorized", []),
            "entities": d.get("entities", []), "flagged_entities": flagged, "error": None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1/chat/completions")
    ap.add_argument("--served-name", default="pkg-sim")
    ap.add_argument("--hf-model", default=None)
    ap.add_argument("--gen", type=Path, required=True, help="dir of writer_grid v2 jsonl files")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", nargs="*", default=None, help="label stems to judge (default all)")
    ap.add_argument("--controls", action="store_true", help="also judge the real/shuffled controls")
    ap.add_argument("--workers", type=int, default=96)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    claims = {}
    for l in CLAIMS.open(encoding="utf-8"):
        c = json.loads(l)
        claims[c["skeleton_id"]] = c["claims"]
    refs = {}
    for l in SKELETONS.open(encoding="utf-8"):
        s = json.loads(l)
        refs[s["skeleton_id"]] = strip_quoted(s["reference"])

    jobs = []  # (file_stem, row_meta, email, claim_list)
    if a.controls:
        ids = [k for k, v in claims.items() if v]
        rng = random.Random(0)
        for k in ids:
            jobs.append(("control_real", {"model": "real", "arm": "real", "skeleton_id": k}, refs[k], claims[k]))
        for k in rng.sample(ids, min(250, len(ids))):
            other = rng.choice([j for j in ids if j != k])
            jobs.append(("control_shuffled", {"model": "real", "arm": "shuffled", "skeleton_id": k}, refs[k], claims[other]))
    for f in sorted(a.gen.glob("*.jsonl")):
        if f.name.endswith((".prerepair.jsonl", ".cw.jsonl")) or (a.only and f.stem not in a.only):
            continue
        for l in f.open(encoding="utf-8"):
            r = json.loads(l)
            if r["text"].strip() and claims.get(r["skeleton_id"]):
                jobs.append((f.stem, {"model": r["model"], "arm": r["arm"], "skeleton_id": r["skeleton_id"]},
                             strip_quoted(r["text"]), claims[r["skeleton_id"]]))
    if a.limit:
        jobs = jobs[: a.limit]

    def run(j):
        stem, meta, email, cl = j
        return stem, {**meta, "n_claims": len(cl), **judge(email, cl, a.url, a.served_name)}

    from simulator.runlog import Run
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}
    cfg["decoding"] = {"temperature": 0, "json_schema": True, "thinking": False}
    tag = "_".join(sorted(a.only)) if a.only else "all"
    mp = a.out / f"closed_world.{tag[:80]}.manifest.json"
    with Run("closed_world", cfg, inputs=[SKELETONS, CLAIMS], models=[a.hf_model] if a.hf_model else [],
             manifest_path=mp) as runlog:
        t0, errs, handles = time.time(), 0, {}
        try:
            with ThreadPoolExecutor(a.workers) as pool:
                for i, (stem, rec) in enumerate(pool.map(run, jobs), 1):
                    if stem not in handles:
                        handles[stem] = (a.out / f"{stem}.cw.jsonl").open("w", encoding="utf-8")
                    errs += bool(rec.get("error"))
                    handles[stem].write(json.dumps(rec) + "\n")
                    if i % 500 == 0:
                        print(f"{i}/{len(jobs)} errors={errs} {time.time()-t0:.0f}s", flush=True)
        finally:
            for h in handles.values():
                h.close()
        runlog.outputs = [a.out / f"{s}.cw.jsonl" for s in handles]
        runlog.metrics = {"judged": len(jobs), "errors": errs, "wall_s": round(time.time() - t0, 1)}
    print(f"DONE {len(jobs)} judged, {errs} errors, {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
