"""Cross-judge check of the content-matched writer grid (writer-grid v2).

The v2 claim extractor and closed-world judge were Qwen3-32B, and the most
faithful writer is Qwen3-32B base: a same-family self-preference risk. This
re-judges a stratified sample of skeletons with a different-family judge
using simulator/evaluation/closed_world.py unchanged (judge model only) and
compares coverage, fabrication and per-decision agreement with the v2 judge.

  prepare: python -m simulator.evaluation.crossjudge prepare --wg2 WRITER_GRID_CHECKOUT --stage DIR
           writes DIR/calibration/skeletons/{dev_skeletons.jsonl, dev_skeletons_claims.jsonl (sample only)}
           and DIR/gen/<model>.jsonl (only the sampled skeletons of the chosen arm per model)
  compare: python -m simulator.evaluation.crossjudge compare --wg2 ... --new DIR_CW --sample DIR/sample.json --out X.json

Sample: skeletons with at least one claim, stratified by (corpus, claim-count
bucket 1/2/3/4+), proportional allocation, seed 0; only skeletons for which
every compared arm produced a non-empty generation.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

ARMS = [("qwen3-32b", "base"), ("qwen2.5-14b", "lora"), ("mistral-small-24b", "lora"), ("phi-4", "lora")]


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in Path(p).open(encoding="utf-8") if l.strip()]


def bucket(n: int) -> str:
    return str(n) if n < 4 else "4+"


def prepare(wg2: Path, stage: Path, n: int = 150, seed: int = 0) -> dict:
    claims = {r["skeleton_id"]: r for r in _jsonl(wg2 / "results/claims/dev_skeletons_claims.jsonl")}
    skel = {r["skeleton_id"]: r for r in _jsonl(wg2 / "calibration/skeletons/dev_skeletons.jsonl")}
    gens = {}
    for model, arm in ARMS:
        gens[(model, arm)] = {r["skeleton_id"]: r for r in _jsonl(wg2 / f"results/writer_grid_v2/{model}.jsonl")
                              if r.get("arm") == arm and (r.get("text") or "").strip()}
    eligible = [k for k, c in claims.items() if c.get("claims") and k in skel
                and all(k in g for g in gens.values())]
    strata = defaultdict(list)
    for k in sorted(eligible):
        strata[(skel[k].get("corpus"), bucket(len(claims[k]["claims"])))].append(k)
    rng = random.Random(seed)
    total = len(eligible)
    alloc = {s: max(1, round(n * len(v) / total)) for s, v in strata.items()}
    while sum(alloc.values()) > n:
        s = max(alloc, key=lambda x: alloc[x])
        alloc[s] -= 1
    sample = []
    for s, v in sorted(strata.items()):
        sample += rng.sample(v, min(alloc[s], len(v)))
    sample = sorted(sample)
    (stage / "calibration/skeletons").mkdir(parents=True, exist_ok=True)
    (stage / "gen").mkdir(parents=True, exist_ok=True)
    (stage / "calibration/skeletons/dev_skeletons.jsonl").write_text(
        (wg2 / "calibration/skeletons/dev_skeletons.jsonl").read_text(encoding="utf-8"), encoding="utf-8")
    with (stage / "calibration/skeletons/dev_skeletons_claims.jsonl").open("w", encoding="utf-8") as f:
        for k in sample:
            f.write(json.dumps(claims[k]) + "\n")
    for (model, arm), g in gens.items():
        with (stage / "gen" / f"{model}.jsonl").open("w", encoding="utf-8") as f:
            for k in sample:
                f.write(json.dumps(g[k]) + "\n")
    info = {"n": len(sample), "eligible": total, "seed": seed, "arms": ARMS,
            "strata": {f"{a}/{b}": {"pool": len(strata[(a, b)]), "drawn": alloc[(a, b)]} for a, b in strata},
            "skeleton_ids": sample}
    (stage / "sample.json").write_text(json.dumps(info, indent=1))
    return info


def _index(rows, keep):
    return {(r["model"], r["arm"], r["skeleton_id"]): r for r in rows
            if r["skeleton_id"] in keep and not r.get("error")}


def _agg(rows: list[dict]) -> dict:
    st = sum(len(r["stated_ids"]) for r in rows)
    cl = sum(r["n_claims"] for r in rows)
    un = sum(len(r["unauthorized"]) for r in rows)
    unf = sum(sum(1 for u in r["unauthorized"] if u.get("kind") == "fact") for r in rows)
    return {"emails": len(rows), "coverage": round(st / max(cl, 1), 4),
            "fabrication": round(un / max(st + un, 1), 4), "fabrication_fact_only": round(unf / max(st + un, 1), 4),
            "full_coverage_rate": round(sum(len(r["stated_ids"]) == r["n_claims"] for r in rows) / max(len(rows), 1), 4),
            "any_unauthorized_rate": round(sum(bool(r["unauthorized"]) for r in rows) / max(len(rows), 1), 4)}


def _kappa(pairs: list[tuple[bool, bool]]) -> float | None:
    n = len(pairs)
    if not n:
        return None
    po = sum(a == b for a, b in pairs) / n
    pa, pb = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return round((po - pe) / (1 - pe), 4) if pe < 1 else None


def compare(wg2: Path, new_dir: Path, sample_path: Path) -> dict:
    sample = json.loads(sample_path.read_text())
    keep = set(sample["skeleton_ids"])
    old_rows, new_rows = [], []
    for model, _arm in ARMS:
        old_rows += _jsonl(wg2 / f"results/writer_grid_v2_cw/{model}.cw.jsonl")
        new_rows += _jsonl(new_dir / f"{model}.cw.jsonl")
    old_rows += _jsonl(wg2 / "results/writer_grid_v2_cw/control_real.cw.jsonl")
    new_rows += _jsonl(new_dir / "control_real.cw.jsonl")
    old, new = _index(old_rows, keep), _index(new_rows, keep)
    out = {}
    for model, arm in [*ARMS, ("real", "real")]:
        keys = sorted(k for k in new if k[0] == model and k[1] == arm and k in old)
        o, nw = [old[k] for k in keys], [new[k] for k in keys]
        claim_pairs = [(i in set(old[k]["stated_ids"]), i in set(new[k]["stated_ids"]))
                       for k in keys for i in range(1, old[k]["n_claims"] + 1)]
        unauth_pairs = [(bool(old[k]["unauthorized"]), bool(new[k]["unauthorized"])) for k in keys]
        label = "real_reference" if model == "real" else f"{model}/{arm}"
        out[label] = {"qwen3-32b_judge": _agg(o), "cross_judge": _agg(nw),
                      "agreement": {"emails": len(keys), "claims": len(claim_pairs),
                                    "stated_claim_agreement": round(sum(a == b for a, b in claim_pairs) /
                                                                    max(len(claim_pairs), 1), 4),
                                    "stated_claim_kappa": _kappa(claim_pairs),
                                    "any_unauthorized_agreement": round(sum(a == b for a, b in unauth_pairs) /
                                                                        max(len(unauth_pairs), 1), 4),
                                    "any_unauthorized_kappa": _kappa(unauth_pairs)}}
    # does the ranking of arms change? (coverage and fabrication, writer arms only)
    arms = [f"{m}/{a}" for m, a in ARMS]
    rank = lambda judge, key, rev: sorted(arms, key=lambda x: out[x][judge][key], reverse=rev)  # noqa: E731
    out["_ranking"] = {"coverage": {"qwen3-32b_judge": rank("qwen3-32b_judge", "coverage", True),
                                    "cross_judge": rank("cross_judge", "coverage", True)},
                       "fabrication": {"qwen3-32b_judge": rank("qwen3-32b_judge", "fabrication", False),
                                       "cross_judge": rank("cross_judge", "fabrication", False)}}
    # judge sanity: each reference against another email's claims (pairs differ between runs: unpaired)
    sh_old = [r for r in _jsonl(wg2 / "results/writer_grid_v2_cw/control_shuffled.cw.jsonl") if not r.get("error")]
    sh_new = [r for r in _jsonl(new_dir / "control_shuffled.cw.jsonl") if not r.get("error")]
    out["_control_shuffled_unpaired"] = {"qwen3-32b_judge": _agg(sh_old), "cross_judge": _agg(sh_new)}
    out["_sample"] = {k: v for k, v in sample.items() if k != "skeleton_ids"}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "compare"])
    ap.add_argument("--wg2", type=Path, required=True)
    ap.add_argument("--stage", type=Path)
    ap.add_argument("--new", type=Path)
    ap.add_argument("--sample", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--judge", default=None, help="HF id of the cross judge (recorded)")
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        info = prepare(a.wg2, a.stage)
        print(json.dumps({k: v for k, v in info.items() if k != "skeleton_ids"}, indent=1))
        return
    from simulator.runlog import Run
    cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    with Run("writer_grid_v2_crossjudge", cfg, inputs=[a.sample, *sorted(a.new.glob("*.cw.jsonl"))],
             models=[a.judge] if a.judge else [], manifest_path=a.out.with_suffix(".manifest.json"),
             index=False) as run:
        res = compare(a.wg2, a.new, a.sample)
        res["_judges"] = {"original": "Qwen/Qwen3-32B (writer-grid v2)", "cross": a.judge}
        a.out.write_text(json.dumps(res, indent=1))
        run.outputs = [a.out]
        run.metrics = {k: v for k, v in res.items() if not k.startswith("_")}
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
