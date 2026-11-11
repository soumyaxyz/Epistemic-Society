"""Validation of the topic-neutral text auditor (simulator/evaluation/topic_mask.py).

Two kinds of pairs, each scored by the plain text auditor and by the
topic-neutral auditor (out-of-fold, folds grouped so one writer or one
skeleton never sits on both sides of a split), reported softly:

Topic shift, style held fixed (the masked auditor should sit near chance):
  T1  Enron, within sender: messages of the same custodians about gas only
      against messages about power only (keyword-defined topics), D_G-train
      core, each sender contributing equally to both sides.
  T2  Generated, same writer: template-writer mail of houston_oil_2025
      against meridian_2001, matched by speech act (identical templates,
      different world, names and work products).

Style shift, topic held fixed (the masked auditor should still detect it):
  S1  Writer grid: the deidentified D_G-dev reference against an LLM
      realization of the same skeleton (same content, different writer),
      for a base arm and the hardest LoRA arm.
  S2  Enron, perturbed: the same D_G-train messages with every comma
      removed and every line break joined (pure surface style).

Run: python -m simulator.evaluation.topic_mask_validation \
       [--writer-grid DIR] [--skeletons FILE] [--oil-runs DIR ...] [--meridian-runs DIR ...]
Output: results/topic_mask_validation.json (+ manifest); aggregate scores only.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from simulator.evaluation import structural as S

ROOT = Path(__file__).resolve().parents[2]
GAS = re.compile(r"\b(gas|pipeline|mmbtu|dth|storage|nymex|henry hub|transco|basis)\b", re.I)
POWER = re.compile(r"\b(power|mw|mwh|megawatt|electric\w*|iso|grid|transmission|caiso)\b", re.I)


def own_text(body: str) -> str:
    """The sender's own text: quoted and forwarded parts removed."""
    out = []
    for line in (body or "").splitlines():
        if re.match(r"\s*(-+\s*Original Message|-+\s*Forwarded by|From:\s)", line):
            break
        if not line.startswith(">"):
            out.append(line)
    return "\n".join(out).strip()


def score_pair(a: list[str], b: list[str], groups: list, seed: int = 0, n_boot: int = 1000) -> dict:
    from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

    from simulator.evaluation.soft_report import soft_metrics
    from simulator.evaluation.topic_mask import masked_text_model, text_model
    texts = a + b
    y = np.array([0] * len(a) + [1] * len(b))
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    out = {"n": [len(a), len(b)], "n_groups": len(set(groups))}
    for name, model in (("text", text_model(seed)), ("text_masked", masked_text_model(seed))):
        p = cross_val_predict(model, texts, y, cv=cv, groups=groups, method="predict_proba")[:, 1]
        m = soft_metrics(y, p, groups, n_boot=n_boot, seed=seed)
        out[name] = {k: m[k] for k in ("auroc", "auroc_ci95", "delta", "delta_ci95", "tpr_at_fpr")}
    return out


def enron_messages(split: str = "G-train", cap_per_sender: int = 400, seed: int = 0) -> list[dict]:
    t = S.load_real("enron", split)
    from simulator.evaluation.sealed_e2e import real_bodies
    rows = [r for r in t.rows if r["custodian"] and r["status"] == "new"]
    bodies = real_bodies({r["id"] for r in rows})
    out = []
    for r in rows:
        txt = own_text(bodies.get(r["id"], ""))
        if 5 <= len(txt.split()) <= 400:
            out.append({"sender": r["sender"], "text": txt})
    rng = random.Random(seed)
    rng.shuffle(out)
    by = defaultdict(list)
    for m in out:
        if len(by[m["sender"]]) < cap_per_sender:
            by[m["sender"]].append(m)
    return [m for v in by.values() for m in v]


def t1_gas_power(msgs: list[dict], seed: int = 0, per_sender: int = 40) -> dict:
    by = defaultdict(lambda: ([], []))
    for m in msgs:
        g, p = bool(GAS.search(m["text"])), bool(POWER.search(m["text"]))
        if g != p:
            by[m["sender"]][0 if g else 1].append(m["text"])
    a, b, groups = [], [], []
    rng = random.Random(seed)
    for s, (gs, ps) in sorted(by.items()):
        k = min(len(gs), len(ps), per_sender)
        if k < 5:
            continue
        a += rng.sample(gs, k)
        b += rng.sample(ps, k)
        groups += [s] * k
    return score_pair(a, b, groups + groups, seed) | {"senders": len(set(groups))}


def _gen_texts(dirs: list[Path]) -> dict[str, list[str]]:
    from simulator.slots.extractor import strip_markers
    by = defaultdict(list)
    for d in dirs:
        for line in (d / "answer_key/messages.jsonl").open(encoding="utf-8"):
            m = json.loads(line)
            if m.get("warmup"):
                continue
            txt = own_text(strip_markers(m.get("body") or ""))
            if txt:
                by[(m.get("meta") or {}).get("speech_act", "?")].append((d.name, txt))
    return by


def t2_scenarios(oil: list[Path], mer: list[Path], seed: int = 0, cap: int = 300) -> dict:
    A, B = _gen_texts(oil), _gen_texts(mer)
    rng = random.Random(seed)
    a, b, ga, gb = [], [], [], []
    for act in sorted(set(A) & set(B)):
        k = min(len(A[act]), len(B[act]), cap)
        for (run, txt) in rng.sample(A[act], k):
            a.append(txt)
            ga.append(f"oil:{act}:{len(a) % 10}")
        for (run, txt) in rng.sample(B[act], k):
            b.append(txt)
            gb.append(f"mer:{act}:{len(b) % 10}")
    # groups only stratify the folds here (one writer, no identity to leak); pair them across sides
    groups = [g.split(":", 1)[1] for g in ga] + [g.split(":", 1)[1] for g in gb]
    return score_pair(a, b, groups, seed) | {"speech_acts": sorted(set(A) & set(B))}


def s1_writer_grid(grid: Path, skeletons: Path, model: str, arm: str, seed: int = 0, cap: int = 800) -> dict:
    ref = {}
    for line in skeletons.open(encoding="utf-8"):
        d = json.loads(line)
        if d.get("corpus", "enron") == "enron" and d.get("reference"):
            ref[d["skeleton_id"]] = d["reference"]
    gen = {}
    for line in (grid / f"{model}.jsonl").open(encoding="utf-8"):
        d = json.loads(line)
        if d.get("arm") == arm and d.get("corpus", "enron") == "enron" and (d.get("text") or "").strip():
            gen[d["skeleton_id"]] = d["text"]
    ids = sorted(set(ref) & set(gen))
    random.Random(seed).shuffle(ids)
    ids = ids[:cap]
    return score_pair([ref[i] for i in ids], [gen[i] for i in ids], ids + ids, seed) | {"model": model, "arm": arm}


def s2_perturbed(msgs: list[dict], seed: int = 0, cap: int = 1500) -> dict:
    rng = random.Random(seed)
    sample = rng.sample(msgs, min(cap * 2, len(msgs)))
    a = [m["text"] for m in sample[:cap]]
    b = [re.sub(r"\s*\n\s*", " ", m["text"].replace(",", "")) for m in sample[cap:2 * cap]]
    groups = [m["sender"] for m in sample[:cap]] + [m["sender"] for m in sample[cap:2 * cap]]
    return score_pair(a, b, groups, seed)


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m simulator.evaluation.topic_mask_validation")
    ap.add_argument("--writer-grid", type=Path, default=ROOT / "results/writer_grid")
    ap.add_argument("--skeletons", type=Path, default=ROOT / "calibration/skeletons/dev_skeletons.jsonl")
    ap.add_argument("--grid-cells", nargs="+", default=["qwen2.5-14b:base", "qwen2.5-14b:combined"])
    ap.add_argument("--oil-runs", type=Path, nargs="*", default=[])
    ap.add_argument("--meridian-runs", type=Path, nargs="*", default=[])
    ap.add_argument("--out", type=Path, default=ROOT / "results/topic_mask_validation.json")
    a = ap.parse_args()
    from simulator.runlog import Run
    with Run("topic_mask_validation", {k: str(v) for k, v in vars(a).items()},
             manifest_path=a.out.with_suffix(".manifest.json"), index=False) as run:
        res = {"auditors": {"text": "TF-IDF word 1-2 + char 2-5, logistic regression",
                            "text_masked": "topic_mask.masked_text_model"}}
        msgs = enron_messages()
        res["T1_enron_gas_vs_power_within_sender"] = t1_gas_power(msgs)
        print("T1", json.dumps({k: res["T1_enron_gas_vs_power_within_sender"][k]["auroc"] for k in ("text", "text_masked")}), flush=True)
        if a.oil_runs and a.meridian_runs:
            res["T2_generated_oil_vs_meridian_same_writer"] = t2_scenarios(a.oil_runs, a.meridian_runs)
            print("T2", json.dumps({k: res["T2_generated_oil_vs_meridian_same_writer"][k]["auroc"] for k in ("text", "text_masked")}), flush=True)
        if a.writer_grid.exists() and a.skeletons.exists():
            for cell in a.grid_cells:
                model, arm = cell.split(":")
                key = f"S1_writer_grid_{model}_{arm}"
                res[key] = s1_writer_grid(a.writer_grid, a.skeletons, model, arm)
                print(key, json.dumps({k: res[key][k]["auroc"] for k in ("text", "text_masked")}), flush=True)
        res["S2_enron_commas_and_line_breaks_removed"] = s2_perturbed(msgs)
        print("S2", json.dumps({k: res["S2_enron_commas_and_line_breaks_removed"][k]["auroc"] for k in ("text", "text_masked")}), flush=True)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1, default=float))
        run.outputs = [a.out]
        run.metrics = {k: {x: v[x]["auroc"] for x in ("text", "text_masked")} for k, v in res.items()
                       if isinstance(v, dict) and "text" in v and isinstance(v["text"], dict)}


if __name__ == "__main__":
    main()
