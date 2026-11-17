"""Copy-filtered writer realism on the engine-matched writer-grid arm, with a paired skeleton-level bootstrap.

The simulator's writer prompt (slots.writer.LLMWriter -> writer_grid.sim_prompt) always carries the agent's style
line, so the grid arm that matches a simulation is `arch` for a base model and `lora` for an adapter (the LoRA arm
reuses the arch prompt). The grid is content-matched: every prompt carries claims extracted from a real dev email,
and the text auditor (score_writer_grid.text_auc) compares each output with that email, so restating the reference
closely reads as realistic. This script
  1. flags near-copies of the paired reference (difflib ratio >= --copy-ratio on quote-stripped text);
  2. scores realism Delta = 2 (AUROC - .5) with the grid's auditor on all pairs and on the pairs left after
     dropping near-copies (the reference of a dropped pair is dropped with it);
  3. bootstraps Delta by resampling skeletons (the same draws for every cell, out-of-fold predictions fixed), giving
     95% intervals per cell and for each cell's difference from a reference cell.

  python results/phase1/realism_filtered.py --src results/writer_grid_v3 --out results/phase1/realism_filtered.json
"""

from __future__ import annotations

import argparse
import difflib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from simulator.evaluation.score_writer_grid import load_refs
from simulator.evaluation.textutil import strip_quoted

# Phase 1 backend -> engine-matched grid cell
CELL = {"qwen3-8b-simfull": "qwen3-8b-full|arch"}


def cell_of(backend: str) -> str:
    if backend in CELL:
        return CELL[backend]
    return f"{backend}|lora" if backend.endswith("-simlora") else f"{backend}|arch"


def oof(real: list[str], synth: list[str], seed: int = 0) -> np.ndarray:
    """Out-of-fold P(synthetic) for real + synth (the grid auditor: word 1-2 + char 2-5 TF-IDF, logreg, 5-fold)."""
    docs, y = real + synth, np.array([0] * len(real) + [1] * len(synth))
    w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit_transform(docs)
    c = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True).fit_transform(docs)
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    return cross_val_predict(LogisticRegression(C=1.0, max_iter=3000), hstack([w, c]).tocsr(), y, cv=skf,
                             method="predict_proba")[:, 1]


def delta(p_real: np.ndarray, p_syn: np.ndarray) -> float:
    y = np.r_[np.zeros(len(p_real)), np.ones(len(p_syn))]
    return 2 * (roc_auc_score(y, np.r_[p_real, p_syn]) - .5)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="results/writer_grid_v3")
    ap.add_argument("--out", type=Path, default=Path("results/phase1/realism_filtered.json"))
    ap.add_argument("--backends", nargs="*", default=None, help="Phase 1 backend labels (default: ledger)")
    ap.add_argument("--copy-ratio", type=float, default=0.8)
    ap.add_argument("--calibrate", action="store_true", help="print near-copy shares at several ratios and exit")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--ref-cell", default=None, help="cell the paired differences are taken against")
    a = ap.parse_args()
    refs = load_refs()
    backends = a.backends or sorted(b for b in json.loads(Path("results/phase1/ledger.json").read_text())["backends"]
                                    if not b.endswith("_h100"))
    want = {cell_of(b): b for b in backends}
    rows: dict[str, dict[str, dict]] = defaultdict(dict)  # cell -> skeleton -> row
    for f in sorted(Path(a.src).glob("*.jsonl")):
        if f.name.endswith((".prerepair.jsonl", ".cw.jsonl")):
            continue
        for line in f.open(encoding="utf-8"):
            r = json.loads(line)
            k = f"{r['model']}|{r['arm']}"
            if k in want and r["text"].strip() and refs.get(r["skeleton_id"], ("", ""))[1]:
                rows[k][r["skeleton_id"]] = r
    missing = sorted(set(want) - set(rows))
    sims: dict[str, dict[str, float]] = {}
    for k, rs in rows.items():
        sims[k] = {s: difflib.SequenceMatcher(None, strip_quoted(r["text"]).lower(), refs[s][1].lower(),
                                              autojunk=False).ratio() for s, r in rs.items()}
    if a.calibrate:
        stored = json.loads(Path("results/writer_grid_v3_paired_copy.json").read_text())
        for k in sorted(sims):
            v = np.array(list(sims[k].values()))
            print(f"{k:32s} stored {stored.get(k, {}).get('near_copy_share', float('nan')):.3f} mean {v.mean():.3f}"
                  f" (stored {stored.get(k, {}).get('seq_ratio_mean', float('nan')):.3f}) "
                  + " ".join(f">={t}:{(v >= t).mean():.3f}" for t in (0.6, 0.7, 0.75, 0.8, 0.85, 0.9)))
        return
    common = sorted(set.intersection(*(set(r) for r in rows.values())))
    rng = np.random.default_rng(0)
    draws = [rng.integers(0, len(common), len(common)) for _ in range(a.boot)]
    res, boot = {}, {}
    for k in sorted(rows):
        sk = common
        real = [refs[s][1] for s in sk]
        syn = [strip_quoted(rows[k][s]["text"]) for s in sk]
        p = oof(real, syn)
        pr, ps = p[: len(sk)], p[len(sk):]
        copy = np.array([sims[k][s] >= a.copy_ratio for s in sk])
        keep = ~copy
        pf = oof([x for x, c in zip(real, copy) if not c], [x for x, c in zip(syn, copy) if not c])
        nk = int(keep.sum())
        prf, psf = pf[:nk], pf[nk:]
        idx_keep = np.flatnonzero(keep)
        pos = {j: i for i, j in enumerate(idx_keep)}
        b_all, b_filt = [], []
        for d in draws:
            b_all.append(delta(pr[d], ps[d]))
            dk = [pos[j] for j in d if j in pos]
            b_filt.append(delta(prf[dk], psf[dk]))
        boot[k] = (np.array(b_all), np.array(b_filt))
        res[k] = {"backend": want[k], "n": len(sk), "near_copy_share": round(float(copy.mean()), 4),
                  "seq_ratio_mean": round(float(np.mean([sims[k][s] for s in sk])), 4),
                  "delta": round(delta(pr, ps), 4), "delta_ci": [round(float(x), 4) for x in np.percentile(b_all, [2.5, 97.5])],
                  "delta_filtered": round(delta(prf, psf), 4), "n_filtered": nk,
                  "delta_filtered_ci": [round(float(x), 4) for x in np.percentile(b_filt, [2.5, 97.5])]}
        print(f"{k:32s} copy {res[k]['near_copy_share']:.3f}  Δ {res[k]['delta']:.3f} {res[k]['delta_ci']}  "
              f"Δfilt {res[k]['delta_filtered']:.3f} {res[k]['delta_filtered_ci']} n={nk}", flush=True)
    ref = a.ref_cell or min(res, key=lambda k: res[k]["delta_filtered"])
    for k in res:
        dd = boot[k][1] - boot[ref][1]
        res[k]["diff_vs_ref_filtered"] = {"ref": ref, "mean": round(float(dd.mean()), 4),
                                          "ci": [round(float(x), 4) for x in np.percentile(dd, [2.5, 97.5])]}
    out = {"src": a.src, "copy_ratio": a.copy_ratio, "boot": a.boot, "skeletons": len(common),
           "auditor": "score_writer_grid.text_auc (word 1-2 + char_wb 2-5 TF-IDF, logreg C=1, 5-fold)",
           "bootstrap": "skeleton resampling, paired across cells, out-of-fold predictions held fixed",
           "missing_cells": missing, "cells": res}
    a.out.write_text(json.dumps(out, indent=1))
    print("wrote", a.out, "missing", missing)


if __name__ == "__main__":
    main()
