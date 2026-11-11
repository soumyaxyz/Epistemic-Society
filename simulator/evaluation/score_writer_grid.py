"""Score the writer grid (stage 1, controlled realization) against D_G-dev.

For every (model, arm), the generated bodies are compared with the real
deidentified references of the *same* skeletons (calibration/skeletons/
dev_skeletons.jsonl), so every arm faces an identical real sample. Quoted and
forwarded blocks are stripped from both sides first: the writer is asked for
one body, so reply chains would be a giveaway unrelated to writing quality.

Auditors (source-detection advantage Delta = 2(AUROC - 0.5), 5-fold CV):
  style   the earlier 5-feature stylometric auditor (source_oracle.features_from_text)
  text    TF-IDF word 1-2-gram + char 2-5-gram, L2 logistic regression
Also reported: style MMD^2, empty-output rate, length ratio to the references,
mean reasoning-trace size. Development-split only (adversarial development);
the locked oracle on D_A-train is not touched here.

Run: python -m simulator.evaluation.score_writer_grid [results/writer_grid]
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

from simulator.evaluation.source_oracle import features_from_text, rbf_mmd2

ROOT = Path(__file__).resolve().parents[2]
SKELETONS = ROOT / "calibration/skeletons/dev_skeletons.jsonl"
CUT = re.compile(r"(-{3,}\s*Original Message\s*-{3,}|-{3,}\s*Forwarded by|^\s*From:\s.*\n\s*(Sent|To):|^On .* wrote:\s*$)",
                 re.I | re.M)


def strip_quoted(text: str) -> str:
    m = CUT.search(text)
    if m:
        text = text[: m.start()]
    return "\n".join(l for l in text.splitlines() if not l.lstrip().startswith(">")).strip()


def cv_auc(X, y, seed: int = 0) -> float:
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    p = cross_val_predict(LogisticRegression(C=1.0, max_iter=3000), X, y, cv=skf, method="predict_proba")[:, 1]
    return float(roc_auc_score(y, p))


def text_auc(real: list[str], synth: list[str]) -> float:
    docs, y = real + synth, np.array([0] * len(real) + [1] * len(synth))
    w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit_transform(docs)
    c = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True).fit_transform(docs)
    return cv_auc(hstack([w, c]).tocsr(), y)


def style_auc(real: list[str], synth: list[str]) -> tuple[float, float]:
    Xr = np.array([features_from_text(t) for t in real])
    Xs = np.array([features_from_text(t) for t in synth])
    X = np.vstack([Xr, Xs])
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    y = np.array([0] * len(Xr) + [1] * len(Xs))
    return cv_auc(X, y), float(rbf_mmd2(X[: len(Xr)], X[len(Xr):]))


def main(src: str = "results/writer_grid") -> None:
    refs = {}
    for l in SKELETONS.open(encoding="utf-8"):
        s = json.loads(l)
        refs[s["skeleton_id"]] = (s["corpus"], strip_quoted(s["reference"]))
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for f in sorted(Path(src).glob("*.jsonl")):
        for l in f.open(encoding="utf-8"):
            r = json.loads(l)
            groups[(r["model"], r["arm"])].append(r)
    out = {}
    for (model, arm), rows in sorted(groups.items()):
        ok = [r for r in rows if r["text"].strip() and refs[r["skeleton_id"]][1]]
        real = [refs[r["skeleton_id"]][1] for r in ok]
        synth = [strip_quoted(r["text"]) for r in ok]
        t_auc = text_auc(real, synth)
        s_auc, mmd = style_auc(real, synth)
        rec = {"n": len(ok), "empty_rate": round(1 - len(ok) / max(len(rows), 1), 4),
               "text_auroc": round(t_auc, 4), "text_delta": round(2 * (t_auc - .5), 4),
               "style_auroc": round(s_auc, 4), "style_delta": round(2 * (s_auc - .5), 4), "style_mmd2": round(mmd, 4),
               "len_ratio": round(np.mean([len(s.split()) for s in synth]) / max(np.mean([len(r.split()) for r in real]), 1), 3),
               "reasoning_chars": round(float(np.mean([r.get("reasoning_chars", 0) for r in rows])), 1)}
        for corpus in ("enron", "apache"):
            sub = [(a, b) for a, b, r in zip(real, synth, ok) if refs[r["skeleton_id"]][0] == corpus]
            if len(sub) >= 50:
                rec[f"text_delta_{corpus}"] = round(2 * (text_auc([a for a, _ in sub], [b for _, b in sub]) - .5), 4)
        out[f"{model}|{arm}"] = rec
        print(f"{model:20s} {arm:9s} n={rec['n']:4d} textΔ={rec['text_delta']:.3f} styleΔ={rec['style_delta']:.3f} "
              f"mmd={rec['style_mmd2']:.3f} len={rec['len_ratio']:.2f} empty={rec['empty_rate']:.3f}", flush=True)
    dest = Path("results/writer_grid_scores.json")
    dest.write_text(json.dumps(out, indent=1))
    from simulator.runlog import Run
    run = Run("score_writer_grid", {"src": src, "cv_folds": 5, "auditors": ["tfidf word1-2+char2-5 logreg", "style5 logreg"],
                                    "quote_strip": CUT.pattern},
              inputs=[SKELETONS, *sorted(Path(src).glob("*.jsonl"))], manifest_path=dest.with_suffix(".manifest.json"))
    run.outputs, run.metrics = [dest], {"n_groups": len(out)}
    run.write()


if __name__ == "__main__":
    main(*sys.argv[1:])
