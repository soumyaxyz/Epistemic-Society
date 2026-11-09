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

v2 (--v2): closed-world scoring of results/writer_grid_v2 (writers were given the real
email's claim list; see writer_grid --content claims). Besides the two auditors on the
matched references it reports, from the LLM judgments of simulator.evaluation.closed_world
(results/writer_grid_v2_cw/*.cw.jsonl):
  coverage        authorized claims stated / authorized claims (micro over emails)
  fabrication     unauthorized substantive points / (stated + unauthorized points)
  fab_email_rate  share of emails with at least one unauthorized point
  entity flags    share of emails naming an entity absent from the claim list
                  (person-type separately); the judge's own error is read off two
                  controls (real references vs their own claims, and vs shuffled claims).
The v1 outputs of the same models on the same skeleton subset are re-scored alongside
for the v1/v2 comparison. Output: results/writer_grid_v2_scores.json (+ manifest).

Run: python -m simulator.evaluation.score_writer_grid [results/writer_grid]
     python -m simulator.evaluation.score_writer_grid --v2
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
from simulator.evaluation.textutil import CUT, strip_quoted  # noqa: E402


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


CLAIMS = ROOT / "calibration/skeletons/dev_skeletons_claims.jsonl"


def load_refs() -> dict:
    refs = {}
    for l in SKELETONS.open(encoding="utf-8"):
        s = json.loads(l)
        refs[s["skeleton_id"]] = (s["corpus"], strip_quoted(s["reference"]))
    return refs


def score_dir(src: str, refs: dict, keep: set | None = None, models: set | None = None) -> dict:
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for f in sorted(f for f in Path(src).glob("*.jsonl") if not f.name.endswith(".prerepair.jsonl")):
        if f.name.endswith((".prerepair.jsonl", ".cw.jsonl")):
            continue
        for l in f.open(encoding="utf-8"):
            r = json.loads(l)
            if (keep is None or r["skeleton_id"] in keep) and (models is None or r["model"] in models):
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
    return out


def closed_world(cw_dir: Path) -> dict:
    """Aggregate judge outputs per (model, arm); controls appear as real|real and real|shuffled."""
    agg: dict[str, dict] = {}
    for f in sorted(cw_dir.glob("*.cw.jsonl")):
        for l in f.open(encoding="utf-8"):
            r = json.loads(l)
            a = agg.setdefault(f"{r['model']}|{r['arm']}", defaultdict(float))
            if r.get("error"):
                a["judge_errors"] += 1
                continue
            n_st, n_un = len(r["stated_ids"]), len(r["unauthorized"])
            a["n_judged"] += 1
            a["claims"] += r["n_claims"]
            a["stated"] += n_st
            a["unauth"] += n_un
            a["unauth_fact"] += sum(u["kind"] == "fact" for u in r["unauthorized"])
            a["emails_with_unauth"] += n_un > 0
            a["emails_flagged_entity"] += bool(r["flagged_entities"])
            a["emails_flagged_person"] += any(e["type"] == "person" for e in r["flagged_entities"])
            a["emails_full_coverage"] += n_st == r["n_claims"]
    out = {}
    for k, a in agg.items():
        n = max(a["n_judged"], 1)
        out[k] = {"n_judged": int(a["n_judged"]), "judge_errors": int(a["judge_errors"]),
                  "coverage": round(a["stated"] / max(a["claims"], 1), 4),
                  "fabrication": round(a["unauth"] / max(a["stated"] + a["unauth"], 1), 4),
                  "fabrication_fact_only": round(a["unauth_fact"] / max(a["stated"] + a["unauth"], 1), 4),
                  "fab_email_rate": round(a["emails_with_unauth"] / n, 4),
                  "entity_flag_rate": round(a["emails_flagged_entity"] / n, 4),
                  "person_flag_rate": round(a["emails_flagged_person"] / n, 4),
                  "full_coverage_rate": round(a["emails_full_coverage"] / n, 4)}
    return out


def main_v2(src: str = "results/writer_grid_v2", v1: str = "results/writer_grid", cw: str = "results/writer_grid_v2_cw") -> None:
    refs = load_refs()
    keep = {json.loads(l)["skeleton_id"] for l in CLAIMS.open(encoding="utf-8") if json.loads(l)["claims"]}
    print("== v2 (claims given) ==")
    v2 = score_dir(src, refs, keep)
    models = {k.split("|")[0] for k in v2}
    print("== v1 (skeleton only), same skeletons ==")
    v1s = score_dir(v1, refs, keep, models) if Path(v1).exists() else {}
    cwo = closed_world(Path(cw))
    out = {"v2": {k: {**v, **cwo.get(k, {})} for k, v in v2.items()},
           "v1_same_skeletons": v1s,
           "controls": {k: v for k, v in cwo.items() if k.startswith("real|")},
           "n_skeletons_with_claims": len(keep)}
    dest = Path("results/writer_grid_v2_scores.json")
    dest.write_text(json.dumps(out, indent=1))
    for k, v in out["v2"].items():
        print(f"{k:32s} textΔ={v['text_delta']:.3f} styleΔ={v['style_delta']:.3f} cov={v.get('coverage', float('nan')):.3f} "
              f"fab={v.get('fabrication', float('nan')):.3f} person_flag={v.get('person_flag_rate', float('nan')):.3f}")
    from simulator.runlog import Run
    run = Run("score_writer_grid_v2", {"src": src, "v1": v1, "cw": cw, "cv_folds": 5,
                                       "auditors": ["tfidf word1-2+char2-5 logreg", "style5 logreg"]},
              inputs=[SKELETONS, CLAIMS, *sorted(f for f in Path(src).glob("*.jsonl") if not f.name.endswith(".prerepair.jsonl")), *sorted(Path(cw).glob("*.cw.jsonl"))],
              manifest_path=dest.with_suffix(".manifest.json"))
    run.outputs, run.metrics = [dest], {"n_groups": len(v2)}
    run.write()


def main(src: str = "results/writer_grid") -> None:
    out = score_dir(src, load_refs())
    dest = Path("results/writer_grid_scores.json")
    dest.write_text(json.dumps(out, indent=1))
    from simulator.runlog import Run
    run = Run("score_writer_grid", {"src": src, "cv_folds": 5, "auditors": ["tfidf word1-2+char2-5 logreg", "style5 logreg"],
                                    "quote_strip": CUT.pattern},
              inputs=[SKELETONS, *sorted(f for f in Path(src).glob("*.jsonl") if not f.name.endswith(".prerepair.jsonl"))], manifest_path=dest.with_suffix(".manifest.json"))
    run.outputs, run.metrics = [dest], {"n_groups": len(out)}
    run.write()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--v2"]:
        main_v2(*sys.argv[2:])
    else:
        main(*sys.argv[1:])
