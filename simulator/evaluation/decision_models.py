"""Decision-model branch, offline stage: who predicts real reply behavior best?

Every decision model predicts P(recipient replies within 7 days) for the same
held-out Enron instances (calibration/decisions/G-dev.jsonl, built by
calibration/build_decisions.py) and is scored on proper scoring rules plus
calibration, because the simulator *samples* from these probabilities:

  log-loss, Brier, AUROC, ECE (10 equal-mass bins), mean predicted vs observed rate.

Models (pluggable; each is a function instances -> probabilities):
  base-rate      training reply rate for everyone
  statistical    regularized logistic regression on structural features
                 (the manuscript's fitted-policy branch)
  laya-zs        Laya System-1 model, zero-shot typed question (noul)
  laya-zs-cal    the same, temperature/Platt-recalibrated on G-train
  (laya-ft and LLM-in-character arms are added by their own runners and
   written to the same results file)

Run: python -m simulator.evaluation.decision_models [--models base-rate statistical laya-zs]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "calibration/decisions"
QUESTION = {"replied": {"type": "noul",
                        "instructions": "Will the recipient write a reply to the sender of this email within the next seven days?"}}


def load(split: str) -> list[dict]:
    return [json.loads(l) for l in (DATA / f"{split}.jsonl").open(encoding="utf-8")]


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    order = np.argsort(p)
    total = 0.0
    for chunk in np.array_split(order, bins):
        if len(chunk):
            total += len(chunk) * abs(p[chunk].mean() - y[chunk].mean())
    return float(total / len(y))


def score(y: np.ndarray, p: np.ndarray) -> dict:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"n": int(len(y)), "log_loss": float(log_loss(y, p, labels=[0, 1])),
            "brier": float(brier_score_loss(y, p)), "auroc": float(roc_auc_score(y, p)),
            "ece": ece(y, p), "mean_p": float(p.mean()), "rate": float(y.mean())}


def features(r: dict) -> dict:
    return {"log_nrec": math.log(r["n_recipients"]), "hour=" + str(r["hour"]): 1, "wd=" + str(r["weekday"]): 1,
            "status=" + r["status"]: 1, "act=" + r["act"]: 1, "urg=" + r["urgency"]: 1,
            "log_ab": math.log1p(r["prior_a_to_b"]), "log_ba": math.log1p(r["prior_b_to_a"]),
            "never_ab": float(r["prior_a_to_b"] == 0), "never_ba": float(r["prior_b_to_a"] == 0),
            "log_words": math.log1p(r["n_words"]), "q": float("?" in r["body"]),
            "sa=" + r["sender_archetype"]: 1, "ra=" + r["recipient_archetype"]: 1}


def statistical(train: list[dict], dev: list[dict]) -> np.ndarray:
    vec = DictVectorizer()
    Xtr = vec.fit_transform([features(r) for r in train])
    m = LogisticRegression(C=1.0, max_iter=2000).fit(Xtr, [r["replied"] for r in train])
    return m.predict_proba(vec.transform([features(r) for r in dev]))[:, 1]


def laya_state(r: dict) -> dict:
    """What the recipient sees: the email plus the observable relationship context."""
    return {"to": "you (the recipient)", "from_role": r["sender_archetype"], "your_role": r["recipient_archetype"],
            "number_of_recipients": r["n_recipients"], "sent": f"weekday {r['weekday']} hour {r['hour']}",
            "emails_sender_sent_you_before": r["prior_a_to_b"], "emails_you_sent_sender_before": r["prior_b_to_a"],
            "subject": r["subject"], "body": r["body"]}


def laya_probs(rows: list[dict], path: str | None = None) -> np.ndarray:
    """Zero-shot via laya.Router, or a fine-tuned local checkpoint via laya.load(path)."""
    import laya  # local import: optional dependency
    agent = laya.load(path) if path else laya.Router()
    out = []
    for i, r in enumerate(rows):
        res = agent.predict(laya_state(r), QUESTION)
        out.append(float(res["answers"]["replied"]["noul"]))
        if (i + 1) % 500 == 0:
            print(f"laya {i+1}/{len(rows)}", flush=True)
    return np.array(out)


def platt(p_train: np.ndarray, y_train: np.ndarray, p_dev: np.ndarray) -> np.ndarray:
    z = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))  # noqa: E731
    m = LogisticRegression(C=1e6, max_iter=1000).fit(z(p_train)[:, None], y_train)
    return m.predict_proba(z(p_dev)[:, None])[:, 1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["base-rate", "statistical"])
    ap.add_argument("--calib-n", type=int, default=4000, help="G-train instances used to recalibrate Laya")
    ap.add_argument("--laya-ft-path", default=None, help="fine-tuned Laya checkpoint dir (laya-ft arm)")
    ap.add_argument("--out", type=Path, default=ROOT / "results/decision_models.json")
    a = ap.parse_args()
    train, dev = load("G-train"), load("G-dev")
    y = np.array([r["replied"] for r in dev], dtype=float)
    res = json.loads(a.out.read_text()) if a.out.exists() else {}
    for name in a.models:
        if name == "base-rate":
            p = np.full(len(dev), np.mean([r["replied"] for r in train]))
        elif name == "statistical":
            p = statistical(train, dev)
        elif name in ("laya-zs", "laya-zs-cal"):
            p = laya_probs(dev)
            res["laya-zs"] = score(y, p)
            if name == "laya-zs-cal" or "laya-zs-cal" in a.models:
                sub = train[: a.calib_n]
                p = platt(laya_probs(sub), np.array([r["replied"] for r in sub], float), p)
                name = "laya-zs-cal"
        elif name in ("laya-ft", "laya-ft-cal"):
            p = laya_probs(dev, path=a.laya_ft_path)
            res["laya-ft"] = score(y, p)
            if name == "laya-ft-cal":  # Platt on the natural-rate holdout the fine-tune never saw
                cal = load("G-train-cal")
                p = platt(laya_probs(cal, path=a.laya_ft_path), np.array([r["replied"] for r in cal], float), p)
        else:
            raise SystemExit(f"unknown model {name}")
        res[name] = score(y, p)
        print(name, json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in res[name].items()}), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    from simulator.runlog import Run
    cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}
    cfg["question"] = QUESTION
    run = Run("decision_models", cfg, inputs=[DATA / "G-train.jsonl", DATA / "G-dev.jsonl"],
              models=["convaiinnovations/laya"] if any(m.startswith("laya") for m in a.models) else [],
              manifest_path=a.out.with_suffix(f".{'+'.join(a.models)}.manifest.json"))
    run.outputs, run.metrics = [a.out], {m: res.get(m) for m in a.models}
    if a.laya_ft_path:
        run.inputs.append(Path(a.laya_ft_path) / "model.safetensors")
    run.write()


if __name__ == "__main__":
    main()
