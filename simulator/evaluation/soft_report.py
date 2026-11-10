"""Soft, continuous realism reporting for source auditors (no pass/fail margin).

Realism is reported the way membership-inference attacks are: how well a
prespecified auditor separates generated from real packets, as a full
operating characteristic, with uncertainty, next to the same auditor's
separation of two real periods (the drift reference). There is no
equivalence margin and no verdict.

For auditor scores p on labels y (1 = generated, 0 = real):
  auroc, delta = 2 (AUROC - 0.5)      point estimates
  auroc_ci95, delta_ci95              bootstrap 95% percentile intervals
  tpr_at_fpr {0.01, 0.05, 0.10}       TPR at the largest threshold with
                                      FPR <= alpha, each with its interval
  roc {fpr, tpr}                      the ROC curve on a fixed FPR grid
                                      (log-spaced below 0.1) plus the
                                      exact curve's vertices when small
The bootstrap resamples clusters within each class when `clusters` is given
(generated packets: their run; real packets: their sender), else packets;
2,000 resamples by default.

`expected_halfwidth` gives the Hanley-McNeil 95% half-width of AUROC (and Delta)
for n packets per side, the planning figure for run counts.
"""

from __future__ import annotations

import math

import numpy as np

FPRS = (0.01, 0.05, 0.10)
ROC_GRID = tuple(sorted({*np.round(np.logspace(-3, -1, 13), 5).tolist(), *np.round(np.linspace(0.1, 1.0, 19), 4)
                         .tolist(), 0.0}))


def _roc(y: np.ndarray, p: np.ndarray):
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y, p)
    return fpr, tpr


def tpr_at(fpr: np.ndarray, tpr: np.ndarray, alpha: float) -> float:
    ok = fpr <= alpha + 1e-12
    return float(tpr[ok].max()) if ok.any() else 0.0


def _metrics(y, p) -> tuple[float, list[float]]:
    from sklearn.metrics import roc_auc_score
    auc = float(roc_auc_score(y, p))
    fpr, tpr = _roc(y, p)
    return auc, [tpr_at(fpr, tpr, a) for a in FPRS]


def _resample(idx_by_cluster: list[np.ndarray], rng) -> np.ndarray:
    pick = rng.integers(0, len(idx_by_cluster), len(idx_by_cluster))
    return np.concatenate([idx_by_cluster[i] for i in pick])


def soft_metrics(y, p, clusters=None, *, n_boot: int = 2000, seed: int = 0) -> dict:
    y, p = np.asarray(y, int), np.asarray(p, float)
    if len(set(y.tolist())) < 2:
        return {"error": "one class only", "n": [int((y == 0).sum()), int((y == 1).sum())]}
    auc, tprs = _metrics(y, p)
    fpr, tpr = _roc(y, p)
    rng = np.random.default_rng(seed)
    groups = []
    for cls in (0, 1):
        ii = np.where(y == cls)[0]
        if clusters is None:
            groups.append([np.array([i]) for i in ii])
        else:
            c = np.asarray(clusters, dtype=object)[ii]
            groups.append([ii[c == k] for k in dict.fromkeys(c.tolist())])
    boots_auc, boots_tpr = [], []
    for _ in range(n_boot):
        idx = np.concatenate([_resample(groups[0], rng), _resample(groups[1], rng)])
        a, t = _metrics(y[idx], p[idx])
        boots_auc.append(a)
        boots_tpr.append(t)
    lo, hi = np.percentile(boots_auc, [2.5, 97.5])
    bt = np.array(boots_tpr)
    grid = np.array(ROC_GRID)
    roc_grid = [float(tpr[fpr <= g + 1e-12].max()) for g in grid]
    out = {"auroc": auc, "auroc_ci95": [float(lo), float(hi)], "delta": 2 * (auc - 0.5),
           "delta_ci95": [float(2 * (lo - 0.5)), float(2 * (hi - 0.5))],
           "tpr_at_fpr": {f"{a:g}": {"tpr": tprs[j], "ci95": [float(np.percentile(bt[:, j], 2.5)),
                                                               float(np.percentile(bt[:, j], 97.5))]}
                          for j, a in enumerate(FPRS)},
           "roc": {"fpr": [float(g) for g in grid], "tpr": roc_grid},
           "n_real": int((y == 0).sum()), "n_sim": int((y == 1).sum()),
           "bootstrap": {"unit": "cluster" if clusters is not None else "packet", "n_boot": n_boot,
                         "clusters": [len(groups[0]), len(groups[1])]}}
    if len(fpr) <= 400:
        out["roc_exact"] = {"fpr": [round(float(x), 5) for x in fpr], "tpr": [round(float(x), 5) for x in tpr]}
    return out


def expected_halfwidth(n_real: int, n_sim: int, auroc: float = 0.5, z: float = 1.96) -> dict:
    """Hanley-McNeil (1982) 95% half-width of AUROC and of Delta = 2(AUROC - 0.5)
    for independent packets; clustered packets widen it (design effect)."""
    a = min(max(auroc, 1e-6), 1 - 1e-6)
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    var = (a * (1 - a) + (n_sim - 1) * (q1 - a * a) + (n_real - 1) * (q2 - a * a)) / (n_real * n_sim)
    hw = z * math.sqrt(max(var, 0.0))
    return {"auroc_halfwidth": hw, "delta_halfwidth": 2 * hw}


def summary_row(m: dict) -> str:
    """One-line text rendering: AUROC [CI]  Delta [CI]  TPR@1/5/10% FPR."""
    if "auroc" not in m:
        return m.get("error", "-")
    t = m["tpr_at_fpr"]
    return (f"AUROC {m['auroc']:.3f} [{m['auroc_ci95'][0]:.3f}, {m['auroc_ci95'][1]:.3f}]  "
            f"Δ {m['delta']:.3f} [{m['delta_ci95'][0]:.3f}, {m['delta_ci95'][1]:.3f}]  "
            f"TPR@FPR 1/5/10%: {t['0.01']['tpr']:.2f} / {t['0.05']['tpr']:.2f} / {t['0.1']['tpr']:.2f}")
