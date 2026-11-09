"""Behavioral calibration ablation (P0), development data only.

Arms, all on the same scenario and seeds:
  uncalibrated   hand-set author priors (docs/engine_progress.md), rule decisions
  structural     + the enron_v1 overlay, pooled (calibration/profiles/enron_v1.json)
  archetypes     + per-agent behavioral archetypes (sampled by archetype share)
  full           + the adapted LLM writer (needs a live endpoint: --llm-url;
                 otherwise reported as pending)

Arms 1-3 use rule-mode template text, so text is constant across them and
the comparison is structural only: per-statistic distances against Enron
D_G-dev and the structure-only discriminator (simulator/evaluation/
structural.py). A real-vs-real drift control (D_G-train's last dense
three months against D_G-dev's core Jul-Sep 2001) gives the discriminator's floor.

Run: python -m simulator.evaluation.calibration_ablation --seeds 20 \
       [--llm-url URL --llm-model NAME --llm-cache PATH]
Outputs: results/calibration_ablation.json (+ .manifest.json); raw corpora
under results/calibration_ablation/raw/ (gitignored).
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from simulator.evaluation import structural as S

ROOT = Path(__file__).resolve().parents[2]
SCENARIO = "simulator/scenario/scenarios/houston_oil_2025.yaml"
ARMS = {
    "uncalibrated": [],
    "structural": ["--calibration", "enron_v1"],
    "archetypes": ["--calibration", "enron_v1", "--archetypes", "sampled"],
    "full": ["--calibration", "enron_v1", "--archetypes", "sampled", "--writer", "llm"],
}


def _gen(args) -> str:
    scenario, arm, extra, seed, raw = args
    from simulator.generate import main as gen
    out = Path(raw) / f"{arm}_s{seed}"
    if not (out / "stats.json").exists():
        gen([scenario, "--seed", str(seed), "--out", str(out), "--no-index", *extra])
    return str(out)


def row(name: str, res: dict) -> dict:
    d = res["distances"]
    disc = res["discriminator"]
    return {"arm": name, "reply_rate": d["reply_rate"]["sim"], "reply_rate_real": d["reply_rate"]["real"],
            "ks_latency": d["latency_ks"], "ks_degree": d["degree_ks"],
            "path_length": d["path_length"]["sim"], "path_length_real": d["path_length"]["real"],
            "ks_volume": d["volume_ks"], "ks_thread_length": d["thread_length_ks"], "ks_to_new": d["to_new_ks"],
            "rhythm_js": d["rhythm_js"], "reciprocity": d["reciprocity"]["sim"],
            "reciprocity_real": d["reciprocity"]["real"], "clustering": d["clustering"]["sim"],
            "clustering_real": d["clustering"]["real"], "cc_share": d["cc_share"]["sim"],
            "external_share": d["external_share"]["sim"],
            "delta_meta_mailbox": disc["mailbox"].get("delta"), "auroc_mailbox": disc["mailbox"].get("auroc"),
            "auroc_mailbox_ci95": disc["mailbox"].get(disc["mailbox"].get("primary", "gbt"), {}).get("ci95"),
            "delta_meta_group": disc["group"].get("delta"), "auroc_group": disc["group"].get("auroc"),
            "n_mailbox": [disc["mailbox"].get("n_real"), disc["mailbox"].get("n_sim")],
            "n_group": [disc["group"].get("n_real"), disc["group"].get("n_sim")],
            "auroc_text_mailbox": (res.get("text_auditor") or {}).get("mailbox", {}).get("auroc"),
            "auroc_text_group": (res.get("text_auditor") or {}).get("group", {}).get("auroc")}


def markdown(rows: list[dict]) -> str:
    f = lambda x: "-" if x is None else f"{x:.3f}"  # noqa: E731
    head = ("| Arm | Reply rate | KS latency | KS degree | Path length | KS volume | KS thread len | KS To | "
            "Rhythm JS | Reciprocity | AUROC mailbox | Δ_meta mailbox | AUROC group | Δ_meta group |")
    lines = [head, "|" + "---|" * 14]
    for r in rows:
        lines.append(f"| {r['arm']} | {f(r['reply_rate'])} | {f(r['ks_latency'])} | {f(r['ks_degree'])} | "
                     f"{f(r['path_length'])} | {f(r['ks_volume'])} | {f(r['ks_thread_length'])} | {f(r['ks_to_new'])} | "
                     f"{f(r['rhythm_js'])} | {f(r['reciprocity'])} | {f(r['auroc_mailbox'])} | "
                     f"{f(r['delta_meta_mailbox'])} | {f(r['auroc_group'])} | {f(r['delta_meta_group'])} |")
    r = rows[0]
    lines.append(f"| Enron D_G-dev | {f(r['reply_rate_real'])} | 0 | 0 | {f(r['path_length_real'])} | 0 | 0 | 0 | 0 | "
                 f"{f(r['reciprocity_real'])} | 0.5 | 0 | 0.5 | 0 |")
    return "\n".join(lines)


CONTROL_WINDOW = ("2001-02-01", "2001-05-01")


def real_control(real: S.Table, seed: int) -> dict:
    """Drift control: the last dense three months of D_G-train (Feb-Apr 2001)
    against D_G-dev's core (Jul-Sep 2001), both real Enron."""
    tr = S.load_real("enron", "G-train", window=CONTROL_WINDOW)
    for r in tr.rows:
        r["run"] = "train"
    return S.compare(real, [tr], 1.0, seed=seed)


def text_auditor(real: S.Table, sim: S.Table, seed: int = 0) -> dict:
    """Out-of-fold TF-IDF (word 1-2 + char 2-5) logistic regression on the
    joint text of the same mailbox and thread packets the structure auditor
    scores: how detectable the language is on its own."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline, make_union

    from simulator.evaluation.sealed_e2e import balance, packets, text_of
    out = {}
    for unit in ("mailbox", "group"):
        pr, ps = balance(packets(real, unit, seed), packets(sim, unit, seed))
        if min(len(pr), len(ps)) < 10:
            out[unit] = {"auroc": None, "n": [len(pr), len(ps)]}
            continue
        model = make_pipeline(make_union(TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000),
                                         TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                                                         max_features=50000)),
                              LogisticRegression(max_iter=2000))
        y = [0] * len(pr) + [1] * len(ps)
        p = cross_val_predict(model, [text_of(x) for x in pr + ps], y,
                              cv=StratifiedKFold(5, shuffle=True, random_state=seed), method="predict_proba")[:, 1]
        auc = float(roc_auc_score(y, p))
        out[unit] = {"auroc": auc, "delta": 2 * (auc - 0.5), "n": [len(pr), len(ps)]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m simulator.evaluation.calibration_ablation")
    ap.add_argument("--scenario", default=SCENARIO)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--arms", nargs="+", default=["uncalibrated", "structural", "archetypes", "full"])
    ap.add_argument("--raw", type=Path, default=ROOT / "results/calibration_ablation/raw")
    ap.add_argument("--out", type=Path, default=ROOT / "results/calibration_ablation.json")
    ap.add_argument("--llm-url", default=None)
    ap.add_argument("--llm-model", default="pkg-sim")
    ap.add_argument("--llm-cache", default=None)
    ap.add_argument("--full-seeds", type=int, default=None, help="seeds for the LLM arm (default: --seeds)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-control", action="store_true")
    ap.add_argument("--text", action="store_true", help="also run an out-of-fold text auditor on the same packets")
    a = ap.parse_args()
    from simulator.runlog import Run
    a.raw.mkdir(parents=True, exist_ok=True)
    cfg = {k: str(v) for k, v in vars(a).items()}
    with Run("calibration_ablation", cfg, inputs=[Path(a.scenario), ROOT / "calibration/profiles/enron_v1.json"],
             manifest_path=a.out.with_suffix(".manifest.json"), index=False) as run:
        real = S.load_real("enron", "G-dev")
        if a.text:
            from simulator.evaluation.sealed_e2e import real_bodies
            bodies = real_bodies({r["id"] for r in real.rows})
            for r in real.rows:
                r["body"] = bodies.get(r["id"], "")
        results, rows, pending = {}, [], {}
        for arm in a.arms:
            extra = list(ARMS[arm])
            n = a.seeds
            if arm == "full":
                done = sorted(a.raw.glob("full_s*/stats.json"))
                if not a.llm_url and not done:
                    pending[arm] = "needs a live LLM writer endpoint (--llm-url); hook ready"
                    continue
                if not a.llm_url:  # evaluate the LLM-writer corpora already generated
                    a.full_seeds = len(done)
                extra += ["--llm-url", a.llm_url or "unused", "--llm-model", a.llm_model]
                if a.llm_cache:
                    extra += ["--llm-cache", a.llm_cache]
                n = a.full_seeds or a.seeds
            jobs = [(a.scenario, arm, extra, s, str(a.raw)) for s in range(n)]
            if arm == "full":
                dirs = [_gen(j) for j in jobs]
            else:
                with Pool(a.workers) as pool:
                    dirs = pool.map(_gen, jobs)
            res = S.compare(real, [S.load_sim(d) for d in dirs], seed=0)
            res["runs"] = [Path(d).name for d in dirs]
            if a.text:
                res["text_auditor"] = text_auditor(real, S.concat([S.load_sim(d) for d in dirs]))
            results[arm] = res
            rows.append(row(arm, res))
            print(json.dumps(rows[-1]), flush=True)
        if not a.no_control:
            results["control_real_vs_real"] = real_control(real, 0)
            rows.append(row("control: real Feb-Apr 2001 vs D_G-dev", results["control_real_vs_real"]))
        out = {"scenario": a.scenario, "seeds": a.seeds, "real": "enron G-dev", "real_window": S.CORE_WINDOWS[("enron", "G-dev")], "control_window": CONTROL_WINDOW,
               "table": rows, "pending": pending, "arms": results, "markdown": markdown(rows)}
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, indent=1, default=float))
        run.outputs = [a.out]
        run.metrics = {r["arm"]: {k: r[k] for k in ("reply_rate", "ks_latency", "ks_degree", "path_length",
                                                    "delta_meta_mailbox", "delta_meta_group")} for r in rows}
        run.notes["pending"] = pending
    print(out["markdown"])


if __name__ == "__main__":
    main()
