"""Behavioral calibration ablation (P0), development data only.

Arms, all on the same scenario and seeds:
  uncalibrated   hand-set author priors (docs/engine_progress.md), rule decisions
  structural     + the enron_v1 overlay, pooled (calibration/profiles/enron_v1.json;
                 low-fidelity agents: enron_v1_lofi.json)
  archetypes     + per-agent behavioral archetypes (sampled by archetype share)
  full           + the adapted LLM writer (needs a live endpoint: --llm-url;
                 otherwise reported as pending)

Arms 1-3 use rule-mode template text. Per arm: per-statistic distances to
Enron D_G-dev, and three out-of-fold auditors on the same mailbox and thread
packets, each reported softly (simulator/evaluation/soft_report.py: AUROC,
Delta, 95% cluster-bootstrap intervals, ROC, TPR at 1/5/10% FPR):
  structure     header/timing features (structural.py), the stronger of
                logistic regression and gradient-boosted trees
  text          TF-IDF word 1-2 + char 2-5 (sees topic and style)
  text_masked   the topic-neutral auditor (topic_mask.py: style only)
Folds are grouped by cluster (generated run, real sender). A real-vs-real
drift reference (D_G-train's last dense three months against D_G-dev's core)
runs the same auditors.

Run: python -m simulator.evaluation.calibration_ablation --seeds 20 --text \
       [--scenario simulator/scenario/scenarios/meridian_2001.yaml] [--llm-url URL ...]
Outputs: results/calibration_ablation[_<scenario>].json (+ .manifest.json);
raw corpora under results/calibration_ablation/raw/ (gitignored).
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from simulator.evaluation import structural as S

ROOT = Path(__file__).resolve().parents[2]
SCENARIO = "simulator/scenario/scenarios/meridian_2001.yaml"
ARMS = {
    "uncalibrated": [],
    "structural": ["--calibration", "enron_v1"],
    "archetypes": ["--calibration", "enron_v1", "--archetypes", "sampled"],
    "full": ["--calibration", "enron_v1", "--archetypes", "sampled", "--writer", "llm"],
}
CONTROL_WINDOW = ("2001-02-01", "2001-05-01")


def _gen(args) -> str:
    scenario, arm, extra, seed, raw = args
    from simulator.generate import main as gen
    out = Path(raw) / f"{arm}_s{seed}"
    if not (out / "stats.json").exists():
        gen([scenario, "--seed", str(seed), "--out", str(out), "--no-index", *extra])
    return str(out)


def _soft(d: dict | None) -> dict:
    d = d or {}
    t = d.get("tpr_at_fpr") or {}
    return {"auroc": d.get("auroc"), "auroc_ci95": d.get("auroc_ci95"), "delta": d.get("delta"),
            "delta_ci95": d.get("delta_ci95"), "tpr_at_1pct": (t.get("0.01") or {}).get("tpr"),
            "tpr_at_5pct": (t.get("0.05") or {}).get("tpr"), "tpr_at_10pct": (t.get("0.1") or {}).get("tpr")}


def row(name: str, res: dict) -> dict:
    d = res["distances"]
    disc = res["discriminator"]
    r = {"arm": name, "reply_rate": d["reply_rate"]["sim"], "reply_rate_real": d["reply_rate"]["real"],
         "ks_latency": d["latency_ks"], "ks_degree": d["degree_ks"],
         "path_length": d["path_length"]["sim"], "path_length_real": d["path_length"]["real"],
         "ks_volume": d["volume_ks"], "ks_thread_length": d["thread_length_ks"], "ks_to_new": d["to_new_ks"],
         "rhythm_js": d["rhythm_js"], "reciprocity": d["reciprocity"]["sim"],
         "reciprocity_real": d["reciprocity"]["real"], "clustering": d["clustering"]["sim"],
         "clustering_real": d["clustering"]["real"], "cc_share": d["cc_share"]["sim"],
         "cc_share_real": d["cc_share"]["real"], "external_share": d["external_share"]["sim"],
         "ks_correspondents": d.get("correspondents_ks"),
         "to_new_mean": res["sim"].get("to_new_mean"), "to_new_mean_real": res["real"].get("to_new_mean"),
         "degree_norm_p50": res["sim"].get("degree_norm_p50"), "degree_norm_p50_real": res["real"].get("degree_norm_p50"),
         "correspondents_p50": res["sim"].get("correspondents_p50"),
         "correspondents_p50_real": res["real"].get("correspondents_p50"),
         "n_mailbox": [disc["mailbox"].get("n_real"), disc["mailbox"].get("n_sim")],
         "n_group": [disc["group"].get("n_real"), disc["group"].get("n_sim")]}
    for unit in ("mailbox", "group"):
        u = disc[unit]
        r[f"structure_{unit}"] = _soft(u.get(u.get("primary", "gbt")))
        for aud in ("text", "text_masked"):
            r[f"{aud}_{unit}"] = _soft(((res.get("text_auditors") or {}).get(unit) or {}).get(aud))
    return r


def markdown(rows: list[dict]) -> str:
    f = lambda x: "-" if x is None else f"{x:.3f}"  # noqa: E731

    def s(m):
        if not m or m.get("auroc") is None:
            return "-"
        return f"{m['auroc']:.3f} [{m['auroc_ci95'][0]:.2f}, {m['auroc_ci95'][1]:.2f}] / {m['tpr_at_5pct']:.2f}"
    head = ("| Arm | Reply rate | KS latency | Reciprocity | Path length | KS degree | To (new) | Cc share | "
            "KS volume | KS thread len | KS correspondents | Rhythm JS | Structure mbox | Structure group | "
            "Text mbox | Text group | Masked mbox | Masked group |")
    lines = [head, "|" + "---|" * 18]
    for r in rows:
        lines.append(f"| {r['arm']} | {f(r['reply_rate'])} | {f(r['ks_latency'])} | {f(r['reciprocity'])} | "
                     f"{f(r['path_length'])} | {f(r['ks_degree'])} | {f(r['to_new_mean'])} | {f(r['cc_share'])} | "
                     f"{f(r['ks_volume'])} | {f(r['ks_thread_length'])} | {f(r['ks_correspondents'])} | "
                     f"{f(r['rhythm_js'])} | {s(r['structure_mailbox'])} | {s(r['structure_group'])} | "
                     f"{s(r['text_mailbox'])} | {s(r['text_group'])} | {s(r['text_masked_mailbox'])} | "
                     f"{s(r['text_masked_group'])} |")
    r = rows[0]
    lines.append(f"| Enron D_G-dev | {f(r['reply_rate_real'])} | 0 | {f(r['reciprocity_real'])} | "
                 f"{f(r['path_length_real'])} | 0 | {f(r['to_new_mean_real'])} | {f(r['cc_share_real'])} | 0 | 0 | 0 | "
                 "0 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |")
    lines.append("")
    lines.append("Auditor cells: out-of-fold AUROC [95% cluster-bootstrap interval] / TPR at 5% FPR.")
    return "\n".join(lines)


def real_control_table() -> S.Table:
    """The last dense three months of D_G-train (Feb-Apr 2001), real Enron."""
    return S.load_real("enron", "G-train", window=CONTROL_WINDOW)


def text_auditors(real: S.Table, sim: S.Table, seed: int = 0, n_boot: int = 1000) -> dict:
    """Out-of-fold plain and topic-neutral text auditors on the joint text of
    the same mailbox and thread packets the structure auditor scores, folds
    grouped by cluster, reported softly."""
    from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

    from simulator.evaluation.sealed_e2e import balance, packets, text_of
    from simulator.evaluation.soft_report import soft_metrics
    from simulator.evaluation.topic_mask import masked_text_model, text_model
    out = {}
    for unit in ("mailbox", "group"):
        pr, ps = balance(packets(real, unit, seed), packets(sim, unit, seed))
        if min(len(pr), len(ps)) < 10:
            out[unit] = {"n": [len(pr), len(ps)]}
            continue
        y = np.array([0] * len(pr) + [1] * len(ps))
        cl = [S.cluster_of(p) for p in pr + ps]
        texts = [text_of(x) for x in pr + ps]
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        out[unit] = {"n": [len(pr), len(ps)]}
        for name, model in (("text", text_model(seed)), ("text_masked", masked_text_model(seed))):
            p = cross_val_predict(model, texts, y, cv=cv, groups=cl, method="predict_proba")[:, 1]
            out[unit][name] = soft_metrics(y, p, cl, n_boot=n_boot, seed=seed)
    return out


def attach_bodies(t: S.Table) -> None:
    from simulator.evaluation.sealed_e2e import real_bodies
    bodies = real_bodies({r["id"] for r in t.rows})
    for r in t.rows:
        r["body"] = bodies.get(r["id"], "")


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m simulator.evaluation.calibration_ablation")
    ap.add_argument("--scenario", default=SCENARIO)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--profile", default="enron_v1", help="calibration profile of the calibrated arms (sim-v1: enron_v3)")
    ap.add_argument("--arms", nargs="+", default=["uncalibrated", "structural", "archetypes", "full"])
    ap.add_argument("--raw", type=Path, default=ROOT / "results/calibration_ablation/raw")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--llm-url", default=None)
    ap.add_argument("--llm-model", default="pkg-sim")
    ap.add_argument("--llm-cache", default=None)
    ap.add_argument("--full-seeds", type=int, default=None, help="seeds for the LLM arm (default: --seeds)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-control", action="store_true")
    ap.add_argument("--text", action="store_true", help="also run the plain and topic-neutral text auditors")
    a = ap.parse_args()
    from simulator.runlog import Run
    scen_id = Path(a.scenario).stem
    if a.out is None:
        a.out = ROOT / ("results/calibration_ablation.json" if scen_id == "houston_oil_2025"
                        else f"results/calibration_ablation_{scen_id}.json")
    raw = a.raw / scen_id if scen_id != "houston_oil_2025" else a.raw
    raw.mkdir(parents=True, exist_ok=True)
    cfg = {k: str(v) for k, v in vars(a).items()}
    with Run("calibration_ablation", cfg, inputs=[Path(a.scenario), ROOT / f"calibration/profiles/{a.profile}.json",
                                                  ROOT / f"calibration/profiles/{a.profile}_lofi.json"],
             manifest_path=a.out.with_suffix(".manifest.json"), index=False) as run:
        real = S.load_real("enron", "G-dev")
        if a.text:
            attach_bodies(real)
        results, rows, pending = {}, [], {}
        for arm in a.arms:
            extra = [a.profile if x == "enron_v1" else x for x in ARMS[arm]]
            n = a.seeds
            if arm == "full":
                done = sorted(raw.glob("full_s*/stats.json"))
                if not a.llm_url and not done:
                    pending[arm] = "needs a live LLM writer endpoint (--llm-url); hook ready"
                    continue
                if not a.llm_url:  # evaluate the LLM-writer corpora already generated
                    a.full_seeds = len(done)
                extra += ["--llm-url", a.llm_url or "unused", "--llm-model", a.llm_model]
                if a.llm_cache:
                    extra += ["--llm-cache", a.llm_cache]
                n = a.full_seeds or a.seeds
            jobs = [(a.scenario, arm, extra, s, str(raw)) for s in range(n)]
            if arm == "full":
                dirs = [_gen(j) for j in jobs]
            else:
                with Pool(a.workers) as pool:
                    dirs = pool.map(_gen, jobs)
            sims = [S.load_sim(d) for d in dirs]
            res = S.compare(real, sims, seed=0)
            res["runs"] = [Path(d).name for d in dirs]
            if a.text:
                res["text_auditors"] = text_auditors(real, S.concat(sims))
            results[arm] = res
            rows.append(row(arm, res))
            print(json.dumps({k: v for k, v in rows[-1].items() if not isinstance(v, dict)}), flush=True)
        if not a.no_control:
            ctl = real_control_table()
            if a.text:
                attach_bodies(ctl)
            res = S.compare(real, [ctl], 1.0, seed=0)
            if a.text:
                res["text_auditors"] = text_auditors(real, ctl)
            results["control_real_vs_real"] = res
            rows.append(row("drift: real Feb-Apr 2001 vs D_G-dev", res))
        out = {"scenario": a.scenario, "seeds": a.seeds, "real": "enron G-dev",
               "real_window": S.CORE_WINDOWS[("enron", "G-dev")], "control_window": CONTROL_WINDOW,
               "reporting": "soft: out-of-fold AUROC, Delta, 95% cluster-bootstrap intervals, ROC, TPR at 1/5/10% FPR",
               "table": rows, "pending": pending, "arms": results, "markdown": markdown(rows)}
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, indent=1, default=float))
        run.outputs = [a.out]
        run.metrics = {r["arm"]: {"reply_rate": r["reply_rate"], "path_length": r["path_length"],
                                  "reciprocity": r["reciprocity"],
                                  **{f"{k}_auroc": (r.get(k) or {}).get("auroc") for k in
                                     ("structure_mailbox", "structure_group", "text_mailbox", "text_group",
                                      "text_masked_mailbox", "text_masked_group")}} for r in rows}
        run.notes["pending"] = pending
    print(out["markdown"])


if __name__ == "__main__":
    main()
