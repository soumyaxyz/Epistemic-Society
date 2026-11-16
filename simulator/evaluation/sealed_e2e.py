"""Sealed end-to-end behavioral evaluation (P0), run once with the final generator.

Question: how detectable are generated mailboxes and groups, by which kind of
auditor, and how does that compare with the detectability of real mail from
another period? Realism is reported as a soft, continuous measure, the way
membership-inference attacks are reported; there is no pass/fail margin.

Protocol (fixed before D_final opens; docs/evaluation_design.md section 5,
docs/calibration.md "Sealed protocol"):

1. Freeze. The generator is a commit with a clean tree plus one arm spec
   (scenario, calibration profile, archetype mode, writer/reader settings).
   The script refuses a dirty tree and writes results/sealed_e2e/LOCK; a
   second sealed run refuses while LOCK exists.
2. Generate. Two disjoint seed ranges of the frozen generator: auditor
   training runs (seeds 2000..) and test runs (seeds 1000..), N each. N is
   chosen for interval width (`soft_report.expected_halfwidth`, the
   rehearsal's realized widths; docs/evaluation_design.md), not for a margin.
3. Real data. Auditors train on D_A-train's core (Oct-Nov 2001) and are
   scored once on D_final's core (Dec 2001-Mar 2002), Enron custodians
   (simulator/evaluation/structural.py CORE_WINDOWS).
4. Packets. Mailbox: one observable sender (Enron custodian / tracked agent
   under `setting.observe: tracked`), one 30-day window from that sender's
   first message, >= 3 sent messages. Group: a thread of 3-30 messages.
   Matching uses design variables only; classes are balanced by seeded
   subsampling, at most 400 per side.
5. Auditors, trained on (A-train real, auditor-training runs) and scored once
   on (D_final real, test runs):
     text          TF-IDF word 1-2 + char 2-5 logistic regression
     text_masked   the topic-neutral auditor: the same family on text with
                   content words, entities, numbers and dates masked
                   (simulator/evaluation/topic_mask.py), plus layout features
     style         the source oracle's stylometric features
     structure     header-and-timing features only: logistic regression
                   (structure_logreg) and gradient-boosted trees (structure_gbt)
     combined      gradient-boosted trees on structure and stylometric
                   features plus the out-of-fold text and masked-text scores
6. Report (simulator/evaluation/soft_report.py), per auditor and scale:
   AUROC and Delta = 2(AUROC - 0.5) with 95% bootstrap intervals (clusters:
   generated packets by run, real packets by sender), the ROC curve, and TPR
   at 1%, 5% and 10% FPR.
7. Drift reference. The same auditor family separates the earlier real
   period (the auditor-training real split) from the held-out real period
   (the test real split), by 5-fold cross-fitting grouped by sender. Each
   generated-vs-real Delta is read against this real-vs-real Delta.
8. Diagnosis. Two grafted hybrids, scored by the locked auditors: real
   headers and timing carrying generated bodies, and generated headers and
   timing carrying real bodies. A generated-body hybrid caught by the text
   auditors and missed by structure locates the tell in language; the
   reverse locates it in structure. The diagnosis ranks auditors by their
   Delta in excess of the drift reference; it never applies a threshold.

`--rehearse` runs the identical pipeline with D_G-train's last dense months
(Feb-Apr 2001) in place of D_A-train and D_G-dev's core in place of D_final.

Run:
  python -m simulator.evaluation.sealed_e2e --rehearse --n 20 --calibration enron_v1 --archetypes sampled
  python -m simulator.evaluation.sealed_e2e --sealed --i-understand-this-opens-d-final \
      --calibration enron_v1 --archetypes sampled --writer llm --llm-url URL --llm-model NAME
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from simulator.evaluation import structural as S
from simulator.evaluation.soft_report import expected_halfwidth, soft_metrics, summary_row

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/sealed_e2e"
SCENARIO = "simulator/scenario/scenarios/meridian_2001.yaml"
N_RUNS = 40
CAP = 400
SEED_TEST, SEED_AUDIT = 1000, 2000
REHEARSAL = {"audit_real": ("G-train", ("2001-02-01", "2001-05-01")), "test_real": ("G-dev", None)}
SEALED = {"audit_real": ("A-train", None), "test_real": ("final", None)}
AUDITORS = ("text", "text_masked", "style", "structure_logreg", "structure_gbt", "combined")


# ------------------------------------------------------------------ data
def real_bodies(ids: set[str]) -> dict[str, str]:
    out = {}
    with (S.PROC / "enron_messages.jsonl").open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["message_id"] in ids:
                out[d["message_id"]] = d["body"] or ""
    return out


def load_real_split(split: str, window, allow_locked: bool, threads: str = "subject") -> S.Table:
    t = S.load_real("enron", split, window=window, allow_locked=allow_locked, threads=threads)
    bodies = real_bodies({r["id"] for r in t.rows})
    for r in t.rows:
        r["body"] = bodies.get(r["id"], "")
    return t


def _gen(args) -> str:
    scenario, extra, seed, raw = args
    from simulator.generate import main as gen
    out = Path(raw) / f"s{seed}"
    if not (out / "stats.json").exists():
        gen([scenario, "--seed", str(seed), "--out", str(out), "--no-index", *extra])
    return str(out)


def generate(scenario: str, extra: list[str], seeds: list[int], raw: Path, workers: int, serial: bool) -> S.Table:
    raw.mkdir(parents=True, exist_ok=True)
    jobs = [(scenario, extra, s, str(raw)) for s in seeds]
    if serial:
        dirs = [_gen(j) for j in jobs]
    else:
        with Pool(workers) as pool:
            dirs = pool.map(_gen, jobs)
    return S.concat([S.load_sim(d) for d in dirs])


# --------------------------------------------------------------- packets
def packets(t: S.Table, unit: str, seed: int) -> list[list[dict]]:
    ps = S.mailbox_packets(t, set()) if unit == "mailbox" else S.thread_packets(t)
    random.Random(seed).shuffle(ps)
    return ps


def balance(a: list, b: list) -> tuple[list, list]:
    n = min(len(a), len(b), CAP)
    return a[:n], b[:n]


def cluster_of(p: list[dict]) -> str:
    """Bootstrap cluster: a generated packet's run, a real packet's (first) sender."""
    return p[0].get("run") or p[0]["sender"]


def struct_X(ps, t: S.Table, unit: str, replied: set) -> np.ndarray:
    if unit == "mailbox":
        return np.array([S.mailbox_features(p, t, replied) for p in ps]).reshape(-1, len(S.MAILBOX_FEATURES))
    return np.array([S.thread_features(p, t) for p in ps]).reshape(-1, len(S.THREAD_FEATURES))


TEXT_CAP = 20_000  # characters of a packet's joint text the text auditors read (the packet's first messages)


def text_of(p: list[dict]) -> str:
    return "\n\n".join(r.get("body", "") for r in p)[:TEXT_CAP]


def stylo_X(ps) -> np.ndarray:
    from simulator.evaluation.source_oracle import features_from_text
    return np.array([features_from_text(text_of(p)) for p in ps]).reshape(-1, 5)


# --------------------------------------------------------------- auditors
def _gbt(seed: int = 0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=seed)


def _lr():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


class Auditors:
    """Locked auditors: fitted once on the auditor-training packets."""

    def fit(self, Xs, Xt, texts, y, seed: int = 0):
        from sklearn.model_selection import StratifiedKFold, cross_val_predict
        from simulator.evaluation.topic_mask import masked_text_model, text_model
        self.text = text_model(seed).fit(texts, y)
        self.masked = masked_text_model(seed).fit(texts, y)
        self.stylo = _lr().fit(Xt, y)
        self.struct_lr = _lr().fit(Xs, y)
        self.struct_gbt = _gbt(seed).fit(Xs, y)
        # the combined model sees the text scores out of fold, so it does not trust an overfitted score
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        oof_t = cross_val_predict(text_model(seed), texts, y, cv=cv, method="predict_proba")[:, 1]
        oof_m = cross_val_predict(masked_text_model(seed), texts, y, cv=cv, method="predict_proba")[:, 1]
        self.combined = _gbt(seed).fit(np.column_stack([Xs, Xt, oof_t, oof_m]), y)
        return self

    def score(self, Xs, Xt, texts) -> dict[str, np.ndarray]:
        pt = self.text.predict_proba(texts)[:, 1]
        pm = self.masked.predict_proba(texts)[:, 1]
        return {"text": pt, "text_masked": pm, "style": self.stylo.predict_proba(Xt)[:, 1],
                "structure_logreg": self.struct_lr.predict_proba(Xs)[:, 1],
                "structure_gbt": self.struct_gbt.predict_proba(Xs)[:, 1],
                "combined": self.combined.predict_proba(np.column_stack([Xs, Xt, pt, pm]))[:, 1]}


def crossfit_scores(Xs, Xt, texts, y, groups, seed: int = 0, k: int = 5) -> dict[str, np.ndarray]:
    """Out-of-fold scores of the whole auditor family, folds grouped (by sender).
    The combined auditor is stacked on the same folds: its text inputs are
    the out-of-fold text and masked-text scores."""
    from sklearn.model_selection import GroupKFold
    from simulator.evaluation.topic_mask import masked_text_model, text_model
    n = len(y)
    out = {a: np.zeros(n) for a in AUDITORS}
    texts = np.asarray(texts, dtype=object)
    k = min(k, len(set(groups)))
    folds = [(tr, te) for tr, te in GroupKFold(n_splits=k).split(Xs, y, groups) if len(set(y[tr].tolist())) == 2]
    for tr, te in folds:
        tt, tv = list(texts[tr]), list(texts[te])
        out["text"][te] = text_model(seed).fit(tt, y[tr]).predict_proba(tv)[:, 1]
        out["text_masked"][te] = masked_text_model(seed).fit(tt, y[tr]).predict_proba(tv)[:, 1]
        out["style"][te] = _lr().fit(Xt[tr], y[tr]).predict_proba(Xt[te])[:, 1]
        out["structure_logreg"][te] = _lr().fit(Xs[tr], y[tr]).predict_proba(Xs[te])[:, 1]
        out["structure_gbt"][te] = _gbt(seed).fit(Xs[tr], y[tr]).predict_proba(Xs[te])[:, 1]
    Z = np.column_stack([Xs, Xt, out["text"], out["text_masked"]])
    for tr, te in folds:
        out["combined"][te] = _gbt(seed).fit(Z[tr], y[tr]).predict_proba(Z[te])[:, 1]
    return out


def graft(struct_ps: list[list[dict]], body_ps: list[list[dict]], seed: int) -> list[list[dict]]:
    """Packets with the headers/timing of `struct_ps` and bodies drawn from `body_ps`."""
    pool = [r.get("body", "") for p in body_ps for r in p if r.get("body")]
    random.Random(seed).shuffle(pool)
    out, k = [], 0
    for p in struct_ps:
        q = []
        for r in p:
            q.append({**r, "body": pool[k % len(pool)] if pool else ""})
            k += 1
        out.append(q)
    return out


def _unit_data(real: S.Table, sim: S.Table, unit: str, seed: int):
    pr, ps = balance(packets(real, unit, seed), packets(sim, unit, seed))
    rr, rs = S.reply_pairs(real)["replied_ids"], S.reply_pairs(sim)["replied_ids"]
    Xs = np.vstack([struct_X(pr, real, unit, rr), struct_X(ps, sim, unit, rs)])
    Xt = np.vstack([stylo_X(pr), stylo_X(ps)])
    texts = [text_of(p) for p in pr + ps]
    y = np.array([0] * len(pr) + [1] * len(ps))
    return pr, ps, Xs, Xt, texts, y, (rr, rs)


def drift_control(early: S.Table, late: S.Table, seed: int = 0, n_boot: int = 2000) -> dict:
    """Real-vs-real reference on the same auditor family: early period (label 0)
    against the held-out period (label 1), 5-fold cross-fitting grouped by sender."""
    for r in late.rows:
        r["run"] = ""
    out = {}
    for unit in ("mailbox", "group"):
        pe, pl, Xs, Xt, texts, y, _ = _unit_data(early, late, unit, seed)
        if min(len(pe), len(pl)) < 10:
            out[unit] = {"error": f"too few packets ({len(pe)}, {len(pl)})"}
            continue
        groups = [cluster_of(p) for p in pe + pl]
        sc = crossfit_scores(Xs, Xt, texts, y, groups, seed)
        out[unit] = {"n": [len(pe), len(pl)],
                     "auditors": {a: soft_metrics(y, sc[a], groups, n_boot=n_boot, seed=seed) for a in AUDITORS}}
    return out


def evaluate(audit_real: S.Table, audit_sim: S.Table, test_real: S.Table, test_sim: S.Table, seed: int = 0,
             n_boot: int = 2000) -> dict:
    res = {}
    for unit in ("mailbox", "group"):
        ar, asim, Xs, Xt, texts, y, _ = _unit_data(audit_real, audit_sim, unit, seed)
        tr, tsim, Xs_t, Xt_t, texts_t, y_t, (rr_t, rs_t) = _unit_data(test_real, test_sim, unit, seed + 1)
        if min(len(ar), len(tr)) < 10:
            res[unit] = {"error": f"too few packets (audit {len(ar)}, test {len(tr)})"}
            continue
        aud = Auditors().fit(Xs, Xt, texts, y, seed)
        scores = aud.score(Xs_t, Xt_t, texts_t)
        cl = [cluster_of(p) for p in tr + tsim]
        out = {"n_audit": [len(ar), len(asim)], "n_test": [len(tr), len(tsim)],
               "auditors": {k: soft_metrics(y_t, v, cl, n_boot=n_boot, seed=seed) for k, v in scores.items()}}
        # diagnosis: grafted hybrids, scored as "generated" (1) against the real test packets (0)
        hyb = {"real_structure_generated_text": graft(tr, tsim, seed),
               "generated_structure_real_text": graft(tsim, tr, seed)}
        out["hybrids"] = {}
        for name, hp in hyb.items():
            src_t, src_r = (test_real, rr_t) if name.startswith("real_structure") else (test_sim, rs_t)
            Xs_h = np.vstack([struct_X(tr, test_real, unit, rr_t), struct_X(hp, src_t, unit, src_r)])
            Xt_h = np.vstack([stylo_X(tr), stylo_X(hp)])
            th = [text_of(p) for p in tr + hp]
            yh = np.array([0] * len(tr) + [1] * len(hp))
            sc = aud.score(Xs_h, Xt_h, th)
            clh = [cluster_of(p) for p in tr + hp]
            out["hybrids"][name] = {k: soft_metrics(yh, sc[k], clh, n_boot=n_boot, seed=seed)
                                    for k in ("text", "text_masked", "structure_gbt", "combined")}
        res[unit] = out
    return res


def diagnose(units: dict, drift: dict) -> dict:
    """Rank auditors by Delta in excess of the real-vs-real drift Delta, and
    summarize the hybrids; descriptive only."""
    out = {}
    for unit, u in units.items():
        if "auditors" not in u:
            continue
        d = (drift.get(unit) or {}).get("auditors") or {}
        excess = {a: {"delta": m["delta"], "delta_ci95": m["delta_ci95"],
                      "drift_delta": d.get(a, {}).get("delta"),
                      "excess_over_drift": m["delta"] - d[a]["delta"] if a in d and "delta" in d[a] else None}
                  for a, m in u["auditors"].items()}
        ranked = sorted((a for a in excess if excess[a]["excess_over_drift"] is not None),
                        key=lambda a: -excess[a]["excess_over_drift"])
        h = u.get("hybrids", {})
        g = h.get("real_structure_generated_text", {})
        s = h.get("generated_structure_real_text", {})
        out[unit] = {"by_auditor": excess, "ranked_by_excess": ranked,
                     "language_tell": {k: g.get(k, {}).get("delta") for k in ("text", "text_masked", "structure_gbt")},
                     "structure_tell": {k: s.get(k, {}).get("delta") for k in ("text", "text_masked",
                                                                                 "structure_gbt")}}
    return out


def git_state() -> dict:
    commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
                                         text=True).strip())
    return {"commit": commit, "dirty": dirty}


def report_text(res: dict) -> str:
    lines = []
    for unit in ("mailbox", "group"):
        u = res["units"].get(unit, {})
        d = (res["drift_control"].get(unit) or {}).get("auditors", {})
        lines.append(f"[{unit}] n_test={u.get('n_test')}")
        for a in AUDITORS:
            if a in u.get("auditors", {}):
                lines.append(f"  {a:17s} gen  {summary_row(u['auditors'][a])}")
            if a in d:
                lines.append(f"  {'':17s} drift {summary_row(d[a])}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m simulator.evaluation.sealed_e2e")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--rehearse", action="store_true")
    mode.add_argument("--sealed", action="store_true")
    ap.add_argument("--i-understand-this-opens-d-final", dest="confirm", action="store_true")
    ap.add_argument("--scenario", default=SCENARIO)
    ap.add_argument("--n", type=int, default=N_RUNS)
    ap.add_argument("--calibration", default=None)
    ap.add_argument("--archetypes", default="off")
    ap.add_argument("--writer", default="template")
    ap.add_argument("--reader", default="identity")
    ap.add_argument("--llm-url", default=None)
    ap.add_argument("--llm-model", default="pkg-sim")
    ap.add_argument("--llm-cache", default=None)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--tag", default=None, help="output name (default: rehearsal / sealed)")
    a = ap.parse_args()
    if a.sealed:
        g = git_state()
        if not a.confirm:
            raise SystemExit("--sealed opens D_A-train and D_final; pass --i-understand-this-opens-d-final")
        if g["dirty"]:
            raise SystemExit("the generator must be a clean commit")
        if (OUT / "LOCK").exists():
            raise SystemExit(f"sealed evaluation already ran: {(OUT / 'LOCK').read_text()}")
    plan = SEALED if a.sealed else REHEARSAL
    tag = a.tag or ("sealed" if a.sealed else "rehearsal")
    extra = ["--writer", a.writer, "--reader", a.reader]
    if a.calibration:
        extra += ["--calibration", a.calibration, "--archetypes", a.archetypes]
    if a.llm_url:
        extra += ["--llm-url", a.llm_url, "--llm-model", a.llm_model]
    if a.llm_cache:
        extra += ["--llm-cache", a.llm_cache]
    serial = a.writer == "llm" or a.reader == "llm"
    from simulator.runlog import Run
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{tag}.json"
    with Run(f"sealed_e2e_{tag}", {k: str(v) for k, v in vars(a).items()}, inputs=[Path(a.scenario)],
             manifest_path=out.with_suffix(".manifest.json"), index=a.sealed) as run:
        if a.sealed:
            (OUT / "LOCK").write_text(json.dumps(git_state()))
        raw = OUT / "raw" / tag
        test_sim = generate(a.scenario, extra, list(range(SEED_TEST, SEED_TEST + a.n)), raw / "test", a.workers, serial)
        audit_sim = generate(a.scenario, extra, list(range(SEED_AUDIT, SEED_AUDIT + a.n)), raw / "audit", a.workers,
                             serial)
        audit_real = load_real_split(*plan["audit_real"], allow_locked=a.sealed)
        test_real = load_real_split(*plan["test_real"], allow_locked=a.sealed)
        units = evaluate(audit_real, audit_sim, test_real, test_sim, n_boot=a.n_boot)
        drift = drift_control(audit_real, test_real, n_boot=a.n_boot)
        res = {"mode": tag, "generator": git_state(), "arm": extra, "scenario": a.scenario, "n_runs": a.n,
               "reporting": "soft: AUROC, Delta = 2(AUROC - 0.5), 95% cluster-bootstrap intervals, ROC, "
                            "TPR at 1/5/10% FPR; no pass/fail margin",
               "audit_real": audit_real.source, "test_real": test_real.source,
               "planned_halfwidth_at_cap": {f"auroc={x}": expected_halfwidth(CAP, CAP, x) for x in (0.5, 0.75, 0.9)},
               "structure_stats": {"test_real": S.scalars(S.summarize(test_real)),
                                   "test_sim": S.scalars(S.summarize(test_sim))},
               "units": units, "drift_control": drift, "diagnosis": diagnose(units, drift)}
        out.write_text(json.dumps(res, indent=1, default=float))
        run.outputs = [out]
        run.metrics = {u: {k: [round(v["auroc"], 4), [round(x, 4) for x in v["auroc_ci95"]]]
                           for k, v in r.get("auditors", {}).items()} for u, r in units.items()}
        run.metrics["drift"] = {u: {k: round(v["auroc"], 4) for k, v in r.get("auditors", {}).items()}
                                for u, r in drift.items()}
    print(report_text(res))


if __name__ == "__main__":
    main()
