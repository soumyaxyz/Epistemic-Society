"""Sealed end-to-end behavioral evaluation (P0), run once with the final generator.

Question: is the remaining detectability of generated mailboxes and groups a
language problem, a structural-dynamics problem, or both?

Protocol (fixed before D_final opens; docs/calibration.md, "Sealed protocol"):

1. Freeze. The generator is a commit with a clean tree plus one arm spec
   (calibration profile, archetype mode, writer/reader settings, scenario).
   The script refuses a dirty tree and writes results/sealed_e2e/LOCK; a
   second sealed run refuses while LOCK exists.
2. Generate. Two disjoint seed ranges of the frozen generator: auditor
   training runs (seeds 2000..) and test runs (seeds 1000..), N each
   (N = 155, the locked run count; docs/evaluation_design.md).
3. Real data. Auditors train on D_A-train's core (Oct-Nov 2001) and are
   tested once on D_final's core (Dec 2001-Mar 2002), Enron custodians
   (simulator/evaluation/structural.py CORE_WINDOWS). Apache is not used:
   the scenario is corporate mail.
4. Packets and matching. Mailbox: one observable sender (Enron custodian /
   generated human agent), one 30-day window from that sender's first
   message, >= 3 sent messages, all messages of the window. Group: a thread
   of 3-30 messages (real: normalized-subject thread; generated: native
   thread). Matching uses design variables only (window length, minimum
   size, observable sender); classes are balanced by seeded subsampling to
   the smaller side, capped at 400 per side. No matching on outcome
   features, so volume and timing differences stay visible to the auditors.
5. Auditors, trained on (A-train real, auditor-training runs) and scored
   once on (D_final real, test runs):
     text       TF-IDF word 1-2 + char 2-5 logistic regression on the
                packet's joint text (the writer-grid text auditor), plus the
                source oracle's stylometric features
     structure  mailbox/thread header-and-timing features only (no text),
                logistic regression and gradient-boosted trees
     combined   gradient-boosted trees on structure features, stylometric
                features and the text model's score
   Each reports AUROC, Delta = 2(AUROC - 0.5) and a 2,000-resample
   bootstrap 90% interval over test packets.
6. Equivalence. delta = 0.13: a unit (mailbox, group) passes for an auditor
   when the 90% interval of Delta lies inside [-delta, delta] (TOST at
   alpha = 0.05). The primary auditor per unit is the combined one.
7. Diagnosis. Two grafted hybrids, scored by the locked text and structure
   auditors: real headers and timing carrying generated bodies, and
   generated headers and timing carrying real bodies (bodies drawn without
   replacement from the other source's test packets). Language-limited:
   Delta_text high, Delta_structure inside the margin, the generated-body
   hybrid detected and the real-body hybrid not. Structure-limited: the
   reverse. Both: both auditors outside the margin.

`--rehearse` runs the identical pipeline with D_G-train's last dense months
(Feb-Apr 2001) in place of D_A-train and D_G-dev's core in place of D_final,
with small N, to check the plumbing without opening a sealed split.

Run:
  python -m simulator.evaluation.sealed_e2e --rehearse --n 10 --calibration enron_v1 --archetypes sampled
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

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/sealed_e2e"
SCENARIO = "simulator/scenario/scenarios/houston_oil_2025.yaml"
DELTA = 0.13
CAP = 400
SEED_TEST, SEED_AUDIT = 1000, 2000
REHEARSAL = {"audit_real": ("G-train", ("2001-02-01", "2001-05-01")), "test_real": ("G-dev", None)}
SEALED = {"audit_real": ("A-train", None), "test_real": ("final", None)}


# ------------------------------------------------------------------ data
def real_bodies(ids: set[str]) -> dict[str, str]:
    out = {}
    with (S.PROC / "enron_messages.jsonl").open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["message_id"] in ids:
                out[d["message_id"]] = d["body"] or ""
    return out


def load_real_split(split: str, window, allow_locked: bool) -> S.Table:
    t = S.load_real("enron", split, window=window, allow_locked=allow_locked)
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
    if unit == "mailbox":
        ps = S.mailbox_packets(t, set())
    else:
        ps = S.thread_packets(t)
    random.Random(seed).shuffle(ps)
    return ps


def balance(a: list, b: list) -> tuple[list, list]:
    n = min(len(a), len(b), CAP)
    return a[:n], b[:n]


def struct_X(ps, t: S.Table, unit: str, replied: set) -> np.ndarray:
    if unit == "mailbox":
        return np.array([S.mailbox_features(p, t, replied) for p in ps]).reshape(-1, len(S.MAILBOX_FEATURES))
    return np.array([S.thread_features(p, t) for p in ps]).reshape(-1, len(S.THREAD_FEATURES))


def text_of(p: list[dict]) -> str:
    return "\n\n".join(r.get("body", "") for r in p)


def stylo_X(ps) -> np.ndarray:
    from simulator.evaluation.source_oracle import features_from_text
    return np.array([features_from_text(text_of(p)) for p in ps]).reshape(-1, 5)


# --------------------------------------------------------------- auditors
class Auditors:
    """Locked auditors: fitted once on the auditor-training packets."""

    def fit(self, Xs, Xt, texts, y):
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold, cross_val_predict
        from sklearn.pipeline import make_pipeline, make_union
        from sklearn.preprocessing import StandardScaler
        self.text = make_pipeline(make_union(TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000),
                                             TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                                                             max_features=50000)),
                                  LogisticRegression(max_iter=2000, C=1.0))
        self.text.fit(texts, y)
        self.stylo = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Xt, y)
        self.struct_lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Xs, y)
        self.struct_gbt = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0).fit(Xs, y)
        # the combined model sees the text score out of fold, so it does not trust an overfitted score
        oof = cross_val_predict(self.text, texts, y, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                                method="predict_proba")[:, 1]
        self.combined = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0).fit(
            np.column_stack([Xs, Xt, oof]), y)
        return self

    def score(self, Xs, Xt, texts) -> dict[str, np.ndarray]:
        pt = self.text.predict_proba(texts)[:, 1]
        return {"text": pt,
                "stylometric": self.stylo.predict_proba(Xt)[:, 1],
                "structure_logreg": self.struct_lr.predict_proba(Xs)[:, 1],
                "structure_gbt": self.struct_gbt.predict_proba(Xs)[:, 1],
                "combined": self.combined.predict_proba(np.column_stack([Xs, Xt, pt]))[:, 1]}


def auc_ci(y: np.ndarray, p: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict:
    from sklearn.metrics import roc_auc_score
    auc = float(roc_auc_score(y, p))
    rng = np.random.default_rng(seed)
    i0, i1 = np.where(y == 0)[0], np.where(y == 1)[0]
    b = [roc_auc_score(y[idx], p[idx]) for idx in
         (np.concatenate([rng.choice(i0, len(i0)), rng.choice(i1, len(i1))]) for _ in range(n_boot))]
    lo, hi = np.percentile(b, [5, 95])
    d_lo, d_hi = 2 * (lo - 0.5), 2 * (hi - 0.5)
    return {"auroc": auc, "delta": 2 * (auc - 0.5), "delta_ci90": [float(d_lo), float(d_hi)],
            "equivalent": bool(-DELTA <= d_lo and d_hi <= DELTA)}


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


def evaluate(audit_real: S.Table, audit_sim: S.Table, test_real: S.Table, test_sim: S.Table, seed: int = 0) -> dict:
    res = {}
    for unit in ("mailbox", "group"):
        ar, asim = balance(packets(audit_real, unit, seed), packets(audit_sim, unit, seed))
        tr, tsim = balance(packets(test_real, unit, seed + 1), packets(test_sim, unit, seed + 1))
        if min(len(ar), len(tr)) < 10:
            res[unit] = {"error": f"too few packets (audit {len(ar)}, test {len(tr)})"}
            continue
        rr_a, rs_a = S.reply_pairs(audit_real)["replied_ids"], S.reply_pairs(audit_sim)["replied_ids"]
        rr_t, rs_t = S.reply_pairs(test_real)["replied_ids"], S.reply_pairs(test_sim)["replied_ids"]
        Xs = np.vstack([struct_X(ar, audit_real, unit, rr_a), struct_X(asim, audit_sim, unit, rs_a)])
        Xt = np.vstack([stylo_X(ar), stylo_X(asim)])
        texts = [text_of(p) for p in ar + asim]
        y = np.array([0] * len(ar) + [1] * len(asim))
        aud = Auditors().fit(Xs, Xt, texts, y)
        Xs_t = np.vstack([struct_X(tr, test_real, unit, rr_t), struct_X(tsim, test_sim, unit, rs_t)])
        Xt_t = np.vstack([stylo_X(tr), stylo_X(tsim)])
        texts_t = [text_of(p) for p in tr + tsim]
        y_t = np.array([0] * len(tr) + [1] * len(tsim))
        scores = aud.score(Xs_t, Xt_t, texts_t)
        out = {"n_audit": [len(ar), len(asim)], "n_test": [len(tr), len(tsim)],
               "auditors": {k: auc_ci(y_t, v, seed=seed) for k, v in scores.items()}}
        # diagnosis: grafted hybrids, scored as "generated" (1) against the real test packets (0)
        hyb = {"real_structure_generated_text": graft(tr, tsim, seed), "generated_structure_real_text": graft(tsim, tr, seed)}
        out["hybrids"] = {}
        for name, hp in hyb.items():
            src_t, src_r = (test_real, rr_t) if name.startswith("real_structure") else (test_sim, rs_t)
            Xs_h = np.vstack([struct_X(tr, test_real, unit, rr_t), struct_X(hp, src_t, unit, src_r)])
            Xt_h = np.vstack([stylo_X(tr), stylo_X(hp)])
            th = [text_of(p) for p in tr + hp]
            yh = np.array([0] * len(tr) + [1] * len(hp))
            sc = aud.score(Xs_h, Xt_h, th)
            out["hybrids"][name] = {k: auc_ci(yh, sc[k], seed=seed) for k in ("text", "structure_gbt", "combined")}
        a = out["auditors"]
        t_eq, s_eq = a["text"]["equivalent"], a["structure_gbt"]["equivalent"] and a["structure_logreg"]["equivalent"]
        out["diagnosis"] = ("equivalent on both" if t_eq and s_eq else "language-limited" if s_eq else
                            "structure-limited" if t_eq else "both language and structure")
        out["primary"] = a["combined"]
        res[unit] = out
    return res


def git_state() -> dict:
    commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    dirty = bool(subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
                                         text=True).strip())
    return {"commit": commit, "dirty": dirty}


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m simulator.evaluation.sealed_e2e")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--rehearse", action="store_true")
    mode.add_argument("--sealed", action="store_true")
    ap.add_argument("--i-understand-this-opens-d-final", dest="confirm", action="store_true")
    ap.add_argument("--scenario", default=SCENARIO)
    ap.add_argument("--n", type=int, default=155)
    ap.add_argument("--calibration", default=None)
    ap.add_argument("--archetypes", default="off")
    ap.add_argument("--writer", default="template")
    ap.add_argument("--reader", default="identity")
    ap.add_argument("--llm-url", default=None)
    ap.add_argument("--llm-model", default="pkg-sim")
    ap.add_argument("--llm-cache", default=None)
    ap.add_argument("--workers", type=int, default=8)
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
    tag = "sealed" if a.sealed else "rehearsal"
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
        res = {"mode": tag, "generator": git_state(), "arm": extra, "n_runs": a.n, "delta_margin": DELTA,
               "audit_real": audit_real.source, "test_real": test_real.source,
               "structure_stats": {"test_real": S.scalars(S.summarize(test_real)),
                                   "test_sim": S.scalars(S.summarize(test_sim))},
               "units": evaluate(audit_real, audit_sim, test_real, test_sim),
               "drift_control_structure": {u: {k: v[u][k] for k in ("auroc", "delta", "n_real", "n_sim")}
                                           for v in [S.discriminate(audit_real, test_real)] for u in ("mailbox", "group")}}
        out.write_text(json.dumps(res, indent=1, default=float))
        run.outputs = [out]
        run.metrics = {u: {k: v["auroc"] for k, v in r.get("auditors", {}).items()} for u, r in res["units"].items()}
    print(json.dumps({u: {"auditors": {k: round(v["auroc"], 3) for k, v in r.get("auditors", {}).items()},
                          "diagnosis": r.get("diagnosis")} for u, r in res["units"].items()}, indent=1))


if __name__ == "__main__":
    main()
