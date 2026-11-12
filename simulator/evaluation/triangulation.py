"""Triangulation of two simulated worlds and held-out real Enron.

"Can a discriminator tell generated from real mail" is answered yes by any
strong enough auditor, so on its own it does not validate behavior. This test
places three corpora relative to each other: C_M (meridian_2001, built in
Enron's shape: a 2001 Houston energy trader), C_G (gulfstar_2025, a
different organization, industry and era) and real Enron C_E, over the three
sides C_E-C_M, C_E-C_G and C_G-C_M. Enron is always the held-out test set:
no discriminator is ever trained on Enron.

Output keys:
  f_MG         the discriminator f_{M,G}, trained on simulated corpora only
               (auditor-training runs of C_M, class 1, against those of C_G,
               class 0), and its held-out AUROC on test runs of C_M vs C_G.
  placement    f_{M,G} applied unchanged to C_E. P(M | Enron) against
               P(M | held-out C_M) and P(M | held-out C_G): full score
               distributions (quantiles, histograms), means, the placement
               index (mean_E - mean_G) / (mean_M - mean_G) (1 = Enron sits
               where held-out Meridian does, 0 = where Gulfstar does),
               AUROC(E vs held-out M) (0.5 = as confidently on Meridian's
               side as held-out Meridian), and two-sample KS and
               Mann-Whitney tests of E vs held-out M.
  sides        side lengths on the same feature vectors, no training on
               Enron: per-feature KS and Jensen-Shannon distances
               (aggregated by mean) and the energy distance of the
               standardized vectors, for d(E,M), d(E,G), d(M,G), with the
               contrasts d(E,G) - d(E,M) (M is the short side when > 0) and
               d(E,G) - d(M,G) (~ 0 expected); the structure channel also at
               corpus scale (structural statistics pooled over runs).
  attribution  primary: f_{M,G}'s own importance per feature group (AUROC
               loss when the group is permuted jointly; for text, when the
               group's tokens are ablated), computed on held-out C_M vs C_G
               and on C_E vs C_G (Enron scored by f_{M,G} as the Meridian
               class), and the rank correlation of the two group rankings.
               Groups: era, industry, event schedule, organizational
               structure, generic. Extra: each group's share of the C_E-C_G
               distance (distance-based, no training).
Every interval is a 95% cluster bootstrap (generated packets resampled by
run, Enron packets by sender). Reporting is soft: no pass/fail margin.

Channels and scales. Structure (header and timing features of
simulator/evaluation/structural.py: logistic regression and gradient-boosted
trees) and text (sealed_e2e's text, text_masked and stylometric auditors;
side lengths on the stylometric and layout features), at mailbox and group
scale (the rehearsal's packets). Clustering, external share and thread length
are compared features, never targets.

Data. f_{M,G} trains on auditor-training runs (seeds 2000..) and is scored
on test runs (seeds 1000..). Enron: D_G-dev's core (Jul-Sep 2001) by
default; D_final and D_A-train are refused (the sealed run owns them).

Run:
  python -m simulator.evaluation.triangulation --out results/triangulation_x.json \
      --world meridian_2001 'RUNS/mer/audit/s2*' 'RUNS/mer/test/s1*' \
      --world gulfstar_2025 'RUNS/gul/audit/s2*' 'RUNS/gul/test/s1*'
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import pickle
import re
from collections import Counter
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from simulator.evaluation import sealed_e2e as E
from simulator.evaluation import structural as S
from simulator.evaluation.soft_report import soft_metrics

ROOT = Path(__file__).resolve().parents[2]
UNITS = ("mailbox", "group")
CHANNELS = {"structure": ("structure_logreg", "structure_gbt"), "text": ("text", "text_masked", "style")}
AUDITORS = CHANNELS["structure"] + CHANNELS["text"]
CAP = 400
FEATURES = {"mailbox": S.MAILBOX_FEATURES, "group": S.THREAD_FEATURES}
STYLE_FEATURES = ["log_word_count", "questions_per_100words", "has_greeting", "has_signoff", "avg_sentence_len"]
GROUPS = ("era", "industry", "event_schedule", "organizational_structure", "generic")
# Structure features by what the scenario sets. organizational_structure: roster, departments, outside
# contacts (recipients, Cc, external share); event_schedule: timeline and claims load (volume, thread reuse,
# span); era: work rhythm (both worlds share a timezone and the calibration profile, so little era signal is
# expected here); industry: no header/timing feature (industry lives in the text); generic: reply and forward
# propensity and gap statistics, fixed by the shared calibration profile and the simulator's mechanics.
FEATURE_GROUPS = {
    "mailbox": {"era": ["offhours_share", "weekend_share", "hour_entropy"], "industry": [],
                "event_schedule": ["log_n", "own_thread_repeat_share"],
                "organizational_structure": ["mean_log_rec", "multi_rec_share", "cc_share", "log_distinct_rec",
                                             "rec_diversity", "external_share"],
                "generic": ["reply_share", "forward_share", "log_median_gap_h", "burstiness"]},
    "group": {"era": ["offhours_share"], "industry": [], "event_schedule": ["log_size", "log_span_h"],
              "organizational_structure": ["n_senders", "log_participants", "mean_log_rec", "cc_share"],
              "generic": ["log_median_gap_h", "burstiness", "reply_share"]},
}
# Text: a word token belongs to the group of the frozen-scenario section it occurs in most, among tokens that
# occur in one world's scenario and not the other's; numbers are era; every other token is generic.
LEXICON_SECTIONS = {"scenario": "era", "setting": "era", "taxonomy": "industry", "timeline": "event_schedule",
                    "scripted": "event_schedule", "claims": "event_schedule", "organizations": "organizational_structure",
                    "agents": "organizational_structure", "groups": "organizational_structure",
                    "defaults": "organizational_structure"}
PROFILE_KS = ("rhythm_js", "latency_ks", "to_new_ks", "thread_length_ks", "volume_ks", "degree_ks",
              "correspondents_ks")
PROFILE_ABS = ("reply_rate", "cc_share", "external_share", "reciprocity", "clustering", "path_length")
LOCKED = {"final", "A-train"}
HIST_BINS = np.linspace(0, 1, 21)
TOKEN = re.compile(r"[A-Za-z]+|\d+")
for _u in UNITS:
    assert sorted(f for g in FEATURE_GROUPS[_u].values() for f in g) == sorted(FEATURES[_u]), _u


# ------------------------------------------------------------------ packets
@dataclass
class Packs:
    """Packets of one corpus at one scale: structure features, stylometric
    features, joint text, and the bootstrap cluster (run or sender)."""
    Xs: np.ndarray
    Xt: np.ndarray
    texts: list
    clusters: list

    def __len__(self) -> int:
        return len(self.texts)

    def take(self, idx) -> "Packs":
        idx = list(idx)
        return Packs(self.Xs[idx], self.Xt[idx], [self.texts[i] for i in idx], [self.clusters[i] for i in idx])

    def with_texts(self, texts: list) -> "Packs":
        return Packs(self.Xs, E.stylo_X([[{"body": t}] for t in texts]) if texts else self.Xt, texts, self.clusters)

    @staticmethod
    def concat(ps: list["Packs"], unit: str) -> "Packs":
        ps = [p for p in ps if len(p)]
        if not ps:
            return Packs(np.zeros((0, len(FEATURES[unit]))), np.zeros((0, 5)), [], [])
        return Packs(np.vstack([p.Xs for p in ps]), np.vstack([p.Xt for p in ps]),
                     [t for p in ps for t in p.texts], [c for p in ps for c in p.clusters])


def table_packets(t: S.Table, unit: str, keep: int | None = None, seed: int = 0, key: str = "") -> Packs:
    """All packets of a table at one scale (optionally a seeded random subset of `keep`)."""
    ps = S.mailbox_packets(t, set()) if unit == "mailbox" else S.thread_packets(t)
    if keep is not None and len(ps) > keep:
        rng = np.random.default_rng(int(hashlib.sha1(f"{seed}:{key}:{unit}".encode()).hexdigest()[:8], 16))
        ps = [ps[i] for i in sorted(rng.choice(len(ps), keep, replace=False))]
    if not ps:
        return Packs.concat([], unit)
    return Packs(E.struct_X(ps, t, unit, set()), E.stylo_X(ps), [E.text_of(p) for p in ps],
                 [E.cluster_of(p) for p in ps])


def subsample(p: Packs, n: int, seed: int) -> Packs:
    if len(p) <= n:
        return p
    return p.take(sorted(np.random.default_rng(seed).choice(len(p), n, replace=False)))


# ---------------------------------------------------------- corpus summaries
def summary_parts(t: S.Table) -> dict:
    """S.summarize without per-message ids, plus the counts that make it mergeable across runs."""
    s = S.summarize(t)
    s["reply"] = {"n": s["reply"]["n"], "rate": s["reply"]["rate"], "latency_h": list(s["reply"]["latency_h"])}
    s["ext_den"] = sum(1 for r in t.rows if r["custodian"] and (r["to"] or r["cc"]))
    s["rhythm"] = np.asarray(s["rhythm"])
    return s


def _wmean(pairs) -> float:
    pairs = [(v, w) for v, w in pairs if w and v is not None and not (isinstance(v, float) and math.isnan(v))]
    return sum(v * w for v, w in pairs) / sum(w for _, w in pairs) if pairs else float("nan")


def merge_summaries(parts: list[dict]) -> dict:
    """Pool per-run summaries into the summary of the concatenated runs (as S.summarize(S.concat(...)))."""
    lat = [x for p in parts for x in p["reply"]["latency_h"]]
    n = sum(p["reply"]["n"] for p in parts)
    cat = lambda f: [x for p in parts for x in f(p)]  # noqa: E731
    g = {k: cat(lambda p, k=k: p["graph"].get(k, [])) for k in ("reciprocity", "clustering", "density", "nodes",
                                                                 "path_length", "degree_norm")}
    return {"source": "+".join(p["source"] for p in parts), "messages": sum(p["messages"] for p in parts),
            "observable_sent": sum(p["observable_sent"] for p in parts),
            "rhythm": np.sum([p["rhythm"] for p in parts], axis=0),
            "reply": {"n": n, "rate": len(lat) / max(n, 1), "latency_h": lat},
            "recipients": {"to_new": cat(lambda p: p["recipients"]["to_new"]),
                           "n_rec": cat(lambda p: p["recipients"]["n_rec"]),
                           "cc_share": _wmean((p["recipients"]["cc_share"], p["observable_sent"]) for p in parts),
                           "cc_share_new": _wmean((p["recipients"]["cc_share_new"], len(p["recipients"]["to_new"]))
                                                  for p in parts)},
            "thread_lengths": cat(lambda p: p["thread_lengths"]),
            "external_share": _wmean((p["external_share"], p["ext_den"]) for p in parts),
            "ext_den": sum(p["ext_den"] for p in parts),
            "volume": cat(lambda p: p["volume"]),
            "graph": {"windows": sum(p["graph"]["windows"] for p in parts), **g},
            "correspondents": {"all": cat(lambda p: p["correspondents"]["all"]),
                               "observable": cat(lambda p: p["correspondents"]["observable"])}}


def profile_distances(ref: dict, other: dict) -> dict:
    """Scalar distances between two corpus summaries: KS/JS distances and absolute differences."""
    d = S.distances(ref, other)
    out = {k: d[k] for k in PROFILE_KS}
    for k in PROFILE_ABS:
        a, b = d[k]["real"], d[k]["sim"]
        out[f"{k}_absdiff"] = None if a is None or b is None else abs(a - b)
    return out


# ------------------------------------------------------------------ loading
def run_payload(args) -> dict:
    """One generated run: a seeded subset of its packets at each scale and its mergeable summary."""
    run_dir, keep, seed = args
    t = S.load_sim(run_dir)
    out = {"run": str(run_dir), "packets": {u: table_packets(t, u, keep, seed, Path(run_dir).name) for u in UNITS},
           "summary": summary_parts(t), "n_messages": len(t.rows)}
    man = Path(run_dir) / "manifest.json"
    if man.exists():
        m = json.loads(man.read_text())
        out["generator"] = {"commit": (m.get("code") or {}).get("commit"), "command": m.get("command")}
    return out


def load_world(dirs: list[str], keep: int, seed: int, workers: int) -> dict:
    jobs = [(d, keep, seed) for d in dirs]
    if workers > 1:
        with Pool(workers, maxtasksperchild=4) as pool:
            pays = pool.map(run_payload, jobs, chunksize=1)
    else:
        pays = [run_payload(j) for j in jobs]
    return {"packets": {u: Packs.concat([p["packets"][u] for p in pays], u) for u in UNITS},
            "summaries": [p["summary"] for p in pays],
            "runs": [{"dir": p["run"], "messages": p["n_messages"], "generator": p.get("generator")} for p in pays]}


def parse_split(spec: str) -> tuple[str, tuple | None]:
    """'G-dev' -> ('G-dev', None); 'G-train:2001-02-01..2001-05-01' -> ('G-train', (lo, hi))."""
    split, _, win = spec.partition(":")
    if split in LOCKED:
        raise PermissionError(f"split {split!r} is reserved for the sealed run; this test never opens it")
    if not win:
        return split, None
    lo, hi = win.split("..")
    return split, (lo or None, hi or None)


# ----------------------------------------------------------------- auditors
def fit(auditor: str, pos: Packs, neg: Packs, *, seed: int = 0):
    """f_{pos,neg}: a discriminator trained on `pos` (class 1) against `neg` (class 0)."""
    from simulator.evaluation.topic_mask import masked_text_model, text_model
    y = np.array([0] * len(neg) + [1] * len(pos))
    if auditor == "structure_logreg":
        return E._lr().fit(np.vstack([neg.Xs, pos.Xs]), y)
    if auditor == "structure_gbt":
        return E._gbt(seed).fit(np.vstack([neg.Xs, pos.Xs]), y)
    if auditor == "style":
        return E._lr().fit(np.vstack([neg.Xt, pos.Xt]), y)
    model = text_model(seed) if auditor == "text" else masked_text_model(seed)
    return model.fit(neg.texts + pos.texts, y)


def score(model, auditor: str, p: Packs) -> np.ndarray:
    """P(class 1) = P(M | packet)."""
    if not len(p):
        return np.zeros(0)
    x = p.Xs if auditor.startswith("structure") else (p.Xt if auditor == "style" else p.texts)
    return model.predict_proba(x)[:, 1]


def feature_names(est) -> list[str] | None:
    """Names of the features a text pipeline feeds its final estimator."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion, Pipeline
    from sklearn.preprocessing import StandardScaler
    from simulator.evaluation.topic_mask import LAYOUT_FEATURES
    if isinstance(est, Pipeline):
        for _, step in reversed(est.steps):
            n = feature_names(step)
            if n is not None:
                return n
        return None
    if isinstance(est, FeatureUnion):
        out = []
        for _, tr in est.transformer_list:
            n = feature_names(tr)
            if n is None:
                return None
            out += n
        return out
    if isinstance(est, TfidfVectorizer):
        pre = "c:" if est.analyzer in ("char", "char_wb") else "w:"
        return [pre + x for x in est.get_feature_names_out()]
    if isinstance(est, StandardScaler) and getattr(est, "n_features_in_", 0) == len(LAYOUT_FEATURES):
        return ["l:" + x for x in LAYOUT_FEATURES]
    return None


def weights(model, auditor: str, unit: str) -> dict | None:
    """Standardized linear weights (positive = toward C_M), by feature name."""
    if auditor == "structure_gbt":
        return None
    lr = model.steps[-1][1]
    if auditor == "structure_logreg":
        names = FEATURES[unit]
    elif auditor == "style":
        names = STYLE_FEATURES
    else:
        names = feature_names(model.steps[0][1]) or []
    if len(names) != lr.coef_.shape[1]:
        names = [f"f{i}" for i in range(lr.coef_.shape[1])]
    return {"names": names, "coef": lr.coef_[0]}


def _auc(pos: np.ndarray, neg: np.ndarray) -> float:
    from scipy.stats import rankdata
    if not len(pos) or not len(neg):
        return float("nan")
    r = rankdata(np.concatenate([neg, pos]))
    n0, n1 = len(neg), len(pos)
    return float((r[n0:].sum() - n1 * (n1 + 1) / 2) / (n0 * n1))


def _spearman(a, b) -> float:
    from scipy.stats import spearmanr
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(spearmanr(a, b).statistic)


# --------------------------------------------------------------- bootstrap
class Boot:
    """Joint cluster bootstrap: one set of resampled indices per named packet set, reused by every
    quantity, so contrasts between quantities get their own intervals."""

    def __init__(self, clusters: dict[str, list], n_boot: int, seed: int):
        rng = np.random.default_rng(seed)
        self.n = n_boot
        self.idx = {}
        for name, cl in clusters.items():
            cl = np.asarray(cl, dtype=object)
            groups = [np.where(cl == k)[0] for k in dict.fromkeys(cl.tolist())]
            self.idx[name] = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
                              if groups else np.zeros(0, int) for _ in range(n_boot)]

    def ci(self, f, basic_from: float | None = None) -> list:
        """Percentile interval; with `basic_from` (the point estimate), the basic (bias-reflected)
        interval [2t - q97.5, 2t - q2.5], for plug-in distances that resampling inflates."""
        v = np.array([f(b) for b in range(self.n)], dtype=float)
        v = v[~np.isnan(v)]
        if not len(v):
            return [None, None]
        lo, hi = float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))
        return [lo, hi] if basic_from is None else [2 * basic_from - hi, 2 * basic_from - lo]

    def est(self, f, basic: bool = False) -> dict:
        t = f(None)
        return {"value": t, "ci95": self.ci(f, t if basic else None), **({"interval": "basic"} if basic else {})}


# --------------------------------------------------------------- distances
def channel_matrix(p: Packs, channel: str) -> np.ndarray:
    if channel == "structure":
        return p.Xs
    from simulator.evaluation.topic_mask import layout_matrix
    return np.column_stack([p.Xt, layout_matrix(p.texts)]) if len(p) else np.zeros((0, 15))


def channel_features(channel: str, unit: str) -> list[str]:
    from simulator.evaluation.topic_mask import LAYOUT_FEATURES
    return FEATURES[unit] if channel == "structure" else STYLE_FEATURES + LAYOUT_FEATURES


def _ks(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sample KS statistic (no p-value; fast enough for the bootstrap)."""
    if not len(a) or not len(b):
        return float("nan")
    a, b = np.sort(a), np.sort(b)
    x = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, x, "right") / len(a) - np.searchsorted(b, x, "right") / len(b))))


def _js_binned(a: np.ndarray, b: np.ndarray, edges: np.ndarray) -> float:
    """Jensen-Shannon divergence (base 2) of two samples on shared bins."""
    p = np.histogram(a, edges)[0].astype(float) + 1e-9
    q = np.histogram(b, edges)[0].astype(float) + 1e-9
    p, q = p / p.sum(), q / q.sum()
    m = (p + q) / 2
    return float(0.5 * np.sum(p * np.log2(p / m)) + 0.5 * np.sum(q * np.log2(q / m)))


def _edges(col: np.ndarray, bins: int = 20) -> np.ndarray:
    e = np.unique(np.quantile(col, np.linspace(0, 1, bins + 1)))
    if len(e) < 2:
        e = np.array([col.min() - 0.5, col.max() + 0.5])
    e[0], e[-1] = -np.inf, np.inf
    return e


def _within_mean(D: np.ndarray, ix: np.ndarray | None) -> float:
    """Mean within-sample distance over pairs of distinct packets (U-statistic): bootstrap copies of one
    packet are not counted as pairs, so resampling does not inflate the energy distance."""
    if ix is None:
        n = len(D)
        return float((D.sum() - np.trace(D)) / (n * (n - 1))) if n > 1 else 0.0
    sub = D[np.ix_(ix, ix)]
    keep = ix[:, None] != ix[None, :]
    return float(sub[keep].mean()) if keep.any() else 0.0


def energy_from(D_xy, D_xx, D_yy, ix=None, iy=None) -> float:
    xy = D_xy.mean() if ix is None else D_xy[np.ix_(ix, iy)].mean()
    return float(2 * xy - _within_mean(D_xx, ix) - _within_mean(D_yy, iy))


class SideLengths:
    """Distances between the three test corpora on one channel's feature vectors, standardized over the
    three; per-feature KS and JS, their means, and the energy distance (all columns, or a column group)."""

    def __init__(self, M: dict[str, np.ndarray]):
        from scipy.spatial.distance import cdist
        allM = np.vstack(list(M.values()))
        mu, sd = allM.mean(0), allM.std(0)
        sd[sd == 0] = 1.0
        self.Z = {k: (v - mu) / sd for k, v in M.items()}
        self.edges = [_edges(allM[:, j] if len(allM) else np.zeros(1)) for j in range(allM.shape[1])]
        self.edges = [(e - mu[j]) / sd[j] for j, e in enumerate(self.edges)]
        self.cdist = cdist
        self.D = {(a, b): cdist(self.Z[a], self.Z[b]) for a in M for b in M}

    def per_feature(self, x, y, ix=None, iy=None) -> tuple[list, list]:
        X = self.Z[x] if ix is None else self.Z[x][ix]
        Y = self.Z[y] if iy is None else self.Z[y][iy]
        return ([_ks(X[:, j], Y[:, j]) for j in range(X.shape[1])],
                [_js_binned(X[:, j], Y[:, j], self.edges[j]) for j in range(X.shape[1])])

    def energy(self, x, y, ix=None, iy=None, cols=None) -> float:
        if cols is not None:
            X = self.Z[x][:, cols] if ix is None else self.Z[x][ix][:, cols]
            Y = self.Z[y][:, cols] if iy is None else self.Z[y][iy][:, cols]
            return energy_from(self.cdist(X, Y), self.cdist(X, X), self.cdist(Y, Y))
        return energy_from(self.D[(x, y)], self.D[(x, x)], self.D[(y, y)], ix, iy)


# ---------------------------------------------------------- text groups
def scenario_lexicon(frozen: list[Path]) -> dict:
    """World-specific tokens (in one frozen scenario, not the other), each labelled by the scenario
    section it occurs in most (taxonomy: industry; timeline, scripted, claims: event schedule;
    organizations, agents, groups: organizational structure; scenario, setting: era)."""
    per = []
    for p in frozen:
        c: dict[str, Counter] = {}
        sec = None
        for line in p.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^([a-z_]+):", line)
            if m:
                sec = LEXICON_SECTIONS.get(m.group(1))
            if sec is None:
                continue
            for t in re.findall(r"[a-z]+", line.lower()):
                if len(t) >= 3:
                    c.setdefault(t, Counter())[sec] += 1
        per.append(c)
    if len(per) != 2:
        return {}
    out = {}
    for a, b in ((per[0], per[1]), (per[1], per[0])):
        for t, cnt in a.items():
            if t not in b:
                out[t] = cnt.most_common(1)[0][0]
    return out


def token_group(tok: str, lexicon: dict) -> str:
    if tok.isdigit():
        return "era"
    return lexicon.get(tok.lower(), "generic")


def ablate(texts: list[str], group: str, lexicon: dict) -> list[str]:
    """Replace every token of `group` with a neutral filler of the same shape ('x' / '0')."""
    def sub(m):
        t = m.group(0)
        if token_group(t, lexicon) != group:
            return t
        return "0" if t.isdigit() else "x"
    return [TOKEN.sub(sub, t) for t in texts]


def token_counts(texts: list[str], lexicon: dict) -> dict[str, Counter]:
    out = {g: Counter() for g in GROUPS}
    for t in texts:
        for tok in TOKEN.findall(t):
            out[token_group(tok, lexicon)][tok.lower()] += 1
    return out


def _js_counts(a: Counter, b: Counter) -> float | None:
    keys = list(set(a) | set(b))
    if not keys:
        return None
    p = np.array([a[k] for k in keys], float) + 1e-9
    q = np.array([b[k] for k in keys], float) + 1e-9
    p, q = p / p.sum(), q / q.sum()
    m = (p + q) / 2
    return float(0.5 * np.sum(p * np.log2(p / m)) + 0.5 * np.sum(q * np.log2(q / m)))


def top_terms(w: dict, lexicon: dict, k: int = 20) -> dict:
    names, coef = np.array(w["names"]), np.asarray(w["coef"], float)

    def label(n):
        if not n.startswith("w:"):
            return None
        toks = TOKEN.findall(n[2:])
        gs = [token_group(t, lexicon) for t in toks]
        return next((g for g in gs if g != "generic"), "generic")
    o = np.argsort(coef)
    pick = lambda ii: [{"feature": str(names[i]), "weight": float(coef[i]), "group": label(names[i])} for i in ii]  # noqa: E731
    return {"toward_C_M": pick(o[::-1][:k]), "toward_C_G": pick(o[:k])}


# --------------------------------------------------------------- the test
def _dist_summary(s: np.ndarray) -> dict:
    return {"mean": float(np.mean(s)), "quantiles": dict(zip(("p05", "p25", "p50", "p75", "p95"),
                                                             map(float, np.percentile(s, [5, 25, 50, 75, 95])))),
            "share_above_0.5": float(np.mean(s > 0.5)),
            "histogram": {"edges": HIST_BINS.tolist(), "counts": np.histogram(s, HIST_BINS)[0].tolist()}}


def triangulate(train: dict[str, Packs], test: dict[str, Packs], unit: str, *, lexicon: dict | None = None,
                seed: int = 0, n_boot: int = 2000, perm_repeats: int = 5) -> dict:
    """f_MG, placement, sides and attribution at one scale. `train` holds roles M and G (simulated only);
    `test` holds held-out M and G and the Enron test set E. No model ever sees E's labels."""
    from scipy.stats import ks_2samp, mannwhitneyu
    lexicon = lexicon or {}
    n_tr = min(CAP, len(train["M"]), len(train["G"]))
    n_te = min(CAP, *(len(test[r]) for r in "MGE"))
    if min(n_tr, n_te) < 10:
        return {"error": f"too few packets (train {n_tr}, test {n_te} per corpus)"}
    tr = {r: subsample(train[r], n_tr, seed + i) for i, r in enumerate("MG")}
    te = {r: subsample(test[r], n_te, seed + 10 + i) for i, r in enumerate("MGE")}
    boot = Boot({r: te[r].clusters for r in "MGE"}, n_boot, seed)
    I = boot.idx  # noqa: E741
    res = {"n_train_per_world": n_tr, "n_test_per_corpus": n_te,
           "test_clusters": {f"C_{r}": len(set(te[r].clusters)) for r in "MGE"}}
    fidx = {f: j for j, f in enumerate(FEATURES[unit])}
    fgroups = {g: [fidx[f] for f in FEATURE_GROUPS[unit][g]] for g in GROUPS}

    def take(s, r, b):
        return s[r] if b is None else s[r][I[r][b]]

    f_mg, placement, attribution = {}, {}, {}
    for aud in AUDITORS:
        model = fit(aud, tr["M"], tr["G"], seed=seed)
        s = {r: score(model, aud, te[r]) for r in "MGE"}
        y = np.array([0] * n_te + [1] * n_te)
        f_mg[aud] = {"held_out_M_vs_G": soft_metrics(y, np.concatenate([s["G"], s["M"]]),
                                                     te["G"].clusters + te["M"].clusters, n_boot=n_boot, seed=seed)}
        w = weights(model, aud, unit)
        if w is not None and aud in ("structure_logreg", "style"):
            f_mg[aud]["weights_toward_C_M"] = dict(zip(w["names"], map(float, w["coef"])))
        elif w is not None:
            f_mg[aud]["top_terms"] = top_terms(w, lexicon)

        # ---- placement of Enron by f_MG
        mean = lambda r, b=None: float(np.mean(take(s, r, b)))  # noqa: E731

        def pidx(b=None):
            d = mean("M", b) - mean("G", b)
            return (mean("E", b) - mean("G", b)) / d if abs(d) > 1e-9 else float("nan")
        ks = ks_2samp(s["E"], s["M"])
        mw = mannwhitneyu(s["E"], s["M"])
        placement[aud] = {
            "P_M_given": {"C_E": _dist_summary(s["E"]), "C_M_held_out": _dist_summary(s["M"]),
                          "C_G_held_out": _dist_summary(s["G"])},
            "mean_P_M_given_C_E": boot.est(lambda b: mean("E", b)),
            "mean_P_M_given_C_M": boot.est(lambda b: mean("M", b)),
            "mean_P_M_given_C_G": boot.est(lambda b: mean("G", b)),
            "mean_C_E_minus_C_M": boot.est(lambda b: mean("E", b) - mean("M", b)),
            "placement_index": boot.est(pidx),
            "auroc_C_E_vs_C_G": boot.est(lambda b: _auc(take(s, "E", b), take(s, "G", b))),
            "auroc_C_E_vs_C_M": boot.est(lambda b: _auc(take(s, "E", b), take(s, "M", b))),
            "two_sample_C_E_vs_C_M": {"ks_statistic": float(ks.statistic), "ks_pvalue": float(ks.pvalue),
                                      "mannwhitney_u": float(mw.statistic), "mannwhitney_pvalue": float(mw.pvalue),
                                      "note": "packet-level tests; packets cluster by run and sender, so "
                                              "p-values are anti-conservative; the bootstrap intervals are not"}}

        # ---- primary attribution: f_MG's AUROC loss per feature group, on M vs G and on E (as M) vs G
        rng = np.random.default_rng(seed)
        perm = {}  # group -> list of permuted score dicts
        for g in GROUPS:
            if aud.startswith("structure") or aud == "style":
                cols = fgroups[g] if aud.startswith("structure") else None
                if aud.startswith("structure") and not cols:
                    continue
                if aud == "style":  # ablate the group's tokens, recompute the stylometric features
                    perm[g] = [{r: score(model, aud, te[r].with_texts(ablate(te[r].texts, g, lexicon))) for r in "MGE"}]
                    continue
                reps = []
                for _ in range(perm_repeats):
                    # permute the group's columns jointly over the pooled packets of both compared corpora
                    rep = {}
                    for pair in (("M", "G"), ("E", "G")):
                        X = np.vstack([te[pair[0]].Xs, te[pair[1]].Xs])
                        Xp = X.copy()
                        Xp[:, cols] = X[rng.permutation(len(X))][:, cols]
                        sp = model.predict_proba(Xp)[:, 1]
                        rep[pair] = (sp[:n_te], sp[n_te:])
                    reps.append(rep)
                perm[g] = [{"M": r[("M", "G")][0], "G_MG": r[("M", "G")][1], "E": r[("E", "G")][0],
                            "G_EG": r[("E", "G")][1]} for r in reps]
            else:
                perm[g] = [{r: score(model, aud, Packs(te[r].Xs, te[r].Xt, ablate(te[r].texts, g, lexicon),
                                                       te[r].clusters)) for r in "MGE"}]
        for g in perm:
            for rep in perm[g]:
                rep.setdefault("G_MG", rep.get("G"))
                rep.setdefault("G_EG", rep.get("G"))

        def loss(g, pos, gkey, b=None):
            base = _auc(take(s, pos, b), take(s, "G", b))
            ps = [_auc(rep[pos] if b is None else rep[pos][I[pos][b]],
                       rep[gkey] if b is None else rep[gkey][I["G"][b]]) for rep in perm[g]]
            return base - float(np.mean(ps))
        gl = list(perm)
        imp_mg = {g: boot.est(lambda b, g=g: loss(g, "M", "G_MG", b)) for g in gl}
        imp_eg = {g: boot.est(lambda b, g=g: loss(g, "E", "G_EG", b)) for g in gl}
        rc = lambda b=None: _spearman([loss(g, "M", "G_MG", b) for g in gl], [loss(g, "E", "G_EG", b) for g in gl])  # noqa: E731
        attribution[aud] = {
            "measure": "AUROC loss of f_MG when the group is permuted jointly" if aud.startswith("structure")
                       else "AUROC loss of f_MG when the group's tokens are ablated",
            "groups": gl, "held_out_C_M_vs_C_G": imp_mg, "C_E_as_M_vs_C_G": imp_eg,
            "rank_held_out_C_M_vs_C_G": sorted(gl, key=lambda g: -imp_mg[g]["value"]),
            "rank_C_E_as_M_vs_C_G": sorted(gl, key=lambda g: -imp_eg[g]["value"]),
            "rank_correlation": boot.est(rc)}

    # ---- sides
    sides = {}
    for ch in CHANNELS:
        sl = SideLengths({r: channel_matrix(te[r], ch) for r in "MGE"})
        names = channel_features(ch, unit)

        def agg(x, y, kind, b=None):
            ix = None if b is None else I[x][b]
            iy = None if b is None else I[y][b]
            if kind == "energy":
                return sl.energy(x, y, ix, iy)
            ks_, js_ = sl.per_feature(x, y, ix, iy)
            return float(np.mean(ks_ if kind == "ks_mean" else js_))
        out = {}
        for kind in ("energy", "ks_mean", "js_mean"):
            basic = kind != "energy"  # plug-in KS/JS are inflated by resampling; energy uses the U-statistic
            d = {f"d_{x}{y}": boot.est(lambda b, x=x, y=y: agg(x, y, kind, b), basic)
                 for x, y in (("E", "M"), ("E", "G"), ("M", "G"))}
            d["d_EG_minus_d_EM"] = boot.est(lambda b: agg("E", "G", kind, b) - agg("E", "M", kind, b), basic)
            d["d_EG_minus_d_MG"] = boot.est(lambda b: agg("E", "G", kind, b) - agg("M", "G", kind, b), basic)
            out[kind] = d
        pf = {f"d_{x}{y}": dict(zip(names, zip(*sl.per_feature(x, y)))) for x, y in (("E", "M"), ("E", "G"), ("M", "G"))}
        out["per_feature_ks_js"] = {k: {f: {"ks": a, "js": b_} for f, (a, b_) in v.items()} for k, v in pf.items()}
        sides[ch] = out

    # ---- extra attribution: each group's share of the C_E-C_G distance (no training)
    sl = SideLengths({r: te[r].Xs for r in "MGE"})
    eg = {g: sl.energy("E", "G", cols=fgroups[g]) for g in GROUPS if fgroups[g]}
    tot = sum(max(v, 0) for v in eg.values()) or 1.0
    tc = {r: token_counts(te[r].texts, lexicon) for r in "EG"}
    tj = {g: _js_counts(tc["E"][g], tc["G"][g]) for g in GROUPS}
    distance_extra = {"structure_energy_C_E_C_G": {g: {"energy": v, "share": max(v, 0) / tot} for g, v in eg.items()},
                      "structure_rank": sorted(eg, key=lambda g: -eg[g]),
                      "text_token_js_C_E_C_G": tj,
                      "text_rank": sorted([g for g in tj if tj[g] is not None], key=lambda g: -tj[g])}
    for aud in AUDITORS:
        ref = distance_extra["structure_energy_C_E_C_G"] if aud.startswith("structure") else \
            {g: {"energy": v} for g, v in tj.items() if v is not None}
        gl = [g for g in attribution[aud]["groups"] if g in ref]
        attribution[aud]["extra_rank_correlation_with_distance_contribution_C_E_C_G"] = _spearman(
            [attribution[aud]["held_out_C_M_vs_C_G"][g]["value"] for g in gl], [ref[g]["energy"] for g in gl])
    return {**res, "f_MG": f_mg, "placement": placement, "sides": sides,
            "attribution": {"primary": attribution, "extra_distance_contribution": distance_extra}}


def corpus_sides(E_sum: dict, M: list[dict], G: list[dict], *, n_boot: int, seed: int) -> dict:
    """Corpus-scale structure distances d(E,M), d(E,G), d(M,G), bootstrap over runs (Enron fixed)."""
    rng = np.random.default_rng(seed)

    def all3(m, g):
        mm, gg = merge_summaries(m), merge_summaries(g)
        return {"d_EM": profile_distances(E_sum, mm), "d_EG": profile_distances(E_sum, gg),
                "d_MG": profile_distances(mm, gg)}
    point = all3(M, G)
    boots = [all3([M[i] for i in rng.integers(0, len(M), len(M))], [G[i] for i in rng.integers(0, len(G), len(G))])
             for _ in range(n_boot)]

    def est(f):
        v = np.array([f(x) for x in boots], float)
        v = v[~np.isnan(v)] if len(v) else v
        return {"value": f(point), "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
                if len(v) else [None, None]}
    out = {}
    for k in point["d_EM"]:
        if any(point[s][k] is None for s in ("d_EM", "d_EG", "d_MG")):
            out[k] = None
            continue
        def val(x, side, k=k):
            return float("nan") if x[side][k] is None else x[side][k]
        out[k] = {"d_EM": est(lambda x: val(x, "d_EM")), "d_EG": est(lambda x: val(x, "d_EG")),
                  "d_MG": est(lambda x: val(x, "d_MG")),
                  "d_EG_minus_d_EM": est(lambda x: val(x, "d_EG") - val(x, "d_EM")),
                  "d_EG_minus_d_MG": est(lambda x: val(x, "d_EG") - val(x, "d_MG"))}
    valid = [k for k, v in out.items() if v]
    return {"metrics": out, "n_metrics": len(valid),
            "M_short_side_on": [k for k in valid if out[k]["d_EG_minus_d_EM"]["value"] > 0],
            "scalars": {"C_E": S.scalars(E_sum), "C_M": S.scalars(merge_summaries(M)),
                        "C_G": S.scalars(merge_summaries(G))}}


# ------------------------------------------------------------------ summary
def _r(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(x, 4)


def headline(res: dict) -> dict:
    out = {}
    for unit in UNITS:
        m = res["sides_and_scores"].get(unit, {})
        if "f_MG" not in m:
            continue
        row = {}
        for a in AUDITORS:
            p = m["placement"][a]
            at = m["attribution"]["primary"][a]
            row[a] = {"f_MG_auroc_held_out": _r(m["f_MG"][a]["held_out_M_vs_G"]["auroc"]),
                      "mean_P_M": {k: _r(p[f"mean_P_M_given_{k}"]["value"]) for k in ("C_E", "C_M", "C_G")},
                      "placement_index": _r(p["placement_index"]["value"]),
                      "auroc_C_E_vs_C_M": _r(p["auroc_C_E_vs_C_M"]["value"]),
                      "attribution_rank_held_out": at["rank_held_out_C_M_vs_C_G"],
                      "attribution_rank_C_E": at["rank_C_E_as_M_vs_C_G"],
                      "attribution_rank_correlation": _r(at["rank_correlation"]["value"])}
        for ch in CHANNELS:
            row[f"sides_{ch}"] = {k: {s: _r(v[s]["value"]) for s in ("d_EM", "d_EG", "d_MG")}
                                  for k, v in m["sides"][ch].items() if k != "per_feature_ks_js"}
        out[unit] = row
    return out


# --------------------------------------------------------------------- main
def expand(pattern: str) -> list[str]:
    dirs = sorted(d for d in glob.glob(pattern) if (Path(d) / "answer_key/messages.jsonl").exists())
    if not dirs:
        raise SystemExit(f"no run directories match {pattern!r}")
    return dirs


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m simulator.evaluation.triangulation")
    ap.add_argument("--world", nargs=3, action="append", metavar=("NAME", "TRAIN_GLOB", "TEST_GLOB"), required=True,
                    help="twice: the Enron-shaped world first (C_M), the other world second (C_G)")
    ap.add_argument("--real-test", default="G-dev", help="the Enron test split (never D_final / D_A-train)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-boot-corpus", type=int, default=300)
    ap.add_argument("--per-run", type=int, default=None,
                    help="packets kept per run and scale (default: max(10, ceil(2*CAP/runs)))")
    ap.add_argument("--perm-repeats", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cache", type=Path, default=None, help="pickle of the loaded runs (reused when present)")
    a = ap.parse_args(argv)
    if len(a.world) != 2:
        raise SystemExit("exactly two --world arguments: the Enron-shaped world (C_M), then the other (C_G)")
    real_spec = parse_split(a.real_test)
    from simulator.runlog import Run
    worlds = [{"name": n, "train": expand(trg), "test": expand(teg)} for n, trg, teg in a.world]
    overlap = set(worlds[0]["train"] + worlds[1]["train"]) & set(worlds[0]["test"] + worlds[1]["test"])
    if overlap:
        raise SystemExit(f"train and test runs overlap: {sorted(overlap)[:3]}")
    frozen = [Path(w["test"][0]) / "scenario.frozen.yaml" for w in worlds]
    inputs = frozen + [S.PROC / "structural_enron.jsonl", S.PROC / "partition_manifest.jsonl"]
    with Run("triangulation", {k: str(v) for k, v in vars(a).items()}, inputs=inputs,
             manifest_path=a.out.with_suffix(".manifest.json"), index=False) as run:
        key = json.dumps([worlds, a.seed, a.per_run])
        data = None
        if a.cache and a.cache.exists():
            c = pickle.loads(a.cache.read_bytes())
            data = c["data"] if c.get("key") == key else None
        if data is None:
            data = {}
            for w in worlds:
                kt = a.per_run or max(10, math.ceil(2 * CAP / len(w["train"])))
                ke = a.per_run or max(10, math.ceil(2 * CAP / len(w["test"])))
                data[w["name"]] = {"train": load_world(w["train"], kt, a.seed, a.workers),
                                   "test": load_world(w["test"], ke, a.seed, a.workers)}
                print(f"loaded {w['name']}: {len(w['train'])} train runs, {len(w['test'])} test runs", flush=True)
            if a.cache:
                a.cache.write_bytes(pickle.dumps({"key": key, "data": data}))
        real = E.load_real_split(*real_spec, allow_locked=False)
        rp = {u: table_packets(real, u) for u in UNITS}
        lex = scenario_lexicon(frozen)
        Mn, Gn = worlds[0]["name"], worlds[1]["name"]
        res = {"test_name": "triangulation over C_E-C_M, C_E-C_G, C_G-C_M; Enron always held out",
               "corpora": {"C_M": Mn, "C_G": Gn, "C_E": "enron"},
               "discriminator": "f_MG: trained on auditor-training runs of C_M (class 1) against C_G (class 0); "
                                "never sees Enron; scores are P(M | packet)",
               "reporting": "soft: AUROC, distances, 95% cluster-bootstrap intervals (generated packets by run, "
                            "Enron packets by sender); no pass/fail margin",
               "enron_test": real.source,
               "seeds": {"analysis": a.seed, "n_boot": a.n_boot, "n_boot_corpus": a.n_boot_corpus,
                         "per_run_packets": a.per_run, "perm_repeats": a.perm_repeats},
               "feature_groups": FEATURE_GROUPS,
               "scenario_lexicon": {"size": len(lex), "by_group": dict(Counter(lex.values()))},
               "inputs": {w["name"]: {"train": data[w["name"]]["train"]["runs"], "test": data[w["name"]]["test"]["runs"]}
                          for w in worlds},
               "sides_and_scores": {}}
        for u in UNITS:
            res["sides_and_scores"][u] = triangulate(
                {"M": data[Mn]["train"]["packets"][u], "G": data[Gn]["train"]["packets"][u]},
                {"M": data[Mn]["test"]["packets"][u], "G": data[Gn]["test"]["packets"][u], "E": rp[u]}, u,
                lexicon=lex, seed=a.seed, n_boot=a.n_boot, perm_repeats=a.perm_repeats)
            print(f"[{u}] done", flush=True)
        corpus = corpus_sides(summary_parts(real), data[Mn]["test"]["summaries"], data[Gn]["test"]["summaries"],
                              n_boot=a.n_boot_corpus, seed=a.seed)
        # the four required top-level keys, each split by scale
        for k in ("f_MG", "placement", "sides", "attribution"):
            res[k] = {u: res["sides_and_scores"][u].get(k) for u in UNITS}
        res["sides"]["corpus"] = {"structure": corpus}
        res["counts"] = {u: {k: v for k, v in res["sides_and_scores"][u].items()
                             if k not in ("f_MG", "placement", "sides", "attribution")} for u in UNITS}
        res["headline"] = headline(res)
        del res["sides_and_scores"]
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1, default=float))
        run.outputs = [a.out]
        run.metrics = res["headline"]
        run.notes = {"enron_test": real.source,
                     "runs": {w["name"]: {"train": len(w["train"]), "test": len(w["test"])} for w in worlds}}
    print(json.dumps(res["headline"], indent=1))


if __name__ == "__main__":
    main()
