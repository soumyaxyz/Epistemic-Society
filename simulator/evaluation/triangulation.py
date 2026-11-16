"""Triangulation of simulated worlds and held-out real Enron: the design-independent harness.

The corpora are C_M (meridian_2001, built in Enron's shape: a 2001 Houston
energy trader), C_G (gulfstar_2026, a different organization, industry and
era) and real Enron C_E, compared over the sides C_E-C_M, C_E-C_G, C_G-C_M.
Enron is always held out: nothing here trains on it.

This module holds the parts that stand under any discriminator design:

  loaders       generated runs (a seeded subset of packets per run and scale,
                plus a mergeable corpus summary) and the Enron test split
                (D_G-dev core by default; D_final and D_A-train refused)
  features      per channel and scale: structure (header and timing features
                of simulator/evaluation/structural.py) and text (joint text
                for the text auditors; stylometric and layout features), at
                mailbox and group scale (the rehearsal's packets)
  sides         feature-level side lengths with no training: per-feature KS
                and Jensen-Shannon distances (aggregated by mean) and the
                energy distance of the standardized vectors, for every pair
                of corpora, with contrasts against the Enron sides; each
                feature group's share of a side (era, industry, event
                schedule, organizational structure, generic); and the corpus
                scale (structural statistics pooled over runs)
  scores        the per-corpus scoring harness: a FROZEN scorer (fitted once
                beforehand, saved with `FrozenScorer.save`) scores every
                corpus independently, and the harness reports each corpus's
                score distribution and the distances between score
                distributions (mean difference, KS, Wasserstein-1, JS,
                AUROC, two-sample tests). What the scorer is trained on is
                decided elsewhere; the harness never fits one.
Every interval is a 95% cluster bootstrap (generated packets resampled by
run, Enron packets by sender), joint across corpora so contrasts get their
own intervals; plug-in distances (KS, JS, W1) get basic intervals, the energy
distance is a U-statistic. Reporting is soft: no pass/fail margin.

Run:
  python -m simulator.evaluation.triangulation --out results/triangulation_x.json \
      --corpus meridian_2001 'RUNS/mer/test/s1*' --corpus gulfstar_2026 'RUNS/gul/test/s1*' \
      [--scorer frozen_structure_gbt_mailbox.pkl ...]
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import itertools
import json
import math
import pickle
import re
from collections import Counter
from dataclasses import dataclass, field
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from simulator.evaluation import sealed_e2e as E
from simulator.evaluation import structural as S

ROOT = Path(__file__).resolve().parents[2]
UNITS = ("mailbox", "group")
CHANNELS = {"structure": ("structure_logreg", "structure_gbt"), "text": ("text", "text_masked", "style")}
AUDITORS = CHANNELS["structure"] + CHANNELS["text"]
REAL = "enron"
DRIFT = "enron_early"  # real-vs-real yardstick: earlier Enron against the Enron test split
DRIFT_SPEC = "G-train:2001-02-01..2001-05-01"  # the rehearsal auditors' drift window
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
SCORE_BINS = np.linspace(0, 1, 21)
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
        """The same packets carrying new texts (stylometric features recomputed)."""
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


def channel_matrix(p: Packs, channel: str) -> np.ndarray:
    """The feature vectors a channel's side lengths use."""
    if channel == "structure":
        return p.Xs
    from simulator.evaluation.topic_mask import layout_matrix
    return np.column_stack([p.Xt, layout_matrix(p.texts)]) if len(p) else np.zeros((0, 15))


def channel_features(channel: str, unit: str) -> list[str]:
    from simulator.evaluation.topic_mask import LAYOUT_FEATURES
    return FEATURES[unit] if channel == "structure" else STYLE_FEATURES + LAYOUT_FEATURES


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
    run_dir, keep, seed, threads, retention = args[:5]
    drop = args[5] if len(args) > 5 else None
    t = S.load_sim(run_dir, threads=threads, retention=retention[0], retention_answered=retention[1])
    if drop:
        t = S.drop_one_way(t, drop)
    out = {"run": str(run_dir), "packets": {u: table_packets(t, u, keep, seed, Path(run_dir).name) for u in UNITS},
           "summary": summary_parts(t), "n_messages": len(t.rows)}
    man = Path(run_dir) / "manifest.json"
    if man.exists():
        m = json.loads(man.read_text())
        out["generator"] = {"commit": (m.get("code") or {}).get("commit"), "command": m.get("command")}
    return out


def load_world(dirs: list[str], keep: int, seed: int, workers: int, threads: str = "conv",
               retention: tuple = (1.0, None), drop_one_way: int | None = None) -> dict:
    """Generated runs of one world: pooled packets per scale, per-run summaries, run provenance."""
    jobs = [(d, keep, seed, threads, retention, drop_one_way) for d in dirs]
    if workers > 1:
        with Pool(workers, maxtasksperchild=4) as pool:
            pays = pool.map(run_payload, jobs, chunksize=1)
    else:
        pays = [run_payload(j) for j in jobs]
    return {"packets": {u: Packs.concat([p["packets"][u] for p in pays], u) for u in UNITS},
            "summaries": [p["summary"] for p in pays],
            "runs": [{"dir": p["run"], "messages": p["n_messages"], "generator": p.get("generator")} for p in pays]}


def per_run_keep(n_runs: int) -> int:
    """Packets kept per run and scale: enough that the pooled corpus reaches 2 x CAP."""
    return max(10, math.ceil(2 * CAP / max(n_runs, 1)))


def parse_split(spec: str) -> tuple[str, tuple | None]:
    """'G-dev' -> ('G-dev', None); 'G-train:2001-02-01..2001-05-01' -> ('G-train', (lo, hi))."""
    split, _, win = spec.partition(":")
    if split in LOCKED:
        raise PermissionError(f"split {split!r} is reserved for the sealed run; this harness never opens it")
    if not win:
        return split, None
    lo, hi = win.split("..")
    return split, (lo or None, hi or None)


def load_real(spec: str, threads: str = "conv", drop_one_way: int | None = None) -> dict:
    """The Enron test split as packets per scale plus its summary (never a locked split)."""
    t = E.load_real_split(*parse_split(spec), allow_locked=False, threads=threads)
    if drop_one_way:
        t = S.drop_one_way(t, drop_one_way)
    return {"packets": {u: table_packets(t, u) for u in UNITS}, "summary": summary_parts(t), "source": t.source}


def expand(pattern: str) -> list[str]:
    dirs = sorted(d for d in glob.glob(pattern) if (Path(d) / "answer_key/messages.jsonl").exists())
    if not dirs:
        raise SystemExit(f"no run directories match {pattern!r}")
    return dirs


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

    def pick(self, x: np.ndarray, name: str, b) -> np.ndarray:
        return x if b is None else x[self.idx[name][b]]


# --------------------------------------------------------------- distances
def _auc(pos: np.ndarray, neg: np.ndarray) -> float:
    from scipy.stats import rankdata
    if not len(pos) or not len(neg):
        return float("nan")
    r = rankdata(np.concatenate([neg, pos]))
    n0, n1 = len(neg), len(pos)
    return float((r[n0:].sum() - n1 * (n1 + 1) / 2) / (n0 * n1))


def _ks(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sample KS statistic."""
    if not len(a) or not len(b):
        return float("nan")
    a, b = np.sort(a), np.sort(b)
    x = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, x, "right") / len(a) - np.searchsorted(b, x, "right") / len(b))))


def _w1(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import wasserstein_distance
    return float(wasserstein_distance(a, b)) if len(a) and len(b) else float("nan")


def _js_binned(a: np.ndarray, b: np.ndarray, edges: np.ndarray) -> float:
    """Jensen-Shannon divergence (base 2) of two samples on shared bins."""
    p = np.histogram(a, edges)[0].astype(float) + 1e-9
    q = np.histogram(b, edges)[0].astype(float) + 1e-9
    p, q = p / p.sum(), q / q.sum()
    m = (p + q) / 2
    return float(0.5 * np.sum(p * np.log2(p / m)) + 0.5 * np.sum(q * np.log2(q / m)))


def _edges(col: np.ndarray, bins: int = 20) -> np.ndarray:
    e = np.unique(np.quantile(col, np.linspace(0, 1, bins + 1))) if len(col) else np.array([0.0, 1.0])
    if len(e) < 2:
        e = np.array([e[0] - 0.5, e[0] + 0.5])
    e[0], e[-1] = -np.inf, np.inf
    return e


def _spearman(a, b) -> float:
    from scipy.stats import spearmanr
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(spearmanr(a, b).statistic)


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
    """Distances between corpora on one channel's feature vectors: per-feature KS and JS, and the energy
    distance (all columns, or a column group).

    Features are standardized by the mean and sd of the corpus named `ref` (default: the earlier-Enron drift
    corpus, D_G-train), so the yardstick is fixed: the distance between two corpora does not depend on which
    other corpora are in the analysis. `ref=None` standardizes over all corpora pooled (the pre-2026-11-13
    behavior, under which e.g. the Enron A-B side moved from 0.14 to 0.23 when only the generated worlds
    changed). KS is scale-free and unaffected; energy and JS are."""

    def __init__(self, M: dict[str, np.ndarray], ref: str | None = None):
        from scipy.spatial.distance import cdist
        allM = np.vstack(list(M.values()))
        base = M[ref] if ref is not None and ref in M else allM
        mu, sd = base.mean(0), base.std(0)
        sd[sd == 0] = 1.0
        self.Z = {k: (v - mu) / sd for k, v in M.items()}
        Zb = (base - mu) / sd
        self.edges = [_edges(Zb[:, j]) for j in range(Zb.shape[1])]
        self.cdist = cdist
        self.D = {(a, b): cdist(self.Z[a], self.Z[b]) for a in M for b in M}

    def per_feature(self, x, y, ix=None, iy=None) -> tuple[list, list]:
        X = self.Z[x] if ix is None else self.Z[x][ix]
        Y = self.Z[y] if iy is None else self.Z[y][iy]
        return ([_ks(X[:, j], Y[:, j]) for j in range(X.shape[1])],
                [_js_binned(X[:, j], Y[:, j], self.edges[j]) for j in range(X.shape[1])])

    def energy(self, x, y, ix=None, iy=None, cols=None) -> float:
        if cols is not None:
            X, Y = self.Z[x][:, cols], self.Z[y][:, cols]
            return energy_from(self.cdist(X, Y), self.cdist(X, X), self.cdist(Y, Y), ix, iy)
        return energy_from(self.D[(x, y)], self.D[(x, x)], self.D[(y, y)], ix, iy)


def _pairs(names: list[str]) -> list[tuple[str, str]]:
    """Every unordered pair, Enron first when present (C_E-C_M, C_E-C_G, ..., then world-world sides)."""
    ordered = [REAL] + [n for n in names if n != REAL] if REAL in names else list(names)
    return list(itertools.combinations(ordered, 2))


def _side(a: str, b: str) -> str:
    return f"{a}|{b}"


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
    """Replace every token of `group` with a neutral filler of the same kind ('x' / '0'); for scorers
    that need a text-side group ablation."""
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


# --------------------------------------------------------- frozen scorers
@dataclass
class FrozenScorer:
    """A fitted model frozen before the analysis: it scores packets of one scale and is never refitted.
    `auditor` picks the input (structure features, stylometric features, or joint text); `meta` records
    what it was trained on (the harness does not decide that)."""
    auditor: str
    unit: str
    model: object
    meta: dict = field(default_factory=dict)
    positive_class: int = 1

    def score(self, p: Packs) -> np.ndarray:
        if not len(p):
            return np.zeros(0)
        x = p.Xs if self.auditor.startswith("structure") else (p.Xt if self.auditor == "style" else p.texts)
        proba = self.model.predict_proba(x)
        col = list(self.model.classes_).index(self.positive_class)
        return proba[:, col]

    def save(self, path: Path) -> str:
        blob = pickle.dumps(self)
        Path(path).write_bytes(blob)
        return hashlib.sha256(blob).hexdigest()

    @staticmethod
    def load(path: Path) -> "FrozenScorer":
        s = pickle.loads(Path(path).read_bytes())
        if not isinstance(s, FrozenScorer):
            raise TypeError(f"{path} is not a FrozenScorer")
        s.meta = {**s.meta, "path": str(path), "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}
        return s


def fit_auditor(auditor: str, X_pos: Packs, X_neg: Packs, *, seed: int = 0):
    """An auditor of the sealed_e2e family fitted on (pos = 1, neg = 0). A utility for building a frozen
    scorer outside the analysis; the harness itself never calls it."""
    from simulator.evaluation.topic_mask import masked_text_model, text_model
    y = np.array([0] * len(X_neg) + [1] * len(X_pos))
    if auditor == "structure_logreg":
        return E._lr().fit(np.vstack([X_neg.Xs, X_pos.Xs]), y)
    if auditor == "structure_gbt":
        return E._gbt(seed).fit(np.vstack([X_neg.Xs, X_pos.Xs]), y)
    if auditor == "style":
        return E._lr().fit(np.vstack([X_neg.Xt, X_pos.Xt]), y)
    model = text_model(seed) if auditor == "text" else masked_text_model(seed)
    return model.fit(X_neg.texts + X_pos.texts, y)


def _dist_summary(s: np.ndarray) -> dict:
    return {"n": int(len(s)), "mean": float(np.mean(s)),
            "quantiles": dict(zip(("p05", "p25", "p50", "p75", "p95"), map(float, np.percentile(s, [5, 25, 50, 75, 95])))),
            "share_above_0.5": float(np.mean(s > 0.5)),
            "histogram": {"edges": SCORE_BINS.tolist(), "counts": np.histogram(s, SCORE_BINS)[0].tolist()}}


def score_corpora(scorer: FrozenScorer, corpora: dict[str, Packs], boot: Boot) -> dict:
    """Score every corpus independently with one frozen scorer; per-corpus score distributions and the
    distances between them for every pair (joint cluster bootstrap)."""
    from scipy.stats import ks_2samp, mannwhitneyu
    s = {k: scorer.score(p) for k, p in corpora.items()}
    out = {"scorer": {"auditor": scorer.auditor, "unit": scorer.unit, **scorer.meta},
           "per_corpus": {k: {**_dist_summary(v), "mean_ci": boot.est(lambda b, k=k: float(np.mean(boot.pick(s[k], k, b))))}
                          for k, v in s.items()},
           "pairs": {}}
    for a, b in _pairs(list(corpora)):
        A = lambda bb: boot.pick(s[a], a, bb)  # noqa: E731
        B = lambda bb: boot.pick(s[b], b, bb)  # noqa: E731
        ks, mw = ks_2samp(s[a], s[b]), mannwhitneyu(s[a], s[b])
        out["pairs"][_side(a, b)] = {
            "mean_difference": boot.est(lambda bb: float(np.mean(A(bb)) - np.mean(B(bb)))),
            "auroc_first_above_second": boot.est(lambda bb: _auc(A(bb), B(bb))),
            "ks": boot.est(lambda bb: _ks(A(bb), B(bb)), basic=True),
            "wasserstein1": boot.est(lambda bb: _w1(A(bb), B(bb)), basic=True),
            "js": boot.est(lambda bb: _js_binned(A(bb), B(bb), SCORE_BINS), basic=True),
            "two_sample": {"ks_pvalue": float(ks.pvalue), "mannwhitney_u": float(mw.statistic),
                           "mannwhitney_pvalue": float(mw.pvalue),
                           "note": "packet-level tests; packets cluster by run and sender, so p-values are "
                                   "anti-conservative; the bootstrap intervals are not"}}
    return out


# --------------------------------------------------------------- analysis
def balance(corpora: dict[str, Packs], seed: int) -> dict[str, Packs]:
    n = min(CAP, *(len(p) for p in corpora.values()))
    return {k: subsample(p, n, seed + i) for i, (k, p) in enumerate(corpora.items())}  # input order kept


def sides(corpora: dict[str, Packs], unit: str, boot: Boot, *, lexicon: dict | None = None,
          scale_ref: str | None = None) -> dict:
    """Feature-level side lengths for every pair of corpora on both channels, no training; per feature
    group, each group's energy distance and share of each side (structure) and the token JS by
    scenario-lexicon group (text)."""
    lexicon = lexicon or {}
    names = list(corpora)
    pairs = _pairs(names)
    fidx = {f: j for j, f in enumerate(FEATURES[unit])}
    out = {}
    for ch in CHANNELS:
        sl = SideLengths({k: channel_matrix(p, ch) for k, p in corpora.items()}, ref=scale_ref)
        feats = channel_features(ch, unit)

        def agg(x, y, kind, b=None):
            ix = None if b is None else boot.idx[x][b]
            iy = None if b is None else boot.idx[y][b]
            if kind == "energy":
                return sl.energy(x, y, ix, iy)
            ks_, js_ = sl.per_feature(x, y, ix, iy)
            return float(np.mean(ks_ if kind == "ks_mean" else js_))
        res = {}
        for kind in ("energy", "ks_mean", "js_mean"):
            basic = kind != "energy"  # plug-in KS/JS are inflated by resampling; energy is a U-statistic
            d = {_side(x, y): boot.est(lambda b, x=x, y=y: agg(x, y, kind, b), basic) for x, y in pairs}
            if REAL in names:  # contrasts of the Enron sides with each other and with the world-world sides
                worlds = [n for n in names if n not in (REAL, DRIFT)]
                if DRIFT in names:  # each simulated side against the real-vs-real drift side
                    for w in worlds:
                        d[f"{_side(REAL, w)} - {_side(REAL, DRIFT)}"] = boot.est(
                            lambda b, w=w: agg(REAL, w, kind, b) - agg(REAL, DRIFT, kind, b), basic)
                for w1, w2 in itertools.combinations(worlds, 2):
                    d[f"{_side(REAL, w2)} - {_side(REAL, w1)}"] = boot.est(
                        lambda b, w1=w1, w2=w2: agg(REAL, w2, kind, b) - agg(REAL, w1, kind, b), basic)
                    for w in (w1, w2):
                        d[f"{_side(REAL, w)} - {_side(w1, w2)}"] = boot.est(
                            lambda b, w=w, w1=w1, w2=w2: agg(REAL, w, kind, b) - agg(w1, w2, kind, b), basic)
            res[kind] = d
        res["per_feature"] = {_side(x, y): {f: {"ks": a, "js": b_} for f, a, b_ in zip(feats, *sl.per_feature(x, y))}
                              for x, y in pairs}
        if ch == "structure":
            grp = {}
            for x, y in pairs:
                e = {g: sl.energy(x, y, cols=[fidx[f] for f in FEATURE_GROUPS[unit][g]])
                     for g in GROUPS if FEATURE_GROUPS[unit][g]}
                tot = sum(max(v, 0) for v in e.values()) or 1.0
                grp[_side(x, y)] = {"energy": e, "share": {g: max(v, 0) / tot for g, v in e.items()},
                                    "rank": sorted(e, key=lambda g: -e[g])}
            res["group_contribution"] = grp
        else:
            tc = {k: token_counts(p.texts, lexicon) for k, p in corpora.items()}
            grp = {}
            for x, y in pairs:
                js = {g: _js_counts(tc[x][g], tc[y][g]) for g in GROUPS}
                grp[_side(x, y)] = {"token_js": js, "rank": sorted([g for g in js if js[g] is not None],
                                                                   key=lambda g: -js[g])}
            res["group_contribution"] = grp
        out[ch] = res
    return out


def analyze(corpora: dict[str, Packs], unit: str, *, scorers: list[FrozenScorer] = (), lexicon: dict | None = None,
            seed: int = 0, n_boot: int = 2000, scale_ref: str | None = None) -> dict:
    """One scale: balanced corpora, feature-level sides, and the per-corpus scores of each frozen scorer."""
    n_min = min(len(p) for p in corpora.values())
    if n_min < 10:
        return {"error": f"too few packets ({ {k: len(p) for k, p in corpora.items()} })"}
    bal = balance(corpora, seed)
    boot = Boot({k: p.clusters for k, p in bal.items()}, n_boot, seed)
    res = {"n_per_corpus": len(next(iter(bal.values()))), "clusters": {k: len(set(p.clusters)) for k, p in bal.items()},
           "scale_ref": scale_ref or "pooled", "sides": sides(bal, unit, boot, lexicon=lexicon, scale_ref=scale_ref)}
    res["scores"] = {f"{s.auditor}:{s.meta.get('name', i)}": score_corpora(s, bal, boot)
                     for i, s in enumerate(scorers) if s.unit == unit}
    return res


def corpus_sides(real: dict | None, worlds: dict[str, list[dict]], *, n_boot: int, seed: int,
                 drift: dict | None = None) -> dict:
    """Corpus-scale structure distances for every pair (Enron fixed, generated runs resampled)."""
    rng = np.random.default_rng(seed)
    names = ([REAL] if real is not None else []) + ([DRIFT] if drift is not None else []) + list(worlds)
    pairs = _pairs(names)

    def summaries(pick):
        d = {w: merge_summaries([runs[i] for i in pick(len(runs))]) for w, runs in worlds.items()}
        if real is not None:
            d[REAL] = real
        if drift is not None:
            d[DRIFT] = drift
        return d

    def all_pairs(d):
        return {_side(a, b): profile_distances(d[a], d[b]) for a, b in pairs}
    point = all_pairs(summaries(lambda n: range(n)))
    boots = [all_pairs(summaries(lambda n: rng.integers(0, n, n))) for _ in range(n_boot)]
    metrics = {}
    for k in next(iter(point.values())):
        row = {}
        for side, v in point.items():
            if v[k] is None:
                row[side] = None
                continue
            bv = np.array([np.nan if x[side][k] is None else x[side][k] for x in boots], float)
            bv = bv[~np.isnan(bv)]
            row[side] = {"value": v[k], "ci95": [float(np.percentile(bv, 2.5)), float(np.percentile(bv, 97.5))]
                         if len(bv) else [None, None]}
        metrics[k] = row
    scal = {w: S.scalars(merge_summaries(r)) for w, r in worlds.items()}
    if real is not None:
        scal[REAL] = S.scalars(real)
    if drift is not None:
        scal[DRIFT] = S.scalars(drift)
    return {"metrics": metrics, "scalars": scal}


def headline(res: dict) -> dict:
    """Point values of the side lengths per scale and channel."""
    out = {}
    for u in UNITS:
        a = res["units"].get(u, {})
        if "sides" not in a:
            continue
        out[u] = {ch: {kind: {k: (None if v["value"] is None else round(v["value"], 4)) for k, v in d.items()}
                       for kind, d in a["sides"][ch].items() if kind in ("energy", "ks_mean", "js_mean")}
                  for ch in CHANNELS}
    return out


# --------------------------------------------------------------------- main
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m simulator.evaluation.triangulation")
    ap.add_argument("--corpus", nargs=2, action="append", metavar=("NAME", "GLOB"), required=True,
                    help="a generated world's evaluation runs (repeat per world; the Enron-shaped world first)")
    ap.add_argument("--real-test", default="G-dev", help="the Enron test split (never D_final / D_A-train)")
    ap.add_argument("--real-drift", default=DRIFT_SPEC,
                    help="earlier real Enron for the real-vs-real drift side ('' to omit; never D_final / D_A-train)")
    ap.add_argument("--scorer", action="append", type=Path, default=[], help="a FrozenScorer pickle (repeatable)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-boot-corpus", type=int, default=300)
    ap.add_argument("--per-run", type=int, default=None, help="packets kept per run and scale")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", choices=("conv", "auto", "subject", "chain"), default="conv",
                    help="thread definition, the same for Enron and every generated world. conv (default): "
                         "conversations reconstructed from subject, participants and time "
                         "(simulator/evaluation/conversations.py). auto/chain: the pre-2026-11-12 tables "
                         "(Enron by subject, template runs by reply chain)")
    ap.add_argument("--scale", choices=("drift", "real", "pooled"), default="drift",
                    help="feature standardization: drift (default) = mean/sd of the earlier-Enron drift corpus "
                         "(D_G-train), a fixed yardstick; real = the Enron test split; pooled = all corpora "
                         "(pre-2026-11-13; distances then depend on which worlds are included)")
    ap.add_argument("--retention", type=float, default=1.0,
                    help="observation model for generated runs: P(an observable mailbox keeps a received message) "
                         "(structural.load_sim); fitted on D_G-train, the same for every world")
    ap.add_argument("--retention-answered", type=float, default=None,
                    help="observation model: P(keep a received message the owner replied to); default --retention")
    ap.add_argument("--cache", type=Path, default=None, help="pickle of the loaded runs (reused when present)")
    ap.add_argument("--drop-one-way", type=int, default=None,
                    help="graymail twin check: drop one-way bulk senders (K+ messages into observed mailboxes, "
                         "never written to) from Enron and every world alike (structural.drop_one_way)")
    a = ap.parse_args(argv)
    parse_split(a.real_test)
    if a.real_drift:
        parse_split(a.real_drift)
    from simulator.runlog import Run
    worlds = {n: expand(g) for n, g in a.corpus}
    frozen = [Path(d[0]) / "scenario.frozen.yaml" for d in worlds.values()]
    scorers = [FrozenScorer.load(p) for p in a.scorer]
    inputs = frozen + list(a.scorer) + [S.PROC / "structural_enron.jsonl", S.PROC / "partition_manifest.jsonl"]
    with Run("triangulation", {k: str(v) for k, v in vars(a).items()}, inputs=inputs,
             manifest_path=a.out.with_suffix(".manifest.json"), index=False) as run:
        key = json.dumps([worlds, a.seed, a.per_run, a.threads, a.retention, a.retention_answered]
                         + ([a.drop_one_way] if a.drop_one_way else []))
        data = None
        if a.cache and a.cache.exists():
            c = pickle.loads(a.cache.read_bytes())
            data = c.get("by_world") if c.get("key") == key else None
        if data is None:
            data = {n: load_world(d, a.per_run or per_run_keep(len(d)), a.seed, a.workers, a.threads,
                                     (a.retention, a.retention_answered), a.drop_one_way)
                    for n, d in worlds.items()}
            if a.cache:
                a.cache.write_bytes(pickle.dumps({"key": key, "by_world": data}))
        print("loaded " + ", ".join(f"{n}: {len(d)} runs" for n, d in worlds.items()), flush=True)
        real_threads = "conv" if a.threads == "conv" else "subject"
        real = load_real(a.real_test, real_threads, a.drop_one_way)
        drift = load_real(a.real_drift, real_threads, a.drop_one_way) if a.real_drift else None
        lex = scenario_lexicon(frozen) if len(frozen) == 2 else {}
        res = {"harness": "triangulation, design-independent parts: loaders, features, side lengths, frozen-scorer "
                          "score distributions; nothing is trained on Enron, nothing is trained here",
               "corpora": {**{n: f"generated: {len(d)} runs" for n, d in worlds.items()}, REAL: real["source"],
                           **({DRIFT: drift["source"]} if drift else {})},
               "reporting": "soft: distances with 95% cluster-bootstrap intervals (generated packets by run, Enron "
                            "packets by sender), basic intervals for plug-in KS/JS/W1, U-statistic energy distance; "
                            "no pass/fail margin",
               "seeds": {"analysis": a.seed, "n_boot": a.n_boot, "n_boot_corpus": a.n_boot_corpus,
                         "per_run_packets": a.per_run or {n: per_run_keep(len(d)) for n, d in worlds.items()}},
               "threads": a.threads, "scale": a.scale, "retention": a.retention, "retention_answered": a.retention_answered,
               "feature_groups": FEATURE_GROUPS,
               "scenario_lexicon": {"size": len(lex), "by_group": dict(Counter(lex.values()))},
               "inputs": {n: data[n]["runs"] for n in worlds},
               "scorers": [{"auditor": s.auditor, "unit": s.unit, **s.meta} for s in scorers],
               "units": {}}
        for u in UNITS:
            corpora = {REAL: real["packets"][u], **({DRIFT: drift["packets"][u]} if drift else {}),
                       **{n: data[n]["packets"][u] for n in worlds}}
            ref = None if a.scale == "pooled" else (DRIFT if a.scale == "drift" else REAL)
            if ref is not None and ref not in corpora:
                raise SystemExit(f"--scale {a.scale}: corpus {ref} is not in the analysis")
            res["units"][u] = analyze(corpora, u, scorers=scorers, lexicon=lex, seed=a.seed, n_boot=a.n_boot,
                                      scale_ref=ref)
            print(f"[{u}] done", flush=True)
        res["corpus"] = {"structure": corpus_sides(real["summary"], {n: data[n]["summaries"] for n in worlds},
                                                   n_boot=a.n_boot_corpus, seed=a.seed,
                                                   drift=drift["summary"] if drift else None)}
        res["headline"] = headline(res)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1, default=float))
        run.outputs = [a.out]
        run.metrics = res["headline"]
        run.notes = {"enron_test": real["source"], "runs": {n: len(d) for n, d in worlds.items()}}
    print(json.dumps(res["headline"], indent=1))


if __name__ == "__main__":
    main()
