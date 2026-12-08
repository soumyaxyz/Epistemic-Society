"""Structural (text-free) statistics and a structure-only source discriminator.

One normalized message table for real corpora (calibration/structural_table.py
output, one split at a time) and for generated corpora (a run directory from
`python -m simulator.generate`), and one set of statistics computed the same
way on both:

  rhythm        7x24 send-time distribution of observable senders (local time)
  reply         P(observable recipient B replies to m's sender in m's thread
                within 7 days), the calibration/build_decisions.py rule;
                latency from m to B's first such reply
  recipients    To count of new messages, recipients per message, Cc share
  threads       messages per thread
  external      share of observable-sent mail with no recipient inside the
                sender's organization (the measurable personal/outside share)
  volume        messages sent per observable actor per 30-day window
  graph         per 30-day window, directed graph among observable actors:
                reciprocity, average clustering, density, mean shortest path
                (largest weakly connected component, undirected), normalized
                total degree deg/(n-1)

Observable actors: Enron custodians (their sent mail is fully observed) and,
in a generated corpus, every human agent. Enron's splits are chronological
slices; each is compared on its dense core window (`CORE_WINDOWS`), where
custodian mailboxes are nearly complete, so generated corpora are compared
unthinned.

The structure-only discriminator is a classifier two-sample test on
mailbox-window packets (one observable sender, one 30-day window, >= 3 sent
messages) and on thread packets (3-30 messages), with features computed from
headers and timing only, never text. It reports AUROC and
Delta = 2(AUROC - 0.5) like simulator/evaluation/source_oracle.py, from
out-of-fold predictions of a logistic regression (the source oracle's
pipeline) and a gradient-boosted tree auditor, with a bootstrap 95% interval.

Run (development comparison):
  python -m simulator.evaluation.structural --runs DIR [DIR ...] --split G-dev --out results/x.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "calibration/processed"
WINDOW_S = 30 * 86400.0
REPLY_WINDOW_S = 7 * 86400.0
MAX_RECIPIENTS = 20
LOCKED_SPLITS = {"final", "A-train"}
# Enron is partitioned chronologically by dependency group (calibration/build_partition.py):
# D_G-train runs to May 2001, D_G-dev is Jun-Oct 2001 (>= 86% of custodian mail Jul-Sep),
# D_A-train Oct-Nov 2001, D_final Dec 2001 on. Each split is compared on its dense core,
# where it holds (nearly) complete mailboxes, so generated corpora need no thinning.
CORE_WINDOWS = {("enron", "G-train"): (None, "2001-06-01"), ("enron", "G-dev"): ("2001-07-01", "2001-10-01"),
                ("enron", "A-train"): ("2001-10-01", "2001-12-01"), ("enron", "final"): ("2001-12-01", "2002-04-01")}  # opened only by the sealed protocol (simulator/evaluation/sealed_e2e.py)


@dataclass
class Table:
    rows: list[dict]
    observable: set[str]
    org_of: dict[str, str | None] = field(default_factory=dict)
    source: str = ""

    def org(self, addr: str) -> str | None:
        if addr in self.org_of:
            return self.org_of[addr]
        return addr.rsplit("@", 1)[-1] if "@" in addr else None


# ------------------------------------------------------------------ loading
def split_fraction(corpus: str, split: str) -> float:
    """Share of the corpus's observable-sent messages that fall in `split`."""
    c = Counter()
    with (PROC / f"structural_{corpus}.jsonl").open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["custodian"]:
                c[d["split"]] += 1
    return c[split] / max(sum(c.values()), 1)


def _epoch(day: str | None) -> float | None:
    return None if day is None else datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp()


def conversation_threads(t: Table) -> Table:
    """Replace each row's subject-group thread by its reconstructed conversation
    (simulator/evaluation/conversations.py), the one threading rule applied to
    real and generated mail alike. The subject key stays in r["subj"]."""
    from simulator.evaluation.conversations import reconstruct
    for r in t.rows:
        r.setdefault("subj", r["thread"])
    for r, c in zip(t.rows, reconstruct(t.rows)):
        r["thread"] = c
    return t


def load_real(corpus: str, split: str, *, window: tuple[str | None, str | None] | None = None,
              allow_locked: bool = False, threads: str = "subject") -> Table:
    """One split of a corpus, restricted to a [start, end) UTC date window
    (default: the split's dense core in `CORE_WINDOWS`). `threads`: "subject"
    (the table's normalized-subject groups) or "conv" (`conversation_threads`)."""
    if split in LOCKED_SPLITS and not allow_locked:
        raise PermissionError(f"split {split!r} is sealed; only the sealed end-to-end protocol may open it")
    if window is None:
        window = CORE_WINDOWS.get((corpus, split), (None, None))
    lo, hi = _epoch(window[0]), _epoch(window[1])
    rows, obs = [], set()
    with (PROC / f"structural_{corpus}.jsonl").open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["split"] != split or (lo is not None and d["t"] < lo) or (hi is not None and d["t"] >= hi):
                continue
            d["run"] = ""
            rows.append(d)
            if d["custodian"]:
                obs.add(d["sender"])
    if corpus == "enron":
        obs = set(json.loads((PROC / "enron_custodians.json").read_text()).values())
    rows.sort(key=lambda r: r["t"])
    t = Table(rows, obs, source=f"{corpus}:{split}:{window[0]}..{window[1]}")
    return conversation_threads(t) if threads == "conv" else t


def load_sim(run_dir: str | Path, *, include_warmup: bool = False, observe: str | None = None,
             threads: str = "auto", retention: float = 1.0, retention_answered: float | None = None) -> Table:
    """Emails of a generated run (answer key), as a normalized table.
    Agent ids stand in for addresses; organization membership comes from
    the frozen scenario (agents without an org are their own outside party).

    `observe` (default: the scenario's `setting.observe`, else "humans"):
      humans   every human agent is observable and every email is a row;
      tracked  the Enron design: only tracked agents are observable
               (custodians) and the rows are the messages in their
               mailboxes, list deliveries included.
    `threads`: "subject" groups messages by normalized subject, exactly as the
    Enron table does (calibration.parse_enron.derive_thread_id), so thread and
    reply statistics are measured the same way on both sides; it needs real
    subject lines, which the writer model writes. "chain" uses the simulator's
    own reply chains. "conv" reconstructs conversations from subject,
    participants and time (`conversation_threads`), the rule that is also
    applied to the real table. `retention` (observation model, default 1 = complete mailboxes): each observable
    mailbox keeps each message it RECEIVED with this probability (seeded per run, message and mailbox); sent mail is
    always kept. A received message stays a row if any observable recipient kept it. The Enron corpus is such an
    observation: custodians deleted much received mail and kept their sent folders, so only ~22% of their replies
    have a visible parent (D_G-train). `retention_answered` (default: `retention`) applies instead to a received
    message the mailbox owner replied to (answered mail is filed or deleted more often). "auto" (default): "subject" when most of the run's
    emails are written by a writer model, "chain" for template text (whose
    subjects are the certified fallback's, not real)."""
    from calibration.parse_enron import derive_thread_id
    if threads == "auto":
        n = llm = 0
        with (Path(run_dir) / "answer_key/messages.jsonl").open(encoding="utf-8") as f:
            for line in f:
                n += 1
                llm += json.loads(line).get("writer") not in (None, "template")
        threads = "subject" if n and llm / n > 0.5 else "chain"
    import yaml
    run_dir = Path(run_dir)
    spec = yaml.safe_load((run_dir / "scenario.frozen.yaml").read_text())
    from simulator.scenario.schema import all_agent_entries
    from simulator.slots.extractor import strip_markers
    observe = observe or (spec.get("setting") or {}).get("observe", "humans")
    org_of, humans, tracked = {}, set(), set()
    for a, g in all_agent_entries(spec):
        org_of[a["id"]] = a.get("org") or (g or {}).get("org")
        if (g or {}).get("kind") not in ("automated", "list") and a.get("kind") not in ("automated", "list"):
            humans.add(a["id"])
            if a.get("tracked"):
                tracked.add(a["id"])
    obs = tracked if observe == "tracked" else humans
    rows = []
    answered = set()
    if retention < 1.0 or (retention_answered is not None and retention_answered < 1.0):
        with (run_dir / "answer_key/messages.jsonl").open(encoding="utf-8") as f:
            for line in f:
                m = json.loads(line)
                if m.get("in_reply_to"):
                    answered.add((m["in_reply_to"], m["sender"]))
    r_ans = retention if retention_answered is None else retention_answered
    with (run_dir / "answer_key/messages.jsonl").open(encoding="utf-8") as f:
        for line in f:
            m = json.loads(line)
            if m.get("warmup") and not include_warmup:
                continue
            if observe == "tracked" and not m.get("kept_mailbox", m.get("tracked_mailbox")):
                continue  # kept_mailbox (behavior mailbox_keeping): what the mailboxes still hold at collection
            if (retention < 1.0 or r_ans < 1.0) and m["sender"] not in obs:
                holders = [a for a in (m.get("tracked_mailbox") or [*m["to"], *m["cc"]]) if a in obs and a != m["sender"]]
                if not any(_u(f"{run_dir.name}:{m['message_id']}:{a}", 0)
                           < (r_ans if (m["message_id"], a) in answered else retention) for a in holders):
                    continue
            dt = datetime.fromisoformat(m["time"])
            meta = m.get("meta") or {}
            status = "forward" if meta.get("forward") else ("reply" if m.get("in_reply_to") else "new")
            rows.append({"id": f"{run_dir.name}:{m['message_id']}", "sender": m["sender"], "to": list(m["to"]),
                         "cc": list(m["cc"]), "t": dt.timestamp(), "hour": dt.hour, "weekday": dt.weekday(),
                         "thread": f"{run_dir.name}:" + (derive_thread_id(m.get("subject") or "", m["message_id"])
                                                          if threads in ("subject", "conv") else m["thread_id"]),
                         "status": status,
                         "n_words": len((m.get("body") or "").split()), "custodian": m["sender"] in obs,
                         "body": strip_markers(m.get("body") or ""), "run": run_dir.name})
    rows.sort(key=lambda r: r["t"])
    t = Table(rows, obs, {k: (v or f"self:{k}") for k, v in org_of.items()}, source=f"sim:{run_dir}")
    return conversation_threads(t) if threads == "conv" else t


def drop_one_way(t: Table, k: int) -> Table:
    """The table without one-way bulk senders: a sender outside the observed mailboxes with k or more messages
    into them that no observed mailbox ever wrote to (newsletters, notices, list servers, unanswered one-way
    correspondents). The same rule for a real and a generated table (graymail twin check)."""
    from collections import Counter
    wrote, into = Counter(), Counter()
    for r in t.rows:
        if r["sender"] in t.observable:
            for x in (*r["to"], *r["cc"]):
                wrote[x] += 1
        else:
            into[r["sender"]] += 1
    bulk = {s for s, n in into.items() if n >= k and wrote[s] == 0}
    return Table([r for r in t.rows if r["sender"] not in bulk], t.observable, t.org_of,
                 source=f"{t.source} (one-way senders with {k}+ messages dropped: {len(bulk)})")


def concat(tables: list[Table]) -> Table:
    rows = [r for t in tables for r in t.rows]
    rows.sort(key=lambda r: r["t"])
    org = {}
    for t in tables:
        org.update(t.org_of)
    return Table(rows, set().union(*(t.observable for t in tables)), org, source="+".join(t.source for t in tables))


def _u(key: str, seed: int) -> float:
    return int(hashlib.sha1(f"{seed}:{key}".encode()).hexdigest()[:12], 16) / 16 ** 12


def thin(table: Table, fraction: float, seed: int = 0) -> Table:
    """Keep each thread with probability `fraction` (whole threads)."""
    if fraction >= 1.0:
        return table
    rows = [r for r in table.rows if _u(r["thread"], seed) < fraction]
    return Table(rows, table.observable, table.org_of, source=f"{table.source}|thin{fraction:.3f}")


# --------------------------------------------------------------- statistics
def rhythm(t: Table) -> np.ndarray:
    h = np.zeros(168)
    for r in t.rows:
        if r["custodian"]:
            h[r["weekday"] * 24 + r["hour"]] += 1
    return h


def reply_pairs(t: Table) -> dict:
    """The build_decisions.py label rule on any table."""
    by_thread = defaultdict(list)
    for r in t.rows:  # rows are time-sorted, so each thread list is too
        by_thread[r["thread"]].append(r)
    n, lat, replied_ids = 0, [], set()
    for th in by_thread.values():
        for i, r in enumerate(th):
            rec = r["to"] + r["cc"]
            if not 1 <= len(rec) <= MAX_RECIPIENTS or r["n_words"] < 3:
                continue
            for b in rec:
                if b == r["sender"] or b not in t.observable:
                    continue
                n += 1
                for x in th[i + 1:]:
                    if x["t"] - r["t"] > REPLY_WINDOW_S:
                        break
                    if x["t"] > r["t"] and x["sender"] == b and r["sender"] in (x["to"] + x["cc"]):
                        lat.append((x["t"] - r["t"]) / 3600.0)
                        replied_ids.add(r["id"])
                        break
    return {"n": n, "rate": len(lat) / max(n, 1), "latency_h": lat, "replied_ids": replied_ids}


def recipients(t: Table) -> dict:
    sent = [r for r in t.rows if r["custodian"]]
    new = [r for r in sent if r["status"] == "new" and r["to"]]
    return {"to_new": [min(len(r["to"]), 10) for r in new], "n_rec": [len(r["to"]) + len(r["cc"]) for r in sent],
            "cc_share": float(np.mean([bool(r["cc"]) for r in sent])) if sent else float("nan"),
            "cc_share_new": float(np.mean([bool(r["cc"]) for r in new])) if new else float("nan")}


def thread_lengths(t: Table) -> list[int]:
    return list(Counter(r["thread"] for r in t.rows).values())


def external_share(t: Table) -> float:
    sent = [r for r in t.rows if r["custodian"] and (r["to"] or r["cc"])]
    if not sent:
        return float("nan")
    ext = sum(1 for r in sent if all(t.org(a) != t.org(r["sender"]) for a in r["to"] + r["cc"]))
    return ext / len(sent)


def windows(t: Table) -> dict[tuple, list[dict]]:
    """30-day windows from each run's first message (a real table is one
    run; pooled generated runs keep their own windows)."""
    t0 = {}
    for r in t.rows:
        t0.setdefault(r.get("run", ""), r["t"])
    out = defaultdict(list)
    for r in t.rows:
        run = r.get("run", "")
        out[(run, int((r["t"] - t0[run]) // WINDOW_S))].append(r)
    return out


def volume(t: Table) -> list[int]:
    out = []
    for rows in windows(t).values():
        c = Counter(r["sender"] for r in rows if r["custodian"])
        out.extend(c.values())
    return out


def correspondents(t: Table) -> dict:
    """Distinct recipients per observable sender per 30-day window: all
    addresses, and observable addresses only (the custodian-to-custodian
    part the graph statistics see)."""
    allc, obsc = [], []
    for rows in windows(t).values():
        by = defaultdict(set)
        for r in rows:
            if r["custodian"]:
                by[r["sender"]].update(r["to"] + r["cc"])
        for s, v in by.items():
            v.discard(s)
            allc.append(len(v))
            obsc.append(sum(1 for a in v if a in t.observable))
    return {"all": allc, "observable": obsc}


def graph_stats(t: Table, min_nodes: int = 5) -> dict:
    import networkx as nx
    per = defaultdict(list)
    deg = []
    for rows in windows(t).values():
        g = nx.DiGraph()
        for r in rows:
            if not r["custodian"]:
                continue
            for b in r["to"] + r["cc"]:
                if b in t.observable and b != r["sender"]:
                    g.add_edge(r["sender"], b)
        n = g.number_of_nodes()
        if n < min_nodes:
            continue
        u = g.to_undirected()
        per["reciprocity"].append(nx.reciprocity(g))
        per["clustering"].append(nx.average_clustering(u))
        per["density"].append(nx.density(g))
        per["nodes"].append(n)
        cc = max(nx.connected_components(u), key=len)
        per["path_length"].append(nx.average_shortest_path_length(u.subgraph(cc)) if len(cc) > 1 else 0.0)
        deg.extend(d / (n - 1) for _, d in u.degree())
    return {"windows": len(per["nodes"]), **{k: v for k, v in per.items()}, "degree_norm": deg}


def summarize(t: Table) -> dict:
    """All statistics, raw samples included (for distances)."""
    rp = reply_pairs(t)
    rc = recipients(t)
    return {"source": t.source, "messages": len(t.rows), "observable_sent": sum(r["custodian"] for r in t.rows),
            "rhythm": rhythm(t), "reply": rp, "recipients": rc, "thread_lengths": thread_lengths(t),
            "external_share": external_share(t), "volume": volume(t), "graph": graph_stats(t),
            "correspondents": correspondents(t)}


# ---------------------------------------------------------------- distances
def _ks(a, b) -> float | None:
    from scipy.stats import ks_2samp
    return float(ks_2samp(a, b).statistic) if len(a) and len(b) else None


def _w1(a, b, log: bool = False) -> float | None:
    from scipy.stats import wasserstein_distance
    if not len(a) or not len(b):
        return None
    if log:
        a, b = np.log1p(a), np.log1p(b)
    return float(wasserstein_distance(a, b))


def _js(p: np.ndarray, q: np.ndarray) -> float:
    p, q = p / max(p.sum(), 1e-12), q / max(q.sum(), 1e-12)
    m = (p + q) / 2
    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def _how(h: np.ndarray) -> np.ndarray:
    """Expand a 168-bin histogram into hour-of-week samples (for KS)."""
    return np.repeat(np.arange(168), h.astype(int))


def distances(real: dict, sim: dict) -> dict:
    rg, sg = real["graph"], sim["graph"]
    mean = lambda xs: float(np.mean(xs)) if len(xs) else None  # noqa: E731
    return {
        "rhythm_js": _js(real["rhythm"], sim["rhythm"]),
        "rhythm_ks_hour_of_week": _ks(_how(real["rhythm"]), _how(sim["rhythm"])),
        "reply_rate": {"real": real["reply"]["rate"], "sim": sim["reply"]["rate"],
                       "abs_diff": abs(real["reply"]["rate"] - sim["reply"]["rate"])},
        "latency_ks": _ks(real["reply"]["latency_h"], sim["reply"]["latency_h"]),
        "latency_w1_log": _w1(real["reply"]["latency_h"], sim["reply"]["latency_h"], log=True),
        "to_new_ks": _ks(real["recipients"]["to_new"], sim["recipients"]["to_new"]),
        "n_rec_w1_log": _w1(real["recipients"]["n_rec"], sim["recipients"]["n_rec"], log=True),
        "cc_share": {"real": real["recipients"]["cc_share"], "sim": sim["recipients"]["cc_share"]},
        "thread_length_ks": _ks(real["thread_lengths"], sim["thread_lengths"]),
        "thread_length_w1_log": _w1(real["thread_lengths"], sim["thread_lengths"], log=True),
        "external_share": {"real": real["external_share"], "sim": sim["external_share"]},
        "volume_ks": _ks(real["volume"], sim["volume"]),
        "volume_w1_log": _w1(real["volume"], sim["volume"], log=True),
        "degree_ks": _ks(rg["degree_norm"], sg["degree_norm"]),
        "reciprocity": {"real": mean(rg.get("reciprocity", [])), "sim": mean(sg.get("reciprocity", []))},
        "clustering": {"real": mean(rg.get("clustering", [])), "sim": mean(sg.get("clustering", []))},
        "path_length": {"real": mean(rg.get("path_length", [])), "sim": mean(sg.get("path_length", []))},
        "graph_nodes": {"real": mean(rg.get("nodes", [])), "sim": mean(sg.get("nodes", []))},
        "correspondents_ks": _ks(real["correspondents"]["all"], sim["correspondents"]["all"]),
        "correspondents_w1_log": _w1(real["correspondents"]["all"], sim["correspondents"]["all"], log=True),
        "correspondents_observable_ks": _ks(real["correspondents"]["observable"],
                                            sim["correspondents"]["observable"]),
    }


def scalars(s: dict) -> dict:
    """Point summaries for tables."""
    lat = s["reply"]["latency_h"]
    g = s["graph"]
    mean = lambda xs: float(np.mean(xs)) if len(xs) else None  # noqa: E731
    return {"messages": s["messages"], "reply_rate": s["reply"]["rate"], "reply_n": s["reply"]["n"],
            "latency_p50_h": float(np.median(lat)) if lat else None,
            "to_new_mean": mean(s["recipients"]["to_new"]), "cc_share": s["recipients"]["cc_share"],
            "thread_len_mean": mean(s["thread_lengths"]), "external_share": s["external_share"],
            "volume_median": float(np.median(s["volume"])) if s["volume"] else None,
            "weekend_share": float(s["rhythm"][120:].sum() / max(s["rhythm"].sum(), 1)),
            "reciprocity": mean(g.get("reciprocity", [])), "clustering": mean(g.get("clustering", [])),
            "path_length": mean(g.get("path_length", [])), "graph_nodes": mean(g.get("nodes", [])),
            "density": mean(g.get("density", [])),
            "degree_norm_p50": float(np.median(g["degree_norm"])) if g.get("degree_norm") else None,
            "correspondents_p50": float(np.median(s["correspondents"]["all"])) if s["correspondents"]["all"] else None,
            "correspondents_mean": mean(s["correspondents"]["all"]),
            "correspondents_observable_mean": mean(s["correspondents"]["observable"])}


# ------------------------------------------------------------ discriminator
# Features that only reflect the corpus's observation design are left out: whether a recipient's
# replies are observable (Enron observes 147 custodians in a far larger organization, a generated
# corpus every agent) would separate the sources without saying anything about behavior.
MAILBOX_FEATURES = ["log_n", "mean_log_rec", "multi_rec_share", "cc_share", "reply_share", "forward_share",
                    "offhours_share", "weekend_share", "log_median_gap_h", "burstiness", "log_distinct_rec",
                    "rec_diversity", "external_share", "own_thread_repeat_share", "hour_entropy"]
THREAD_FEATURES = ["log_size", "n_senders", "log_participants", "log_span_h", "log_median_gap_h", "burstiness",
                   "mean_log_rec", "cc_share", "reply_share", "offhours_share"]


def _gaps_h(ts: list[float]) -> list[float]:
    ts = sorted(ts)
    return [(b - a) / 3600.0 for a, b in zip(ts, ts[1:])]


def _burst(g: list[float]) -> float:
    if len(g) < 2:
        return 0.0
    m, s = float(np.mean(g)), float(np.std(g))
    return (s - m) / (s + m) if s + m > 0 else 0.0


def _offhours(r) -> bool:
    return r["weekday"] >= 5 or not 8 <= r["hour"] < 18


def _entropy(xs) -> float:
    c = np.array(list(Counter(xs).values()), dtype=float)
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def mailbox_packets(t: Table, replied_ids: set[str], min_messages: int = 3) -> list[list[dict]]:
    """One packet per (observable sender, 30-day window from that sender's
    own first message), the calibration/packetize.py windowing rule."""
    by = defaultdict(list)
    for r in t.rows:
        if r["custodian"]:
            by[(r.get("run", ""), r["sender"])].append(r)
    out = []
    for msgs in by.values():
        i = 0
        while i < len(msgs):
            j = i
            while j < len(msgs) and msgs[j]["t"] - msgs[i]["t"] <= WINDOW_S:
                j += 1
            if j - i >= min_messages:
                out.append(msgs[i:j])
            i = j
    return out


def mailbox_features(p: list[dict], t: Table, replied_ids: set[str]) -> list[float]:
    n = len(p)
    rec = [r["to"] + r["cc"] for r in p]
    flat = [a for x in rec for a in x]
    g = _gaps_h([r["t"] for r in p])
    th = Counter(r["thread"] for r in p)
    sender = p[0]["sender"]
    return [math.log1p(n), float(np.mean([math.log1p(len(x)) for x in rec])),
            float(np.mean([len(x) > 1 for x in rec])), float(np.mean([bool(r["cc"]) for r in p])),
            float(np.mean([r["status"] == "reply" for r in p])), float(np.mean([r["status"] == "forward" for r in p])),
            float(np.mean([_offhours(r) for r in p])), float(np.mean([r["weekday"] >= 5 for r in p])),
            math.log1p(float(np.median(g))) if g else 0.0, _burst(g), math.log1p(len(set(flat))),
            len(set(flat)) / max(len(flat), 1),
            float(np.mean([bool(x) and all(t.org(a) != t.org(sender) for a in x) for x in rec])),
            sum(c for c in th.values() if c > 1) / n, _entropy([r["hour"] for r in p])]


def thread_packets(t: Table, lo: int = 3, hi: int = 30) -> list[list[dict]]:
    by = defaultdict(list)
    for r in t.rows:
        by[r["thread"]].append(r)
    return [v for v in by.values() if lo <= len(v) <= hi]


def thread_features(p: list[dict], t: Table) -> list[float]:
    rec = [r["to"] + r["cc"] for r in p]
    g = _gaps_h([r["t"] for r in p])
    parts = {r["sender"] for r in p} | {a for x in rec for a in x}
    span = (max(r["t"] for r in p) - min(r["t"] for r in p)) / 3600.0
    return [math.log(len(p)), float(len({r["sender"] for r in p})), math.log1p(len(parts)), math.log1p(span),
            math.log1p(float(np.median(g))) if g else 0.0, _burst(g),
            float(np.mean([math.log1p(len(x)) for x in rec])), float(np.mean([bool(r["cc"]) for r in p])),
            float(np.mean([r["status"] == "reply" for r in p])), float(np.mean([_offhours(r) for r in p]))]


def two_sample(X_real: np.ndarray, X_sim: np.ndarray, *, seed: int = 0, n_boot: int = 1000,
               clusters: list | None = None) -> dict:
    """Out-of-fold scores of two auditors (logistic regression, as in
    source_oracle._evaluate; gradient-boosted trees), each reported softly
    (simulator/evaluation/soft_report.py: AUROC, Delta, 95% bootstrap
    intervals over `clusters` (else packets), ROC, TPR at 1/5/10% FPR).
    Folds are grouped by cluster when clusters are given."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from simulator.evaluation.soft_report import soft_metrics
    X = np.vstack([X_real, X_sim])
    y = np.array([0] * len(X_real) + [1] * len(X_sim))
    k = int(min(5, np.bincount(y, minlength=2).min()))
    if k < 2:
        return {"n_real": len(X_real), "n_sim": len(X_sim), "auroc": None}
    groups = None
    if clusters is not None and min(len(set(np.asarray(clusters, dtype=object)[y == c].tolist())) for c in (0, 1)) >= k:
        cv, groups = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed), list(clusters)
    else:
        cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    out = {"n_real": int(len(X_real)), "n_sim": int(len(X_sim)), "folds": "grouped" if groups else "stratified"}
    for name, model in (("logreg", make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))),
                        ("gbt", HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
                                                               random_state=seed))):
        p = cross_val_predict(model, X, y, cv=cv, groups=groups, method="predict_proba")[:, 1]
        m = soft_metrics(y, p, clusters, n_boot=n_boot, seed=seed)
        m["ci95"] = m["auroc_ci95"]
        out[name] = m
    out["univariate_auroc"] = [float(roc_auc_score(y, X[:, j])) for j in range(X.shape[1])]
    best = max(("logreg", "gbt"), key=lambda m: out[m]["auroc"])
    out["primary"] = best
    out["auroc"], out["delta"] = out[best]["auroc"], out[best]["delta"]
    return out


def cluster_of(p: list[dict]) -> str:
    """Bootstrap / fold cluster of a packet: a generated packet's run, a real packet's (first) sender."""
    return p[0].get("run") or p[0]["sender"]


def _cap(packets: list, n: int | None, seed: int) -> list:
    if n is None or len(packets) <= n:
        return packets
    idx = np.random.default_rng(seed).choice(len(packets), n, replace=False)
    return [packets[i] for i in sorted(idx)]


def discriminate(real: Table, sim: Table, *, cap: int | None = 400, seed: int = 0,
                 real_replied: set | None = None, sim_replied: set | None = None) -> dict:
    rr = real_replied if real_replied is not None else reply_pairs(real)["replied_ids"]
    sr = sim_replied if sim_replied is not None else reply_pairs(sim)["replied_ids"]
    mr = _cap(mailbox_packets(real, rr), cap, seed)
    ms = _cap(mailbox_packets(sim, sr), cap, seed)
    tr = _cap(thread_packets(real), cap, seed)
    ts = _cap(thread_packets(sim), cap, seed)
    res = {"features": {"mailbox": MAILBOX_FEATURES, "group": THREAD_FEATURES}}
    res["mailbox"] = two_sample(np.array([mailbox_features(p, real, rr) for p in mr]).reshape(-1, len(MAILBOX_FEATURES)),
                                np.array([mailbox_features(p, sim, sr) for p in ms]).reshape(-1, len(MAILBOX_FEATURES)),
                                seed=seed, clusters=[cluster_of(p) for p in mr + ms])
    res["mailbox"]["univariate_auroc"] = dict(zip(MAILBOX_FEATURES, res["mailbox"].get("univariate_auroc", [])))
    res["group"] = two_sample(np.array([thread_features(p, real) for p in tr]).reshape(-1, len(THREAD_FEATURES)),
                              np.array([thread_features(p, sim) for p in ts]).reshape(-1, len(THREAD_FEATURES)),
                              seed=seed, clusters=[cluster_of(p) for p in tr + ts])
    res["group"]["univariate_auroc"] = dict(zip(THREAD_FEATURES, res["group"].get("univariate_auroc", [])))
    return res


def compare(real: Table, sim_tables: list[Table], keep: float = 1.0, *, seed: int = 0,
            cap: int | None = 400) -> dict:
    """Pool generated runs (optionally thinned by thread), then compute
    statistics, distances and the structure-only discriminator."""
    sim = concat([thin(s, keep, seed) for s in sim_tables])
    rs, ss = summarize(real), summarize(sim)
    return {"real": scalars(rs), "sim": scalars(ss), "distances": distances(rs, ss),
            "discriminator": discriminate(real, sim, cap=cap, seed=seed, real_replied=rs["reply"]["replied_ids"],
                                          sim_replied=ss["reply"]["replied_ids"]),
            "thinning": keep, "real_source": real.source}


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m simulator.evaluation.structural")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--corpus", default="enron")
    ap.add_argument("--split", default="G-dev", choices=["G-train", "G-dev"])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from simulator.runlog import Run
    with Run("structural_eval", {k: str(v) for k, v in vars(a).items()},
             manifest_path=a.out.with_suffix(".manifest.json"), index=False) as run:
        real = load_real(a.corpus, a.split)
        res = compare(real, [load_sim(r) for r in a.runs], )
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1, default=float))
        run.outputs = [a.out]
        run.metrics = {"mailbox_auroc": res["discriminator"]["mailbox"].get("auroc"),
                       "group_auroc": res["discriminator"]["group"].get("auroc")}
    print(json.dumps(run.metrics))


if __name__ == "__main__":
    main()
