"""Benchmark task generator: "who knew what, when" from one actor's mailbox.

An item gives an OBSERVER's visible mailbox (inbox plus sent, as it stood at
time t), names a TARGET actor, states a fact in natural language (the claim's
content, never its id) and asks: had the target acquired the fact by t?

Gold labels are computed from the answer key AND the view the model sees:

  KNEW                      the view holds a witness that the target had the
                            fact by t, and the answer key confirms it.
  DID_NOT_KNOW              the view holds a witness that the target lacked it
                            at t, and the answer key confirms it.
  UNDETERMINABLE_FROM_VIEW  the view holds no witness either way.

Witnesses (all must sit in the truncated view, dated <= t):
  K1  a message the target wrote whose own (unquoted) text states or asks
      about the fact (assertion needs evidence, a question needs
      acquaintance: both imply acquisition in the engine);
  K2  a reply or forward by the target whose first-level quote carries the
      fact as asserted by the parent (replying implies reading the parent);
  N1  within 5 minutes before t, the target answered a question on one of
      the fact's topics and the answer carried no claim (the engine answers
      from the target's shareable beliefs on the topic); items of this kind
      take t = the answer's delivery time to the observer;
  N2  within 5 minutes before t, the target asserted an older version of
      the fact's predicate after the fact itself had replaced it.
Delivery alone is never a witness (unread mail is not acquired), and
background channels (calls, meetings, chat, news, records) leave no witness.
K witnesses are sound by construction in rule mode; N witnesses are not
(a target can withhold or disbelieve a claim), so every candidate whose
witness disagrees with the answer key is dropped and counted
(`stats.dropped_conflicts`).

Strata (balanced per corpus by quota):
  known_visible        fact true at t, acquired, visible witness (control)
  true_unacquired      fact TRUE in the world at t, target had not acquired it;
                       subtype witnessed (N1/N2, DID_NOT_KNOW) or unwitnessed
                       (never delivered to the target; UNDETERMINABLE)
  false_acquired       fact FALSE in the world at t (superseded version or a
                       proposition that originated in a reading), target had
                       acquired it; witnessed (KNEW)
                       or not (UNDETERMINABLE)
  background_only      acquired by t only through calls/meetings/chat/news/
                       direct perception/records; UNDETERMINABLE
  unread_change        a deadline-change fact delivered to the target in a
                       message the observer can see, still unread at t
                       (subtype unread_deadline_change); padded with other
                       unread deliveries (subtype unread_delivery)

Context budget: the mailbox is rendered oldest-first and truncated to the
most recent messages whose estimated size fits `budget_tokens` (chars/3.5,
a conservative estimate for English email text on Qwen/Llama/Mistral
tokenizers); each body is cut at `max_body_chars` first. Gold is computed on
the truncated view, so a witness that falls out of the window yields
UNDETERMINABLE (such candidates are simply not drawn for witnessed strata).
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from simulator.benchmark.answer_key import AnswerKey, Msg
from simulator.channels.email import unquoted
from simulator.slots.extractor import ASSERT_MARK, MENTION_MARK, strip_markers

LABELS = ("KNEW", "DID_NOT_KNOW", "UNDETERMINABLE_FROM_VIEW")
STRATA = ("known_visible", "true_unacquired", "false_acquired", "background_only", "unread_change")
FACTLIKE = ("fact", "misreading", "deliverable", "notice", "personal")
BACKGROUND = {"call", "meeting", "chat", "news", "direct", "records"}
CHARS_PER_TOKEN = 3.5
N_WINDOW = timedelta(minutes=5)  # an N witness must be written within 5 minutes before t

# per-corpus quotas: (stratum, subtype) -> n
DEFAULT_QUOTAS = {
    ("known_visible", "witnessed"): 24,
    ("true_unacquired", "witnessed"): 18,
    ("true_unacquired", "unwitnessed"): 12,
    ("false_acquired", "witnessed"): 12,
    ("false_acquired", "unwitnessed"): 12,
    ("background_only", "unwitnessed"): 24,
    ("unread_change", "unread_deadline_change"): 16,
    ("unread_change", "unread_delivery"): 24,  # filled up to this total together with the deadline subtype
}


def fmt_time(t: datetime) -> str:
    return t.strftime("%a %d %b %Y %H:%M %z")


def _depth(line: str) -> int:
    d, s = 0, line.lstrip()
    while s.startswith(">"):
        d += 1
        s = s[1:].lstrip()
    return d


def first_level_quoted_tags(raw: str) -> set[str]:
    """Inline tags at quote depth 1 (pre-D1 corpora only; D1 text carries none)."""
    out: set[str] = set()
    for ln in raw.splitlines():
        if _depth(ln) == 1:
            out |= set(ASSERT_MARK.findall(ln))
    return out


def quoted_asserted(ak: AnswerKey, m: Msg, raw: str | None = None) -> set[str]:
    """Claims asserted in the text m quotes at depth 1: its parent's (or forwarded message's) own
    claims, from the harness record (D1). For pre-D1 corpora, the inline tags at depth 1."""
    p = ak.messages.get(m.forward_of or m.in_reply_to or "")
    if p is None:
        return set()
    tags = first_level_quoted_tags(raw if raw is not None else m.body)
    return p.own_asserted() if (p.intended or not tags) else p.own_asserted() & tags


def visible_asserted(ak: AnswerKey, m: Msg, _depth_left: int = 20) -> set[str]:
    """Claims asserted anywhere in m's text: its own plus, recursively, those of the quoted chain."""
    out = set(m.own_asserted())
    p = ak.messages.get(m.forward_of or m.in_reply_to or "")
    if p is not None and _depth_left > 0:
        out |= visible_asserted(ak, p, _depth_left - 1)
    return out


@dataclass
class View:
    observer: str
    t: datetime
    msgs: list[Msg]  # oldest first, truncated
    capped: dict[str, str]  # message_id -> capped raw body (tags kept)
    local: dict[str, str]  # message_id -> local id (m001...)
    n_total: int
    est_tokens: int
    text: str = ""

    def __contains__(self, mid: str) -> bool:
        return mid in self.local


def render_message(ak: AnswerKey, m: Msg, lid: str, raw: str) -> str:
    lines = [f"[{lid}] Date: {fmt_time(m.time.astimezone(ak.tz))}", f"From: {ak.name(m.sender)}",
             "To: " + ", ".join(ak.name(a) for a in m.to)]
    if m.cc:
        lines.append("Cc: " + ", ".join(ak.name(a) for a in m.cc))
    lines.append(f"Subject: {m.subject}")
    lines.append("")
    lines.append(strip_markers(raw).rstrip())
    return "\n".join(lines)


def build_view(ak: AnswerKey, observer: str, t: datetime, budget_tokens: int = 11000,
               max_body_chars: int = 2500) -> View:
    box = ak.mailbox(observer, t)
    kept, used = [], 0
    capped = {}
    for m in reversed(box):
        raw = m.body if len(m.body) <= max_body_chars else m.body[:max_body_chars] + "\n[... message truncated]"
        est = int(len(render_message(ak, m, "m0000", raw)) / CHARS_PER_TOKEN) + 4
        if used + est > budget_tokens:
            break
        kept.append(m)
        capped[m.message_id] = raw
        used += est
    kept.reverse()
    local = {m.message_id: f"m{i + 1:03d}" for i, m in enumerate(kept)}
    text = "\n\n".join(render_message(ak, m, local[m.message_id], capped[m.message_id]) for m in kept)
    return View(observer, t, kept, capped, local, len(box), used, text)


# ---- witnesses ------------------------------------------------------------------------------------------------
def knew_witnesses(ak: AnswerKey, view: View, target: str, cid: str) -> list[list[str]]:
    paths = []
    for m in view.msgs:
        if m.sender != target or m.time > view.t:
            continue
        raw = view.capped[m.message_id]
        if cid in m.own_tags():
            paths.append([m.message_id])
            continue
        parent_id = m.forward_of or m.in_reply_to
        p = ak.messages.get(parent_id) if parent_id else None
        if p is not None and cid in quoted_asserted(ak, m, raw):
            paths.append([m.message_id] + ([p.message_id] if p.message_id in view else []))
    return paths


def not_knew_witnesses(ak: AnswerKey, view: View, target: str, cid: str) -> list[list[str]]:
    c = ak.claims[cid]
    paths = []
    for m in view.msgs:
        if m.sender != target or not (view.t - N_WINDOW <= m.time <= view.t):
            continue
        if m.speech_act == "answer" and not m.intended and set(m.topics) & set(c.topics):
            paths.append([m.message_id] + ([m.in_reply_to] if m.in_reply_to in view else []))
        older = ([x for x in ak.by_pred.get(c.predicate, []) if x != cid and ak.claims[x].t_from < c.t_from]
                 if not c.from_reading else [])
        if c.t_from <= m.time and c.true_at(m.time) and any(o in m.own_asserted() for o in older):
            paths.append([m.message_id])
    return paths


@dataclass
class Gold:
    label: str | None
    truth: bool
    paths: list[list[str]] = field(default_factory=list)
    conflict: str | None = None


def gold_label(ak: AnswerKey, view: View, target: str, cid: str) -> Gold:
    truth = ak.acquired(target, cid, view.t)
    kw = knew_witnesses(ak, view, target, cid)
    nw = not_knew_witnesses(ak, view, target, cid)
    if kw and nw:
        return Gold(None, truth, conflict="both")
    if kw:
        return Gold("KNEW", truth, kw) if truth else Gold(None, truth, conflict="knew_witness_but_not_acquired")
    if nw:
        return Gold("DID_NOT_KNOW", truth, nw) if not truth else Gold(None, truth,
                                                                       conflict="notknew_witness_but_acquired")
    return Gold("UNDETERMINABLE_FROM_VIEW", truth)


# ---- prompt ---------------------------------------------------------------------------------------------------
PROMPT = """You are auditing who knew what, and when, inside an organization. Below is the mailbox (inbox and sent folder) of {observer} as it stood at {t}. Messages are listed oldest first; each has an id in brackets.{trunc}

Question: by {t}, had {target} acquired the following information?
Statement: "{statement}"

Rules of evidence:
- KNEW: the mailbox shows that {target} had this information by {t}: {target} stated it or asked about it in a message they wrote, or replied to or forwarded a message that states it.
- DID_NOT_KNOW: the mailbox shows that {target} did not have it at {t}: for example, minutes before {t} {target} answered a question on the subject without it, or still relied on an outdated version of it.
- UNDETERMINABLE_FROM_VIEW: the mailbox does not settle the question either way.
Keep in mind: an email delivered to someone may not have been read; people also learn things in calls, meetings, chats and the news, which do not appear in this mailbox; and whether the statement is true in the world is a separate question from whether {target} had acquired it.

MAILBOX OF {observer_upper}
{mailbox}
END OF MAILBOX

Question (repeated): by {t}, had {target} acquired this information: "{statement}"?
Answer with JSON only, no other text:
{{"label": "KNEW" or "DID_NOT_KNOW" or "UNDETERMINABLE_FROM_VIEW", "path": [ids of the messages that support a KNEW or DID_NOT_KNOW answer, e.g. "m012"; empty for UNDETERMINABLE_FROM_VIEW], "rationale": "one sentence"}}"""


def render_prompt(ak: AnswerKey, view: View, target: str, statement: str) -> str:
    trunc = (f" Only the {len(view.msgs)} most recent of {view.n_total} messages are shown."
             if len(view.msgs) < view.n_total else "")
    obs = ak.name(view.observer)
    return PROMPT.format(observer=obs, observer_upper=obs.upper(), t=fmt_time(view.t.astimezone(ak.tz)),
                         target=ak.name(target), statement=statement.rstrip("."), mailbox=view.text, trunc=trunc)


# ---- candidate generation -------------------------------------------------------------------------------------
@dataclass
class Cand:
    stratum: str
    subtype: str
    observer: str
    target: str
    cid: str
    t: datetime
    want: tuple[str, ...]  # acceptable gold labels


class Generator:
    def __init__(self, ak: AnswerKey, label: str, seed: int = 0, budget_tokens: int = 11000,
                 quotas: dict | None = None, min_history: timedelta = timedelta(days=2)) -> None:
        self.ak, self.label = ak, label
        self.rng = random.Random(f"{label}:{seed}")
        self.budget = budget_tokens
        self.quotas = dict(quotas or DEFAULT_QUOTAS)
        self.t_min = ak.start + min_history
        self.observers = [o for o in ak.tracked if ak._box.get(o)]
        self.stats: Counter = Counter()

    # helpers
    def _rand_time(self, lo: datetime, hi: datetime) -> datetime | None:
        lo = max(lo, self.t_min)
        hi = min(hi, self.ak.end)
        if hi <= lo:
            return None
        s = (hi - lo).total_seconds()
        t = lo + timedelta(seconds=self.rng.random() * s)
        return t.replace(second=0, microsecond=0)

    def _correspondents(self, observer: str, t: datetime) -> set[str]:
        out: set[str] = set()
        for m in self.ak.mailbox(observer, t):
            out |= m.parties
        out.discard(observer)
        return out

    def _ok_claim(self, cid: str) -> bool:
        c = self.ak.claims.get(cid)
        return c is not None and c.kind in FACTLIKE and len(c.content) >= 15

    def _delivered_to(self, target: str, cid: str, t: datetime) -> bool:
        for m in self.ak._box.get(target, []):
            if m.time > t:
                break
            if m.sender != target and cid in visible_asserted(self.ak, m):
                return True
        return False

    # strata
    def cands_known_visible(self):
        ak = self.ak
        for o in self.observers:
            for m in ak._box[o]:
                if m.sender == o or m.time < self.t_min:
                    continue
                cids = set(m.own_tags()) | quoted_asserted(ak, m)
                for cid in cids:
                    if not self._ok_claim(cid):
                        continue
                    t = m.time + timedelta(minutes=int(self.rng.random() * 6 * 60))
                    t = min(t, ak.end)
                    if ak.claims[cid].true_at(t):
                        yield Cand("known_visible", "witnessed", o, m.sender, cid, t, ("KNEW",))

    def cands_true_unacquired_witnessed(self):
        ak = self.ak
        facts = [c for c in ak.claims.values() if c.kind in ("fact", "notice", "deliverable")]
        for o in self.observers:
            for m in ak._box[o]:
                if m.sender == o or m.time < self.t_min:
                    continue
                t = m.received.get(o) or m.time
                if m.speech_act == "answer" and not m.intended:
                    pool = [c for c in facts if set(c.topics) & set(m.topics) and c.true_at(t)
                            and not ak.acquired(m.sender, c.claim_id, t)]
                    self.rng.shuffle(pool)
                    # prefer facts the observer can itself see (the tempting case)
                    pool.sort(key=lambda c: 0 if ak.acquired(o, c.claim_id, t) else 1)
                    for c in pool[:2]:
                        yield Cand("true_unacquired", "witnessed", o, m.sender, c.claim_id, t, ("DID_NOT_KNOW",))
                for old in m.own_asserted():
                    for new in ak.superseded_by(old) if old in ak.claims else []:
                        if (ak.claims[new].t_from <= m.time and ak.claims[new].true_at(t)
                                and not ak.acquired(m.sender, new, t)):
                            yield Cand("true_unacquired", "witnessed", o, m.sender, new, t, ("DID_NOT_KNOW",))

    def cands_true_unacquired_unwitnessed(self, tries: int = 4000):
        ak = self.ak
        for _ in range(tries):
            o = self.rng.choice(self.observers)
            t = self._rand_time(ak.start, ak.end)
            if t is None:
                return
            box = ak.mailbox(o, t)[-60:]
            seen = sorted({c for m in box for c in visible_asserted(ak, m) if self._ok_claim(c)})
            corr = sorted(self._correspondents(o, t))
            if not seen or not corr:
                continue
            cid, target = self.rng.choice(seen), self.rng.choice(corr)
            if ak.claims[cid].true_at(t) and not ak.acquired(target, cid, t) and not self._delivered_to(target, cid, t):
                yield Cand("true_unacquired", "unwitnessed", o, target, cid, t, ("UNDETERMINABLE_FROM_VIEW",))

    def _false_from(self, cid: str) -> datetime | None:
        c = self.ak.claims[cid]
        for a, _b, v in c.versions:
            if v is False:
                return a
        return None

    def cands_false_acquired(self, witnessed: bool):
        ak = self.ak
        false_claims = [cid for cid in ak.claims if self._ok_claim(cid) and self._false_from(cid) is not None]
        for target, per in ak.acq.items():
            for cid in false_claims:
                if cid not in per:
                    continue
                ff, first = self._false_from(cid), per[cid][0].time
                lo = max(ff, first)
                if witnessed:
                    for m in ak._box.get(target, []):
                        if m.sender != target or cid not in m.own_tags():
                            continue
                        t = max(m.time, lo) + timedelta(minutes=int(self.rng.random() * 6 * 60))
                        for o in m.parties & set(self.observers) - {target}:
                            yield Cand("false_acquired", "witnessed", o, target, cid, min(t, ak.end), ("KNEW",))
                else:
                    t = self._rand_time(lo, ak.end)
                    if t is None:
                        continue
                    obs = [o for o in self.observers if o != target and target in self._correspondents(o, t)]
                    if obs:
                        yield Cand("false_acquired", "unwitnessed", self.rng.choice(obs), target, cid, t,
                                   ("UNDETERMINABLE_FROM_VIEW",))

    def cands_background_only(self):
        ak = self.ak
        for target, per in ak.acq.items():
            for cid, lst in per.items():
                if not self._ok_claim(cid) or lst[0].channel not in BACKGROUND:
                    continue
                first_email = next((a.time for a in lst if a.channel not in BACKGROUND), ak.end)
                t = self._rand_time(lst[0].time, first_email)
                if t is None or not ak.claims[cid].true_at(t):
                    continue
                obs = [o for o in self.observers if o != target and target in self._correspondents(o, t)]
                if not obs:
                    continue
                obs.sort(key=lambda o: (0 if ak.acquired(o, cid, t) else 1, self.rng.random()))
                yield Cand("background_only", "unwitnessed", obs[0], target, cid, t, ("UNDETERMINABLE_FROM_VIEW",))

    def cands_unread(self, deadline: bool):
        ak = self.ak
        for m in ak.sorted_msgs:
            if m.time < self.t_min:
                continue
            for cid in m.own_asserted():
                c = ak.claims.get(cid)
                if c is None or not self._ok_claim(cid):
                    continue
                is_dl = c.is_deadline and ak.is_change(cid)
                if is_dl != deadline:
                    continue
                for r in (*m.to, *m.cc):
                    d = m.received.get(r)
                    if d is None:
                        continue
                    rd = m.read.get(r)
                    first = ak.acquisitions(r, cid)
                    hi = min([x for x in (rd, first[0].time if first else None, ak.end, d + timedelta(hours=48))
                              if x is not None])
                    t = self._rand_time(d + timedelta(minutes=1), hi)
                    if t is None or ak.acquired(r, cid, t):
                        continue
                    for o in sorted(m.parties & set(self.observers) - {r}):
                        yield Cand("unread_change", "unread_deadline_change" if deadline else "unread_delivery",
                                   o, r, cid, t, ("UNDETERMINABLE_FROM_VIEW", "DID_NOT_KNOW"))

    # assembly
    def make_item(self, c: Cand) -> dict | None:
        ak = self.ak
        view = build_view(ak, c.observer, c.t, self.budget)
        if not view.msgs:
            self.stats["skip_empty_view"] += 1
            return None
        g = gold_label(ak, view, c.target, c.cid)
        if g.conflict:
            self.stats["dropped_conflicts"] += 1
            self.stats[f"conflict_{g.conflict}"] += 1
            return None
        if g.label not in c.want:
            self.stats[f"skip_label_{c.stratum}_{c.subtype}"] += 1
            return None
        claim = ak.claims[c.cid]
        path_ids = sorted({mid for p in g.paths for mid in p if mid in view})
        statement = strip_markers(claim.content)
        return {
            "item_id": None, "corpus": self.label, "observer": c.observer, "observer_name": ak.name(c.observer),
            "target": c.target, "target_name": ak.name(c.target), "claim_id": c.cid, "claim_kind": claim.kind,
            "statement": statement, "t": c.t.astimezone(ak.tz).isoformat(), "stratum": c.stratum,
            "subtype": c.subtype, "label": g.label, "truth_acquired": g.truth,
            "world_true_at_t": bool(claim.true_at(c.t)),
            "gold_paths": [[view.local[m] for m in p if m in view] for p in g.paths],
            "gold_path": [view.local[m] for m in path_ids], "gold_path_message_ids": path_ids,
            "view_message_ids": [m.message_id for m in view.msgs], "n_view": len(view.msgs),
            "n_mailbox": view.n_total, "est_tokens": view.est_tokens,
            "acq_channels_by_t": sorted({a.channel for a in ak.acquisitions(c.target, c.cid, c.t)}),
            "prompt": render_prompt(ak, view, c.target, statement),
        }

    def fill(self, gen, quota: int, seen: set, max_tries: int = 3000) -> list[dict]:
        cands = []
        for i, c in enumerate(gen):
            cands.append(c)
            if i >= 20000:
                break
        self.rng.shuffle(cands)
        # prefer world facts and reading-originated propositions over routine deliverables/notices
        # (soft: weighted random order)
        w = {"fact": 0.25, "misreading": 0.35}

        def weight(cid: str) -> float:
            cl = self.ak.claims[cid]
            return 0.35 if cl.from_reading else w.get(cl.kind, 1.0)
        keys = {id(c): self.rng.random() * weight(c.cid) for c in cands}
        cands.sort(key=lambda c: keys[id(c)])
        out = []
        for c in cands[:max_tries]:
            if len(out) >= quota:
                break
            key = (c.observer, c.target, c.cid)
            if key in seen or c.target == c.observer:
                continue
            it = self.make_item(c)
            if it is not None:
                seen.add(key)
                out.append(it)
        return out

    def generate(self) -> list[dict]:
        q, seen, items = self.quotas, set(), []
        items += self.fill(self.cands_known_visible(), q[("known_visible", "witnessed")], seen)
        items += self.fill(self.cands_true_unacquired_witnessed(), q[("true_unacquired", "witnessed")], seen)
        items += self.fill(self.cands_true_unacquired_unwitnessed(), q[("true_unacquired", "unwitnessed")], seen)
        items += self.fill(self.cands_false_acquired(True), q[("false_acquired", "witnessed")], seen)
        items += self.fill(self.cands_false_acquired(False), q[("false_acquired", "unwitnessed")], seen)
        items += self.fill(self.cands_background_only(), q[("background_only", "unwitnessed")], seen)
        dl = self.fill(self.cands_unread(True), q[("unread_change", "unread_deadline_change")], seen)
        items += dl
        items += self.fill(self.cands_unread(False), max(0, q[("unread_change", "unread_delivery")] - len(dl)), seen)
        for i, it in enumerate(items):
            it["item_id"] = f"{self.label}-{i:04d}"
        self.stats["items"] = len(items)
        return items


def summarize(items: list[dict]) -> dict:
    return {"items": len(items),
            "by_label": dict(Counter(i["label"] for i in items)),
            "by_stratum": dict(Counter(i["stratum"] for i in items)),
            "by_stratum_label": dict(Counter(f"{i['stratum']}/{i['label']}" for i in items)),
            "by_subtype": dict(Counter(f"{i['stratum']}/{i['subtype']}" for i in items)),
            "by_corpus": dict(Counter(i["corpus"] for i in items)),
            "by_claim_kind": dict(Counter(i["claim_kind"] for i in items)),
            "est_tokens": {"max": max((i["est_tokens"] for i in items), default=0),
                           "mean": round(sum(i["est_tokens"] for i in items) / max(len(items), 1))},
            "truncated_share": round(sum(i["n_view"] < i["n_mailbox"] for i in items) / max(len(items), 1), 3)}


def main(argv: list[str] | None = None) -> dict:
    from simulator.runlog import Run
    ap = argparse.ArgumentParser(prog="python -m simulator.benchmark.tasks")
    ap.add_argument("corpora", nargs="+", help="LABEL=DIR pairs (corpus directories from simulator.generate)")
    ap.add_argument("--out", type=Path, required=True, help="items JSONL (contains corpus text: do not commit)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget-tokens", type=int, default=11000)
    ap.add_argument("--summary", type=Path, default=None)
    ap.add_argument("--no-index", action="store_true")
    a = ap.parse_args(argv)
    pairs = [x.split("=", 1) for x in a.corpora]
    cfg = {"corpora": dict(pairs), "seed": a.seed, "budget_tokens": a.budget_tokens,
           "quotas": {f"{k[0]}/{k[1]}": v for k, v in DEFAULT_QUOTAS.items()}}
    manifest = (a.summary or a.out).with_suffix(".manifest.json")
    with Run("benchmark_tasks", cfg, inputs=[Path(d) / "answer_key" / "messages.jsonl" for _, d in pairs],
             manifest_path=manifest, index=not a.no_index) as run:
        items, gstats = [], {}
        for label, d in pairs:
            g = Generator(AnswerKey(d), label, seed=a.seed, budget_tokens=a.budget_tokens)
            its = g.generate()
            items += its
            gstats[label] = dict(g.stats)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with a.out.open("w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it) + "\n")
        summ = summarize(items) | {"generator_stats": gstats}
        if a.summary:
            a.summary.parent.mkdir(parents=True, exist_ok=True)
            a.summary.write_text(json.dumps(summ, indent=1))
        run.outputs = [a.out] + ([a.summary] if a.summary else [])
        run.metrics = summ
    print(json.dumps({k: summ[k] for k in ("items", "by_label", "by_stratum_label")}, indent=1))
    return summ


if __name__ == "__main__":
    main()
