"""Load a generated corpus's answer key into the queries the benchmark needs.

All times are timezone-aware datetimes. The answer key stores message and
knowledge times both as simulation minutes and as ISO strings; reception
times (delivery, read) only as minutes, so the loader recovers the calendar
origin from the messages and converts.
"""

from __future__ import annotations

import json
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import yaml

from simulator.channels.email import unquoted
from simulator.slots.extractor import ASSERT_MARK, MENTION_MARK


@dataclass
class Msg:
    message_id: str
    sender: str
    to: list[str]
    cc: list[str]
    subject: str
    body: str  # raw text with claim tags (answer key)
    time: datetime
    in_reply_to: str | None
    forward_of: str | None  # message id of the forwarded message
    speech_act: str | None
    topics: list[str]
    intended: list[str]
    warmup: bool
    received: dict[str, datetime | None] = field(default_factory=dict)
    read: dict[str, datetime | None] = field(default_factory=dict)
    refs: list[str] = field(default_factory=list)

    @property
    def parties(self) -> set[str]:
        return {self.sender, *self.to, *self.cc}

    def own_tags(self) -> set[str]:
        """Claims the message's own text names: the harness record (intended claims and refs, D1).
        Corpora written before D1 carry inline tags instead; those are read from the text."""
        tagged = set(ASSERT_MARK.findall(unquoted(self.body))) | set(MENTION_MARK.findall(unquoted(self.body)))
        return set(self.intended) | set(self.refs) | tagged

    def own_asserted(self) -> set[str]:
        return set(self.intended) | set(ASSERT_MARK.findall(unquoted(self.body)))


@dataclass
class Claim:
    claim_id: str
    content: str
    kind: str
    topics: list[str]
    predicate: str
    effect: dict | None
    versions: list[tuple[datetime, datetime | None, bool]]
    # originated in an agent's reading or hearing (provenance: the origin event is a read/receive
    # event), not a world fact; pre-D1 corpora mark it with kind "misreading"
    from_reading: bool = False

    @property
    def t_from(self) -> datetime:
        return self.versions[0][0]

    def true_at(self, t: datetime) -> bool | None:
        """World truth at t; None if the claim did not exist yet."""
        val = None
        for a, b, v in self.versions:
            if a <= t and (b is None or t < b):
                val = v
        return val

    @property
    def is_deadline(self) -> bool:
        return bool(self.effect and "deadline" in self.effect)


@dataclass
class Acq:
    time: datetime
    channel: str
    mode: str
    artifact: str | None
    source_agent: str | None


def _dt(s: str) -> datetime:
    return datetime.fromisoformat(s)


def _title(agent_id: str) -> str:
    return " ".join(w.capitalize() for w in agent_id.split("_"))


class AnswerKey:
    def __init__(self, corpus_dir: str | Path) -> None:
        self.dir = Path(corpus_dir)
        ak = self.dir / "answer_key"
        rows = [json.loads(l) for l in (ak / "messages.jsonl").open(encoding="utf-8")]
        r0 = rows[0]
        self.origin = _dt(r0["time"]) - timedelta(minutes=r0["date"])
        self.tz = _dt(r0["time"]).tzinfo
        self.messages: dict[str, Msg] = {}
        for r in rows:
            meta = r.get("meta") or {}
            self.messages[r["message_id"]] = Msg(
                r["message_id"], r["sender"], list(r["to"]), list(r["cc"]), r["subject"], r["body"],
                _dt(r["time"]), r.get("in_reply_to"), None, meta.get("speech_act"), list(meta.get("topics") or []),
                list(r.get("intended_claims") or []), bool(r.get("warmup")), refs=list(r.get("refs") or []))
        act_msg = {}
        acts = [json.loads(l) for l in (ak / "acts.jsonl").open(encoding="utf-8")]
        for a in acts:
            if a.get("message_id"):
                act_msg[a["act_id"]] = a["message_id"]
        for a in acts:
            m = self.messages.get(a.get("message_id") or "")
            if m is None:
                continue
            if a.get("forward_of"):
                m.forward_of = act_msg.get(a["forward_of"])
            for r, rec in (a.get("receptions") or {}).items():
                m.received[r] = self.mins(rec.get("t_received"))
                m.read[r] = self.mins(rec.get("t_read"))
        self.sorted_msgs = sorted(self.messages.values(), key=lambda m: (m.time, m.message_id))
        world = json.loads((ak / "world.json").read_text())
        self.claims: dict[str, Claim] = {}
        for cid, c in world.items():
            vers = [(_dt(v["t_from"]), _dt(v["t_to"]) if v["t_to"] else None, bool(v["value"][1]))
                    for v in c["versions"]]
            origin = str((c["versions"][0] if c["versions"] else {}).get("origin_event") or "")
            self.claims[cid] = Claim(cid, c["content"], c["kind"], list(c["topics"]), c.get("predicate") or cid,
                                     c.get("effect"), vers,
                                     from_reading=c["kind"] == "misreading" or origin.startswith(("read.", "rx.")))
        self.acq: dict[str, dict[str, list[Acq]]] = defaultdict(lambda: defaultdict(list))
        for l in (ak / "knowledge.jsonl").open(encoding="utf-8"):
            r = json.loads(l)
            self.acq[r["agent_id"]][r["fact_id"]].append(
                Acq(_dt(r["time"]), r.get("channel") or "direct", r.get("mode") or "", r.get("source_artifact"),
                    r.get("source_agent")))
        for per in self.acq.values():
            for lst in per.values():
                lst.sort(key=lambda a: a.time)
        # versions of a predicate (world changes such as a moved deadline); propositions that originated
        # in a reading borrow their source claim's predicate but are not world versions, so they are left out
        self.by_pred: dict[str, list[str]] = defaultdict(list)
        for cid, c in self.claims.items():
            if not c.from_reading:
                self.by_pred[c.predicate].append(cid)
        self.names = self._names()
        self.stats = json.loads((self.dir / "stats.json").read_text()) if (self.dir / "stats.json").exists() else {}
        self.tracked = list(self.stats.get("tracked") or sorted(
            p.name for p in (self.dir / "mailboxes").iterdir() if p.is_dir()))
        times = [m.time for m in self.sorted_msgs if not m.warmup]
        self.start, self.end = (min(times), max(times)) if times else (self.origin, self.origin)
        self._box: dict[str, list[Msg]] = defaultdict(list)
        for m in self.sorted_msgs:
            for p in m.parties:
                self._box[p].append(m)
        self._box_times = {a: [m.time for m in ms] for a, ms in self._box.items()}

    def mins(self, x) -> datetime | None:
        return None if x is None else self.origin + timedelta(minutes=float(x))

    def _names(self) -> dict[str, str]:
        names: dict[str, str] = {}
        p = self.dir / "scenario.frozen.yaml"
        if p.exists():
            spec = yaml.safe_load(p.read_text())

            def walk(x):
                if isinstance(x, dict):
                    if isinstance(x.get("id"), str) and isinstance(x.get("name"), str):
                        names.setdefault(x["id"], x["name"])
                    for v in x.values():
                        walk(v)
                elif isinstance(x, list):
                    for v in x:
                        walk(v)
            walk(spec)
        return names

    def name(self, agent_id: str) -> str:
        return self.names.get(agent_id) or _title(agent_id)

    # ---- queries -------------------------------------------------------------------------------------------
    def acquired(self, agent: str, cid: str, t: datetime) -> bool:
        return any(a.time <= t for a in self.acq.get(agent, {}).get(cid, ()))

    def acquisitions(self, agent: str, cid: str, t: datetime | None = None) -> list[Acq]:
        lst = self.acq.get(agent, {}).get(cid, [])
        return [a for a in lst if t is None or a.time <= t]

    def mailbox(self, agent: str, t: datetime) -> list[Msg]:
        """Inbox plus sent of `agent` up to t (sent: written by t; inbox: delivered by t), warm-up included."""
        ms = self._box.get(agent, [])
        hi = bisect_right(self._box_times.get(agent, []), t)
        out = []
        for m in ms[:hi]:
            if m.sender == agent:
                out.append(m)
            else:
                rcv = m.received.get(agent) or m.time
                if rcv <= t:
                    out.append(m)
        return out

    def superseded_by(self, cid: str) -> list[str]:
        """Later versions of the same predicate (e.g. a moved deadline)."""
        c = self.claims[cid]
        if c.from_reading:
            return []
        return [x for x in self.by_pred.get(c.predicate, []) if x != cid and self.claims[x].t_from > c.t_from]

    def is_change(self, cid: str) -> bool:
        """A claim that replaced an earlier version of its predicate."""
        c = self.claims[cid]
        if c.from_reading:
            return False
        return any(self.claims[x].t_from < c.t_from for x in self.by_pred.get(c.predicate, []) if x != cid)
