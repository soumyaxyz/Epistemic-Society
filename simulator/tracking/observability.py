"""Observability labels: is a known fact visible in the agent's own mailbox?

docs/architecture.md Part 0: for each fact a tracked agent knows, the answer
key records whether evidence for it appears in that agent's email slice, or
whether it arrived only through background channels. Paper 2 must not be
scored on recovering knowledge that never touched the mailbox.

Labels per (agent, claim in H_i(T)):
  mailbox          the claim is named (asserted, mentioned or quoted) in at
                   least one message in the agent's inbox or sent folder
  self_only        the agent originated it and it never appeared in its mail
  background_only  it arrived only through calls, meetings, chat, news,
                   records or direct perception
"""

from __future__ import annotations

import re
from collections import defaultdict

TAG = re.compile(r"\[[#?]([A-Za-z0-9_.:~\-]+)\]")


def mailbox_evidence(sim, agent_id: str, until: float | None = None) -> dict[str, list[str]]:
    ev: dict[str, list[str]] = defaultdict(list)
    box = sim.mailboxes.get(agent_id)
    if box is None:
        return ev
    for e in box.entries:
        if until is not None and e.delivered_at > until:
            continue
        msg = sim.messages[e.message_id]
        found = set(TAG.findall(msg.body))
        found |= sim.extractor.extract(msg.body).asserted  # codenames, if any
        for c in found:
            ev[c].append(e.message_id)
    return ev


def observability(sim, agent_id: str, at_time: float | None = None) -> dict[str, dict]:
    t = sim.env.now if at_time is None else at_time
    ev = mailbox_evidence(sim, agent_id, t)
    out = {}
    for cid in sorted(sim.ledger.H(agent_id, t)):
        recs = sim.ledger.history(agent_id, cid)
        channels = sorted({r.channel or "direct" for r in recs})
        if ev.get(cid):
            label = "mailbox"
        elif channels == ["self"]:
            label = "self_only"
        else:
            label = "background_only"
        out[cid] = {"label": label, "channels": channels, "modes": sorted({r.mode for r in recs}),
                    "messages": sorted(set(ev.get(cid, [])))[:20]}
    return out


def observability_summary(sim, agents) -> dict:
    s = {}
    for a in agents:
        labels = observability(sim, a)
        counts: dict[str, int] = defaultdict(int)
        for v in labels.values():
            counts[v["label"]] += 1
        s[a] = dict(counts)
    return s
