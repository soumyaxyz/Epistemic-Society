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

from collections import defaultdict


def message_claims(sim, msg, _seen=None) -> set[str]:
    """Claims a message's text names: the harness record of its own claims and refs (D1) plus,
    recursively, those of the message it quotes (a reply or forward carries the quoted text)."""
    seen = _seen if _seen is not None else set()
    if msg.message_id in seen:
        return set()
    seen.add(msg.message_id)
    meta = msg.meta or {}
    out = set(meta.get("claims") or ()) | set(meta.get("refs") or ())
    act = sim.acts.get(msg.act_id)
    if act is not None:
        for src in (act.in_reply_to, act.forward_of):
            q = sim._message_of(src)
            if q is not None:
                out |= message_claims(sim, q, seen)
    return out


def mailbox_evidence(sim, agent_id: str, until: float | None = None) -> dict[str, list[str]]:
    ev: dict[str, list[str]] = defaultdict(list)
    box = sim.mailboxes.get(agent_id)
    if box is None:
        return ev
    for e in box.entries:
        if until is not None and e.delivered_at > until:
            continue
        msg = sim.messages[e.message_id]
        found = message_claims(sim, msg)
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
