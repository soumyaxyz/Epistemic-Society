"""Keeping mail (behavior mailbox_keeping): what a mailbox still holds when it is collected.

A corpus of real mail is what survived in its owners' mailboxes. Each received message ends up in one of three
places once its owner has dealt with it: filed in a folder, left in the inbox, or deleted (Dabbish, Kraut,
Fussell & Kiesler 2005, CHI, 581 messages from 121 people) [E2]:

                                   delete   file   leave in inbox
    answered by the owner           0.15    0.29   0.56        (Figure 2, "immediate reply")
    read, needing no reply          0.30    0.28   0.42        (Figure 2, "no reply")
    never read                      0       0      1           (it was never dealt with)

The organization's retention policy then decides what stays. Before the 2002 Sarbanes-Oxley record rules and the
2006 e-discovery amendments, most corporate document-retention policies purged email on a thirty-day cycle
unless it had been saved (UC Davis Business Law Journal 5(2), "Document Destruction after Enron") [E2 for the
norm, E3 for a given company]: from `PURGE_UNTIL` on, an organization keeps unfiled mail. A deleted message
sits in Deleted Items until that folder is emptied, after `DELETED_DAYS` [E3: the same thirty-day cycle; Exchange
retention defaults].

  at collection   filed: kept. left in the inbox: kept unless the purge cycle has passed since it was dealt with.
                  deleted: kept only while it can still sit in Deleted Items.
  collection      the scenario's `setting.collection_lag_days` after the run ends (default 0): the Enron mailboxes
                  were copied during two weeks of May 2002.
  sent mail       stays in the sent folder.

Nothing here changes what anyone knows or does during the run (a person who deleted a message has still read it).
Every draw is a hash of (run seed, person, message), so the simulation's own random streams are untouched and the
outcome does not depend on the order of events.
"""
from __future__ import annotations

import hashlib

DAY = 1440.0
DISPOSITION = {"answered": (("delete", 0.15), ("file", 0.29), ("leave", 0.56)),
               "read": (("delete", 0.30), ("file", 0.28), ("leave", 0.42)),
               "unread": (("leave", 1.0),)}
PURGE_DAYS = 30.0
PURGE_UNTIL = 2002  # organizations in eras before this year purge unfiled mail on PURGE_DAYS
DELETED_DAYS = 30.0


def _u(*key) -> float:
    return int(hashlib.sha1(":".join(map(str, key)).encode()).hexdigest()[:12], 16) / 16 ** 12


def disposition(seed, agent_id: str, message_id: str, cls: str) -> str:
    u, acc = _u(seed, "keep", agent_id, message_id), 0.0
    for name, p in DISPOSITION[cls]:
        acc += p
        if u < acc:
            return name
    return DISPOSITION[cls][-1][0]


def purge_days(sim) -> float | None:
    return PURGE_DAYS if int(getattr(sim, "era_year", 2001) or 2001) < PURGE_UNTIL else None


def survives(where: str, dealt_at: float, collect: float, purge: float | None) -> bool:
    age = collect - dealt_at
    if where == "file":
        return True
    if where == "leave":
        return purge is None or age <= purge * DAY
    return age <= DELETED_DAYS * DAY


def kept(sim, tracked, *, seed, start: float, end: float, lag_days: float = 0.0) -> dict[str, list[str]]:
    """message id -> tracked agents whose mailbox still holds it at collection (sent mail always)."""
    collect = end + lag_days * DAY
    answered = {}
    for a in sim.acts.values():
        ref = a.in_reply_to or getattr(a, "forward_of", None)
        if ref is not None:
            answered.setdefault((ref, a.sender), a.t)
    act_of = {m.message_id: m.act_id for m in sim.messages.values()}
    purge = purge_days(sim)
    out: dict[str, list[str]] = {}
    for agent in tracked:
        box = sim.mailboxes.get(agent)
        if box is None:
            continue
        for e in box.entries:
            keep = True
            if e.folder != "sent":
                t_ans = answered.get((act_of.get(e.message_id), agent))
                cls = "answered" if t_ans is not None else ("read" if e.read_at is not None else "unread")
                dealt = t_ans if t_ans is not None else (e.read_at if e.read_at is not None else e.delivered_at)
                keep = survives(disposition(seed, agent, e.message_id, cls), dealt, collect, purge)
            if keep and agent not in out.setdefault(e.message_id, []):
                out[e.message_id].append(agent)
    return out
