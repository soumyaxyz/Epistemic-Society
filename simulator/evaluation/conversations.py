"""One conversation-reconstruction rule for every corpus (Enron and generated).

A real corpus carries no reply chain, only subject lines; a generated run
carries its true chain. Measuring threads by subject on one side and by chain
on the other makes the group-scale comparison a comparison of definitions.
This module reconstructs conversations from what both sides have: the
normalized subject, the participants, the times and the Re:/Fw: status.

Rule (rows in time order, one subject key at a time):
  * a message whose subject has no Re:/Fw: prefix opens a new conversation
    (a recurring subject, "Daily report", is a new conversation each time);
  * a reply or forward joins a conversation with the same normalized subject
    that was active within `window_s`. Candidates are ranked, most recent
    first within a rank: (1) the sender is already a participant and writes to
    someone who has written in it; (2) the sender is already a participant;
    (3) a reply written to someone who has written in it (a reply to a list
    broadcast, whose members are not named on the message);
  * a reply or forward with no such conversation opens its own (its parent is
    outside the observed mail).
`validate` scores the rule against a generated run's true chains.
"""
from __future__ import annotations

from collections import Counter, defaultdict

DAY = 86400.0
WINDOW_S = 14 * DAY
OVERLAP = "ranked"  # ranked | any | sender | none


def reconstruct(rows: list[dict], *, key: str = "subj", window_s: float | None = WINDOW_S, overlap: str = OVERLAP,
                new_opens: bool = True) -> list[str]:
    """Conversation id of each row (same order as `rows`). `key` names the
    row field holding the normalized-subject key; rows of different runs never
    share a conversation."""
    order = sorted(range(len(rows)), key=lambda i: rows[i]["t"])
    open_by = defaultdict(list)  # (run, subject key) -> [[conv id, participants, last t, writers]], oldest first
    out = [""] * len(rows)
    for i in order:
        r = rows[i]
        k = (r.get("run", ""), r[key])
        people = {r["sender"], *r["to"], *r["cc"]}
        hit = None
        if not (new_opens and r["status"] == "new"):
            live = [c for c in reversed(open_by[k]) if window_s is None or r["t"] - c[2] <= window_s]
            to_writer = lambda c: any(a in c[3] for a in (*r["to"], *r["cc"]))
            tests = {"none": [lambda c: True], "sender": [lambda c: r["sender"] in c[1]],
                     "any": [lambda c: bool(people & c[1])],
                     "ranked": [lambda c: r["sender"] in c[1] and to_writer(c), lambda c: r["sender"] in c[1],
                                lambda c: r["status"] == "reply" and to_writer(c)]}[overlap]
            for test in tests:
                hit = next((c for c in live if test(c)), None)
                if hit is not None:
                    break
        if hit is None:
            hit = [f"{k[0]}:{k[1]}:{len(open_by[k])}", set(), r["t"], set()]
            open_by[k].append(hit)
        hit[1] |= people
        hit[2] = r["t"]
        hit[3].add(r["sender"])
        out[i] = hit[0]
    return out


def _pairs(labels: list) -> int:
    return sum(n * (n - 1) // 2 for n in Counter(labels).values())


def validate(rows: list[dict], pred: list[str], truth: str = "chain") -> dict:
    """Pairwise agreement of reconstructed conversations with the true chains,
    and the shares that the group-scale features depend on."""
    t = [r[truth] for r in rows]
    both = _pairs(list(zip(t, pred)))
    p, q = _pairs(pred), _pairs(t)
    prec, rec = both / max(p, 1), both / max(q, 1)

    def shape(lab):
        by = defaultdict(list)
        for r, l in zip(rows, lab):
            by[l].append(r)
        size = Counter(min(len(v), 6) for v in by.values())
        n = sum(size.values())
        packs = [v for v in by.values() if 3 <= len(v) <= 30]
        rs = sum(sum(x["status"] == "reply" for x in v) / len(v) for v in packs) / max(len(packs), 1)
        return {"conversations": n, "eq1": size[1] / n, "eq2": size[2] / n, "ge3": sum(size[s] for s in (3, 4, 5, 6)) / n,
                "ge6": size[6] / n, "packets": len(packs), "packet_reply_share": rs}
    pc, tc, jc = Counter(pred), Counter(t), Counter(zip(t, pred))
    same = sum(1 for (a, b), n in jc.items() if tc[a] == pc[b] == n)  # conversations recovered exactly
    return {"pair_precision": prec, "pair_recall": rec, "pair_f1": 2 * prec * rec / max(prec + rec, 1e-12),
            "exact_conversations": same, "true": shape(t), "reconstructed": shape(pred)}
