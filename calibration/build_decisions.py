"""Decision-label dataset from Enron (decision-model branch, offline stage).

One instance per (message m, recipient B): did B reply to m's sender within
7 days, and how fast? These are the respond and delay factors of the policy
(pi_respond, pi_delay), with labels read off the real corpus rather than
assumed. Every decision model (statistical baseline, LLM in character,
System-1 models such as Laya) predicts the same instances, so their
calibration can be compared directly.

Label rule. Enron has no In-Reply-To headers, so replies are matched on the
processed thread_id: m' replies to m if m' is in m's thread, m'.sender == B,
m.sender is among m'.recipients, and m.t < m'.t <= m.t + 7 days. Only
recipients who are custodians with an archetype (present in enron_roles.json)
are labeled, because only their sent mail is observable; otherwise "no reply"
would mean "unobserved". Timestamps outside 1998-2002 are dropped.

Split. An instance takes the partition of its message m (partition_manifest):
G-train fits/fine-tunes decision models, G-dev evaluates them. Features use m
and pre-m history only; the reply itself only supplies the label.

Run: python -m calibration.build_decisions
"""

from __future__ import annotations

import ast
import json
import random
from bisect import bisect_right
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from calibration.deidentify import deidentify, infer_speech_act, infer_status, infer_urgency

WINDOW_H = 24 * 7
MAX_RECIPIENTS = 20
OUT = Path("calibration/decisions")
CAP = {"G-train": 40000, "G-dev": 6000}


def parse_ts(s: str):
    try:
        t = datetime.fromisoformat(s)
    except Exception:  # noqa: BLE001
        return None
    return t if 1998 <= t.year <= 2002 else None


def recips(v) -> list[str]:
    if isinstance(v, list):
        return v
    try:
        return list(ast.literal_eval(v))
    except Exception:  # noqa: BLE001
        return []


def main() -> None:
    rng = random.Random(0)
    roles = json.loads(Path("calibration/processed/enron_roles.json").read_text())
    split_of = {}
    with open("calibration/processed/partition_manifest.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["source_corpus"] == "enron":
                split_of[d["message_id"]] = d["split"]

    msgs = []
    with open("calibration/processed/enron_messages.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            t = parse_ts(d["timestamp"])
            if t is None:
                continue
            msgs.append({"id": d["message_id"], "s": d["sender"], "r": recips(d["recipients"]), "t": t,
                         "subj": d["subject"] or "", "body": d["body"] or "", "th": d["thread_id"]})
    msgs.sort(key=lambda m: m["t"])
    print(f"{len(msgs)} timestamped messages")

    by_thread = defaultdict(list)
    for m in msgs:
        by_thread[m["th"]].append(m)
    # pair history: how often a has written to b before time t (for the statistical baseline)
    pair_times = defaultdict(list)
    for m in msgs:
        for b in m["r"]:
            pair_times[(m["s"], b)].append(m["t"])

    def prior(a, b, t):
        return bisect_right(pair_times.get((a, b), []), t) - (1 if t in pair_times.get((a, b), []) else 0)

    inst = defaultdict(list)
    for m in msgs:
        sp = split_of.get(m["id"])
        if sp not in CAP or not (1 <= len(m["r"]) <= MAX_RECIPIENTS) or len(m["body"].split()) < 3:
            continue
        later = [x for x in by_thread[m["th"]] if x["t"] > m["t"]]
        for b in m["r"]:
            if b == m["s"] or b not in roles:
                continue
            lat = None
            for x in later:
                h = (x["t"] - m["t"]).total_seconds() / 3600
                if h > WINDOW_H:
                    break
                if x["s"] == b and m["s"] in x["r"]:
                    lat = h
                    break
            inst[sp].append((m, b, lat))

    OUT.mkdir(parents=True, exist_ok=True)
    for sp, rows in inst.items():
        rng.shuffle(rows)
        rows = rows[: CAP[sp]]
        n_rep = 0
        with (OUT / f"{sp}.jsonl").open("w", encoding="utf-8") as f:
            for m, b, lat in rows:
                text, slots = deidentify(m["body"])
                ra, rb = roles.get(m["s"], {}), roles[b]
                n_rep += lat is not None
                f.write(json.dumps({
                    "message_id": m["id"], "recipient": b, "sender": m["s"],
                    "sender_archetype": ra.get("archetype_id", "external"),
                    "recipient_archetype": rb["archetype_id"],
                    "n_recipients": len(m["r"]), "hour": m["t"].hour, "weekday": m["t"].weekday(),
                    "status": infer_status(m["subj"]), "act": infer_speech_act(m["body"]),
                    "urgency": infer_urgency(m["body"]), "subject": deidentify(m["subj"])[0][:200],
                    "body": text[:1500], "n_words": len(m["body"].split()),
                    "prior_a_to_b": prior(m["s"], b, m["t"]), "prior_b_to_a": prior(b, m["s"], m["t"]),
                    "replied": lat is not None, "latency_h": None if lat is None else round(lat, 3),
                }) + "\n")
        print(f"{sp}: {len(rows)} instances, reply rate {n_rep/len(rows):.3f}")


if __name__ == "__main__":
    main()
