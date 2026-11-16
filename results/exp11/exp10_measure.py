"""Observable behavior per condition (intervention and fidelity runs): family and tracked-physician metrics."""
import collections
import glob
import json
import os
import sys
from datetime import datetime

import numpy as np
import yaml

from simulator.scenario.schema import all_agent_entries


def one(d: str) -> dict:
    spec = yaml.safe_load(open(os.path.join(d, "scenario.frozen.yaml")))
    fam, tracked = set(), set()
    for a, g in all_agent_entries(spec):
        soc = a.get("society") or {}
        if soc.get("relation") is not None:
            fam.add(a["id"])
        if a.get("tracked"):
            tracked.add(a["id"])
    days = float((spec.get("setting") or {}).get("days", 40))
    acts = [json.loads(l) for l in open(os.path.join(d, "answer_key/acts.jsonl"))]
    by_id = {a["act_id"]: a for a in acts}
    msgs = {}
    for l in open(os.path.join(d, "answer_key/messages.jsonl")):
        m = json.loads(l)
        if not m.get("warmup"):
            msgs[m["act_id"]] = m
    out = {}
    fs = [a for a in acts if a["sender"] in fam and a["channel"] in ("email", "direct") and a["act_id"] in msgs
          or (a["sender"] in fam and a["channel"] == "direct")]
    fe = [msgs[a["act_id"]] for a in fs if a["channel"] == "email" and a["act_id"] in msgs]
    nd = sum(1 for a in fs if a["channel"] == "direct")
    out["fam_email_per_person_day"] = len(fe) / max(len(fam), 1) / days
    out["fam_direct_share"] = nd / max(nd + len(fe), 1)
    tm = [datetime.fromisoformat(m["time"]) for m in fe]
    out["fam_weekend_share"] = float(np.mean([t.weekday() >= 5 for t in tm])) if tm else float("nan")
    out["fam_offhours_share"] = float(np.mean([t.weekday() < 5 and not (8 <= t.hour < 18) for t in tm])) \
        if tm else float("nan")
    # family answers to mail from tracked people (any channel)
    to_fam = [a for a in acts if a["sender"] in tracked and set(a["to"]) & fam and a["channel"] == "email"]
    ans = {a["in_reply_to"] for a in acts if a["sender"] in fam and a.get("in_reply_to")}
    out["fam_reply_rate"] = float(np.mean([a["act_id"] in ans for a in to_fam])) if to_fam else float("nan")
    # tracked physicians
    ts = [a for a in acts if a["sender"] in tracked and a["channel"] in ("email", "direct")]
    out["trk_direct_share"] = float(np.mean([a["channel"] == "direct" for a in ts])) if ts else float("nan")
    rows = [m for m in msgs.values() if m.get("tracked_mailbox")]
    recv = [m for m in rows if m["sender"] not in tracked]
    out["trk_graymail_share_received"] = float(np.mean([m["sender"].startswith("gm_") for m in recv])) \
        if recv else float("nan")
    out["trk_reply_share"] = float(np.mean([bool(m.get("in_reply_to")) for m in rows if m["sender"] in tracked])) \
        if rows else float("nan")
    out["trk_emails_per_box_day"] = len(rows) / max(len(tracked), 1) / days
    out["handoffs"] = sum(1 for a in acts if a.get("intent") == "handoff")
    out["event_mail"] = sum(1 for a in acts if a.get("intent") == "event_mail")
    ib = json.load(open(os.path.join(d, "stats.json"))).get("inbox") or {}
    g, h = ib.get("graymail") or {}, ib.get("human") or {}

    def share(c, k):
        return c.get(k, 0) / c["delivered"] if c.get("delivered") else float("nan")
    out["gm_filed_other"] = share(g, "filed_other")
    out["hum_filed_other"] = share(h, "filed_other")
    out["gm_read"] = share(g, "read")
    out["hum_read"] = share(h, "read")
    return out


def summarize(pattern: str) -> dict:
    runs = sorted(glob.glob(os.path.expanduser(pattern)))
    vals = collections.defaultdict(list)
    for d in runs:
        if os.path.exists(os.path.join(d, "stats.json")):
            for k, v in one(d).items():
                vals[k].append(v)
    return {"n": len(runs), **{k: (float(np.nanmean(v)), float(np.nanstd(v))) for k, v in vals.items()}}


if __name__ == "__main__":
    res = {name: summarize(pat) for name, pat in (a.split("=", 1) for a in sys.argv[2:])}
    json.dump(res, open(sys.argv[1], "w"), indent=1)
    keys = [k for k in next(iter(res.values())) if k != "n"]
    print("condition".ljust(16) + "".join(k[:14].rjust(15) for k in keys))
    for name, r in res.items():
        print(name.ljust(16) + "".join(f"{r[k][0]:15.3f}" for k in keys))
