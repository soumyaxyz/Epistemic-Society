"""exp11 behavioral measures per arm and world (fixed before the runs; see README.md).
usage: exp11_measure.py OUT.json LABEL=GLOB [LABEL=GLOB ...]
Per run, then mean and 2.5/97.5 percentiles over runs:
  channel     off-channel share of tracked people's acts (email or direct), overall and by intent
  forwarding  forward acts per 100 human acts; share of forwards whose original was written
  replies     reply share of tracked people's sent email
  tasks       questions and requests: share done / handed off / unanswered; median hours to done
  fit         acts whose channel could not carry them (stats.json channel_fit), per 1000 human acts
  uar         unsupported assertions (must be 0)
"""
import glob
import json
import os
import sys
from collections import Counter

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from simulator.scenario.schema import all_agent_entries  # noqa: E402

INTENTS = ("answer", "deliver", "task_done", "fyi", "status_update", "social", "reply", "forward", "question",
           "routine_request", "handoff", "follow_up")


def one(d: str) -> dict:
    spec = yaml.load(open(os.path.join(d, "scenario.frozen.yaml")), Loader=yaml.CSafeLoader)
    hum, tr = set(), set()
    for a, g in all_agent_entries(spec):
        if (g or {}).get("kind") in ("automated", "list") or a.get("kind") in ("automated", "list"):
            continue
        hum.add(a["id"])
        if a.get("tracked"):
            tr.add(a["id"])
    acts = [json.loads(l) for l in open(os.path.join(d, "answer_key/acts.jsonl"))]
    by_id = {a["act_id"]: a for a in acts}
    h = [a for a in acts if a["sender"] in hum]
    t = [a for a in h if a["sender"] in tr and a["channel"] in ("email", "direct")]
    out = {"direct_share": float(np.mean([a["channel"] == "direct" for a in t])) if t else float("nan")}
    for i in INTENTS:
        x = [a for a in t if a.get("intent") == i]
        out[f"direct_share:{i}"] = float(np.mean([a["channel"] == "direct" for a in x])) if x else float("nan")
    fw = [a for a in h if a.get("intent") == "forward"]
    out["forwards_per_100_acts"] = 100.0 * len(fw) / max(len(h), 1)
    out["forward_of_written_share"] = float(np.mean([by_id.get(a["forward_of"], {}).get("channel") in ("email", "chat")
                                                      for a in fw])) if fw else float("nan")
    sent = [a for a in t if a["channel"] == "email"]
    out["reply_share_tracked_email"] = float(np.mean([bool(a.get("in_reply_to")) for a in sent])) if sent \
        else float("nan")
    oc, hrs = Counter(), []
    for l in open(os.path.join(d, "answer_key/commitments.jsonl")):
        c = json.loads(l)
        if c.get("kind") not in ("question", "request"):
            continue
        o = c.get("outcome") or "open"
        oc[o] += 1
        if o == "done" and c.get("resolved_at") is not None:
            hrs.append((c["resolved_at"] - c["established_at"]) / 60.0)  # engine clock in minutes
    n = sum(oc.values())
    for o in ("done", "handed_off", "unanswered", "open"):
        out[f"task_{o}_share"] = oc[o] / n if n else float("nan")
    out["task_hours_to_done_median"] = float(np.median(hrs)) if hrs else float("nan")
    st = json.load(open(os.path.join(d, "stats.json")))
    fit = st.get("channel_fit") or {}
    out["fit_excluded_per_1000_acts"] = 1000.0 * sum(fit.values()) / max(len(h), 1)
    out["uar_unsupported"] = (st.get("uar") or {}).get("unsupported")
    return out


def main() -> None:
    res = {}
    for spec in sys.argv[2:]:
        label, pat = spec.split("=", 1)
        runs = sorted(x for x in glob.glob(pat) if os.path.exists(os.path.join(x, "stats.json")))
        rows = [one(r) for r in runs]
        keys = rows[0].keys() if rows else []
        res[label] = {"n_runs": len(rows)}
        for k in keys:
            v = np.array([r[k] for r in rows if r[k] is not None], float)
            v = v[~np.isnan(v)]
            res[label][k] = ({"mean": round(float(v.mean()), 4), "p2.5": round(float(np.percentile(v, 2.5)), 4),
                              "p97.5": round(float(np.percentile(v, 97.5)), 4)} if len(v) else None)
        print(label, len(rows), "runs", flush=True)
    open(sys.argv[1], "w").write(json.dumps(res, indent=1))
    print("wrote", sys.argv[1])


if __name__ == "__main__":
    main()
