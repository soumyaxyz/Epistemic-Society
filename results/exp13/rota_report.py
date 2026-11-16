"""Rota, coverage and handoff epistemics of one run, from its answer key (the paper's Gulfstar s1000 figures).

usage: rota_report.py RUN_DIR OUT.json

Counts: rota shifts; absences and their single resolution (covered / short-staffed by reason / unresolved);
handoff acts (channel "handoff") and the acquisition records they create; every record checked against the act's
recipients, claims and the provenance graph; handoff acts in the released mail corpus; UAR from stats.json.
"""
import collections
import json
import sys
from pathlib import Path

run, out = Path(sys.argv[1]), Path(sys.argv[2])
ak = run / "answer_key"
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]  # noqa: E731
proc = jl(ak / "processes.jsonl")
rota = [r for r in proc if r.get("step", "").startswith("rota_")]
steps = collections.Counter(r["step"] for r in rota)
shifts = sum(r.get("shifts", 0) for r in rota if r["step"] == "rota_install")

absent = {(r["process"], r["agent"], r["start"]) for r in rota if r["step"] == "rota_absence"}
res = collections.defaultdict(list)
for r in rota:
    if r["step"] == "rota_covered":
        res[(r["process"], r["absent"], r["start"])].append("covered")
    elif r["step"] == "rota_short":
        res[(r["process"], r["absent"], r["start"])].append("short:" + r.get("reason", "?"))
outcome = collections.Counter()
multi = 0
for a in absent:
    o = res.get(a, [])
    multi += len(o) > 1
    outcome[o[0] if len(o) == 1 else ("unresolved" if not o else "multiple")] += 1

acts = {a["act_id"]: a for a in jl(ak / "acts.jsonl")}
hand = {k: a for k, a in acts.items() if a.get("channel") == "handoff"}
recs = [k for k in jl(ak / "knowledge.jsonl") if k.get("channel") == "handoff"]
pairs = {(r, c) for a in hand.values() for r in (*a["to"], *a.get("cc", [])) for c in a.get("claims", [])}
got = {(k["agent_id"], k["fact_id"]) for k in recs}
bad_recipient = sum(1 for k in recs if k["agent_id"] not in {*hand[k["source_artifact"]]["to"],
                                                              *hand[k["source_artifact"]].get("cc", [])})
prov = json.loads((ak / "provenance.json").read_text())
nodes = {n.get("id") if isinstance(n, dict) else n for n in prov["nodes"]}
mail_acts = {m.get("act_id") for m in jl(ak / "messages.jsonl")}
stats = json.loads((run / "stats.json").read_text())
manifest = json.loads((run / "manifest.json").read_text()) if (run / "manifest.json").exists() else {}
rep = {
    "run": str(run), "code": manifest.get("code"), "command": manifest.get("command"),
    "rota_steps": dict(steps), "shifts": shifts,
    "absences": len(absent), "absence_outcomes": dict(outcome), "absences_with_more_than_one_outcome": multi,
    "handoff_events": steps.get("rota_handoff", 0), "handoff_acts": len(hand),
    "handoff_receiver_claim_pairs": len(pairs), "handoff_acquisition_records": len(recs),
    "pairs_without_record": len(pairs - got), "records_for_non_recipients": bad_recipient,
    "record_modes": dict(collections.Counter(k["mode"] for k in recs)),
    "records_source_is_sender": sum(1 for k in recs if k["source_agent"] == hand[k["source_artifact"]]["sender"]),
    "records_in_provenance": sum(1 for k in recs if k["record_id"] in nodes),
    "handoff_acts_in_mail_corpus": len(set(hand) & mail_acts),
    "uar": stats.get("uar"),
}
out.write_text(json.dumps(rep, indent=1))
print(json.dumps(rep, indent=1))
