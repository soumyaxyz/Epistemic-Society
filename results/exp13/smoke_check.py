"""exp13 LLM smoke checks: the rule twin against the full LLM stack (same world, seed, days).

usage: smoke_check.py OUT.json rule=RUN_DIR llm=RUN_DIR

Per arm: volume and structure, writer outcomes, LLM call health, epistemic authorization (UAR, send-time audit,
rejected acts), reading (conveyance of intended claims, acquisitions beyond what the email carried), actor
availability (mail written during the sender's own duties), provenance closure (every acquisition's parents and
artifacts exist), and text pathologies (empty, overlong, internal ids or markup in the text, assistant boilerplate,
duplicates).
"""
import collections
import json
import re
import statistics as st
import sys
from pathlib import Path

BOILER = re.compile(r"as an ai|language model|i cannot assist|\[insert|\{\{|<\|im_|</?s>|```|subject:\s*$", re.I)
ECHO = re.compile(r"match this writer|typical message length|questions per message|initiates \(rather than", re.I)
HDR = re.compile(r"^\s*>?\s*(?:From|Sent|To|Cc|Subject|Date):\s.*\n\s*>?\s*(?:From|Sent|To|Cc|Subject|Date):", re.I | re.M)
TUPLE = re.compile(r"\(\s*-?\d+\.\d+\s*,\s*-?\d+\.\d+\s*\)")
IDS = re.compile(r"\b(?:F-[A-Z][A-Z0-9-]+|deliverable\.[a-z_]+\.\d+|notice\.[a-z_]+\.\d+|act\.[a-z_]+\.\d+)\b")


def jl(p: Path):
    if not p.exists():
        return []
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else None


def check(run: Path) -> dict:
    ak = run / "answer_key"
    stats = json.loads((run / "stats.json").read_text())
    msgs = [m for m in jl(ak / "messages.jsonl") if not m.get("warmup")]
    acts = jl(ak / "acts.jsonl")
    know = jl(ak / "knowledge.jsonl")
    duties = jl(ak / "duties.jsonl")
    reads = jl(ak / "reads.jsonl")
    calls = jl(ak / "llm_calls.jsonl")
    audit = jl(ak / "audit.jsonl")
    prov = json.loads((ak / "provenance.json").read_text()) if (ak / "provenance.json").exists() else {"nodes": []}
    out = {k: stats.get(k) for k in ("emails", "acts_all_channels", "reply_rate", "uar", "rejected_acts",
                                      "audit_outcomes", "sendtime_audit", "duplicates", "runtime_s", "channel_mix")}
    out["messages_after_warmup"] = len(msgs)
    out["writer"] = dict(collections.Counter(m.get("writer") for m in msgs))
    # thread sizes
    th = collections.Counter(m["thread_id"] for m in msgs)
    out["thread_max"] = max(th.values()) if th else 0
    out["threads_10plus"] = sum(v >= 10 for v in th.values())
    # LLM call health
    if calls:
        err = [c for c in calls if c.get("error") or c.get("status") not in (None, "ok", 200)]
        lat = [c.get("latency_s") or c.get("seconds") for c in calls if (c.get("latency_s") or c.get("seconds"))]
        out["llm_calls"] = {"n": len(calls), "errors": len(err), "by_role": dict(collections.Counter(
            c.get("role") or c.get("slot") or c.get("kind") for c in calls)),
            "latency_s_median": st.median(lat) if lat else None, "latency_s_p95": q(lat, .95)}
    # audit attempts: regenerations and template fallbacks
    att = collections.Counter(len(a.get("attempts", [])) for a in audit)
    fb = sum(1 for a in audit if a.get("attempts") and a["attempts"][-1].get("writer") == "template"
             and any(x.get("writer") == "llm" for x in a["attempts"]))
    out["audit_attempts_hist"] = dict(sorted(att.items()))
    out["llm_to_template_fallbacks"] = fb
    # reading: intended claims conveyed; acquisitions beyond the email's claims
    by_mid = {m["message_id"]: m for m in msgs}
    conv_n = conv_k = extra = 0
    for r in reads:
        m = by_mid.get(r["message_id"])
        if not m:
            continue
        intended = set(m.get("intended_claims") or [])
        carried = intended | set(m["meta"].get("claims") or []) | set(m["meta"].get("refs") or [])
        und = set(r.get("understood") or [])
        conv_n += len(intended)
        conv_k += len(intended & und)
        extra += len(und - carried)
    out["reading"] = {"reads": len(reads), "reader": dict(collections.Counter(r.get("reader") for r in reads)),
                      "intended_conveyed": conv_k / conv_n if conv_n else None, "intended_claims": conv_n,
                      "understood_beyond_carried": extra,
                      "inferred": sum(len(r.get("inferred") or []) for r in reads)}
    # availability: emails a person wrote while inside one of their own duties
    dut = collections.defaultdict(list)
    for d in duties:
        dut[d["agent"]].append((d["start"], d["end"], d["kind"]))
    inside = collections.Counter()
    for m in msgs:
        for s, e, k in dut.get(m["sender"], ()):
            if s < m["date"] < e:
                inside[k] += 1
                break
    out["availability"] = {"duties": len(duties), "by_kind": dict(collections.Counter(d["kind"] for d in duties)),
                           "emails_sent_inside_own_duty": dict(inside),
                           "share_inside": sum(inside.values()) / len(msgs) if msgs else None}
    # provenance closure
    act_ids = {a["act_id"] for a in acts}
    mids = {m["message_id"] for m in jl(ak / "messages.jsonl")}
    nodes = prov.get("nodes", [])
    node_ids = {n.get("id") if isinstance(n, dict) else n for n in nodes}
    miss_par = sum(1 for k in know for p in (k.get("parents") or []) if p not in act_ids and p not in node_ids)
    miss_art = sum(1 for k in know if k.get("channel") == "email" and k.get("source_artifact")
                   and k["source_artifact"] not in mids)
    miss_node = sum(1 for k in know if k.get("record_id") and node_ids and k["record_id"] not in node_ids)
    out["provenance"] = {"records": len(know), "by_mode": dict(collections.Counter(k.get("mode") for k in know)),
                         "parent_missing": miss_par, "missing_email_artifact": miss_art,
                         "record_not_in_provenance": miss_node, "provenance_nodes": len(nodes)}
    # text pathologies (human-written mail only: graymail senders excluded)
    hum = [m for m in msgs if not m["sender"].startswith("gm_")]
    words = [len(m["body"].split()) for m in hum]
    out["text"] = {"human_messages": len(hum), "words_median": st.median(words) if words else None,
                   "words_p95": q(words, .95), "words_max": max(words) if words else None,
                   "empty_body": sum(w == 0 for w in words), "empty_subject": sum(not m["subject"].strip() for m in hum),
                   "over_400_words": sum(w > 400 for w in words),
                   "boilerplate": sum(bool(BOILER.search(m["body"])) for m in hum),
                   "internal_ids": sum(bool(IDS.search(m["body"] + m["subject"])) for m in hum),
                   "non_ascii_share": (sum(sum(ord(c) > 127 for c in m["body"]) for m in hum)
                                       / max(1, sum(len(m["body"]) for m in hum)))}
    llm_hum = [m for m in hum if m.get("writer") == "llm"]
    # writer-backend defects found in the smoke run (per LLM-written email): the prompt's style card echoed into
    # the text, invented mail headers or quoted history the thread does not have, a one-word sign-off naming
    # someone other than the sender, and stray numeric tuples
    names = {}
    ag = json.loads((ak / "agents.json").read_text()) if (ak / "agents.json").exists() else []
    for a in (ag if isinstance(ag, list) else ag.values()):
        if isinstance(a, dict) and a.get("id"):
            names[a["id"]] = a.get("name") or a["id"].replace("_", " ")

    def wrong_sig(m) -> bool:
        first = (names.get(m["sender"]) or m["sender"].replace("_", " ")).split()[0].lower()
        lines = [x.strip() for x in m["body"].split("-----")[0].strip().splitlines() if x.strip()]
        sig = lines[-1].strip("-. ") if lines else ""
        return bool(re.fullmatch(r"[A-Z][a-z]+", sig)) and sig.lower() != first and \
            sig.lower() not in ("thanks", "regards", "best", "cheers", "thank", "thx")
    n = max(1, len(llm_hum))
    out["writer_defects"] = {
        "llm_messages": len(llm_hum),
        "prompt_echo": sum(bool(ECHO.search(m["body"])) for m in llm_hum) / n,
        "invented_headers": sum(bool(HDR.search(m["body"])) and not m.get("in_reply_to") and not m["meta"].get("forward")
                                for m in llm_hum) / n,
        "wrong_signoff_name": sum(wrong_sig(m) for m in llm_hum) / n,
        "numeric_tuple": sum(bool(TUPLE.search(m["body"])) for m in llm_hum) / n}
    out["examples"] = [{"from": m["sender"], "to": m["to"], "speech_act": m["meta"].get("speech_act"),
                        "subject": m["subject"], "body": m["body"][:600]} for m in llm_hum[:: max(1, len(llm_hum) // 8)][:8]]
    out["flagged_examples"] = [{"subject": m["subject"], "body": m["body"][:400]} for m in hum
                               if BOILER.search(m["body"]) or IDS.search(m["body"] + m["subject"])][:6]
    return out


if __name__ == "__main__":
    res = {}
    for spec in sys.argv[2:]:
        k, p = spec.split("=", 1)
        res[k] = check(Path(p))
    Path(sys.argv[1]).write_text(json.dumps(res, indent=1, default=str))
    for k, v in res.items():
        print("##", k)
        print(json.dumps({x: y for x, y in v.items() if x not in ("examples", "flagged_examples")}, default=str))
