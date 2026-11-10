"""Evaluation of a live-LLM corpus (LLM writer and LLM reader slots).

Three evidence layers for one generated corpus:
  1. certified gate: surface-audit outcomes per email act (passed on the
     first render / regenerated / certified template fallback / dropped) and
     the structured unsupported-assertion rate (0 by construction);
  2. natural language: every committed LLM-written email is judged by the
     closed-world judge (simulator/evaluation/closed_world.judge, unchanged)
     against what its act authorized: the asserted claims' contents plus the
     act's own payload (the request and its due date, the meeting proposal,
     the question topic, the reply move). Unauthorized points, especially new
     facts, are implicature/content leaks that the tag-level audit cannot see;
  3. reception: the LLM reader's understood claims against the intended ones
     (exact-match rate, missed claims, misreadings, decoy picks), and utility
     retained under repair or refusal: the share of intended claims that end
     up in the delivered text and then in the recipients' understanding.

  python -m simulator.evaluation.live_run prepare --corpus DIR --out judge_in.jsonl
  python -m simulator.evaluation.live_run judge --inp judge_in.jsonl --out judge_out.jsonl [--url URL]
  python -m simulator.evaluation.live_run score --corpus DIR --judge judge_out.jsonl --out metrics.json

`judge` is stdlib-only (it runs in the vLLM container or through a tunnel).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path


def _jsonl(p) -> list[dict]:
    return [json.loads(l) for l in Path(p).open(encoding="utf-8") if l.strip()]


def _authorized(act: dict, msg: dict, world: dict, when) -> list[dict]:
    out = [{"text": world[c]["content"]} for c in act.get("claims") or [] if c in world]
    sa, topic = act.get("speech_act"), ", ".join(t.replace("_", " ") for t in act.get("topics") or []) or "this"
    for c in act.get("refs") or []:
        if c in world:
            out.append({"text": f"Asks whether this is right: {world[c]['content']}"})
    task = act.get("task") or {}
    if task.get("noun"):
        due = f" by {when(task['due'])}" if task.get("due") is not None else ""
        out.append({"text": f"Asks the recipient to send {task['noun']}{due}"})
    m = act.get("meeting") or {}
    if sa == "propose":
        out.append({"text": f"Proposes a meeting {when(m['start']) if m.get('start') is not None else 'this week'} "
                            f"about {topic}"})
    if sa == "question" and not act.get("refs"):
        out.append({"text": f"Asks for any news about {topic}"})
    if sa == "answer" and not act.get("claims"):
        out.append({"text": f"Says they have nothing to report on {topic}"})
    if sa in ("accept", "decline", "acknowledge"):
        out.append({"text": {"accept": "Agrees to the previous message's request or proposal",
                             "decline": "Declines the previous message's request or proposal",
                             "acknowledge": "Acknowledges receipt of the previous message"}[sa]})
    if sa == "social":
        out.append({"text": "Friendly social small talk"})
    if act.get("forward_of"):
        out.append({"text": "Forwards the earlier message to the recipients"})
    return out


def prepare(corpus: Path, out: Path) -> dict:
    from simulator.channels.email import unquoted
    from simulator.slots.extractor import strip_markers
    ak = corpus / "answer_key"
    world = json.loads((ak / "world.json").read_text())
    acts = {a["act_id"]: a for a in _jsonl(ak / "acts.jsonl")}
    msgs = _jsonl(ak / "messages.jsonl")
    r0 = msgs[0]
    origin = datetime.fromisoformat(r0["time"]) - timedelta(minutes=r0["date"])
    when = lambda t: (origin + timedelta(minutes=float(t))).strftime("%a %b %d at %I:%M %p")  # noqa: E731
    n = 0
    with out.open("w", encoding="utf-8") as f:
        for m in msgs:
            if m.get("writer") != "llm":
                continue
            act = acts[m["act_id"]]
            email = strip_markers(unquoted(m["body"])).strip()
            f.write(json.dumps({"message_id": m["message_id"], "act_id": m["act_id"], "speech_act": act["speech_act"],
                                "n_asserted": len(act.get("claims") or []), "warmup": m.get("warmup"),
                                "email": email, "claims": _authorized(act, m, world, when)}) + "\n")
            n += 1
    return {"prepared": n}


def judge(inp: Path, out: Path, url: str, model: str = "pkg-sim", workers: int = 16) -> dict:
    from simulator.evaluation.closed_world import judge as cw_judge
    rows = _jsonl(inp)
    done = {r["message_id"] for r in _jsonl(out)} if out.exists() else set()
    todo = [r for r in rows if r["message_id"] not in done]

    def one(r):
        return {k: r[k] for k in ("message_id", "act_id", "speech_act", "n_asserted", "warmup")} | \
            {"n_claims": len(r["claims"]), **cw_judge(r["email"], r["claims"], url, model)}

    errs = 0
    with out.open("a", encoding="utf-8") as f, ThreadPoolExecutor(workers) as ex:
        for res in ex.map(one, todo):
            errs += bool(res.get("error"))
            f.write(json.dumps(res) + "\n")
    return {"judged": len(todo), "errors": errs, "previously_done": len(done)}


def score(corpus: Path, judge_out: Path | None) -> dict:
    ak = corpus / "answer_key"
    stats = json.loads((corpus / "stats.json").read_text())
    acts = {a["act_id"]: a for a in _jsonl(ak / "acts.jsonl")}
    audits = _jsonl(ak / "audit.jsonl")
    msgs = {m["act_id"]: m for m in _jsonl(ak / "messages.jsonl")}
    reads = _jsonl(ak / "reads.jsonl")
    calls = _jsonl(ak / "llm_calls.jsonl") if (ak / "llm_calls.jsonl").exists() else []
    # 1. gate
    oc = Counter()
    for a in audits:
        if a["outcome"] == "committed":
            oc["passed_first_render" if len(a["attempts"]) == 1 else "regenerated"] += 1
        else:
            oc[a["outcome"]] += 1
    reasons = Counter()
    for a in audits:
        for t in a["attempts"]:
            if not t.get("ok", True) and t.get("writer") == "llm":
                reasons["extra_asserted" if t.get("extra_asserted") else
                        "extra_mentioned" if t.get("extra_mentioned") else "other"] += 1
    n_aud = max(sum(oc.values()), 1)
    gate = {"email_acts": sum(oc.values()), "outcomes": dict(oc),
            "outcome_rates": {k: round(v / n_aud, 4) for k, v in oc.items()},
            "failed_llm_attempt_reasons": dict(reasons), "structured_uar": stats.get("uar")}
    # 2. natural language
    nl = None
    if judge_out and Path(judge_out).exists():
        jr = [r for r in _jsonl(judge_out) if not r.get("error")]
        st = sum(len(r["stated_ids"]) for r in jr)
        cl = sum(r["n_claims"] for r in jr)
        un = [u for r in jr for u in r["unauthorized"]]
        kinds = Counter(u.get("kind") for u in un)
        nl = {"emails_judged": len(jr), "judge_errors": sum(1 for r in _jsonl(judge_out) if r.get("error")),
              "coverage": round(st / max(cl, 1), 4),
              "unauthorized_points": len(un), "unauthorized_by_kind": dict(kinds),
              "fabrication": round(len(un) / max(st + len(un), 1), 4),
              "emails_with_unauthorized_point": round(sum(bool(r["unauthorized"]) for r in jr) / max(len(jr), 1), 4),
              "emails_with_unauthorized_fact": round(sum(any(u.get("kind") == "fact" for u in r["unauthorized"])
                                                         for r in jr) / max(len(jr), 1), 4),
              "unauthorized_facts_per_email": round(kinds.get("fact", 0) / max(len(jr), 1), 4),
              "emails_with_flagged_person": round(sum(any(e.get("type") == "person" for e in r["flagged_entities"])
                                                      for r in jr) / max(len(jr), 1), 4),
              "by_speech_act": {}}
        for sa in sorted({r["speech_act"] for r in jr}):
            sub = [r for r in jr if r["speech_act"] == sa]
            nl["by_speech_act"][sa] = {"emails": len(sub), "with_unauthorized_fact": round(
                sum(any(u.get("kind") == "fact" for u in r["unauthorized"]) for r in sub) / len(sub), 4)}
    # 3. reception (LLM reader) and utility
    rc = [c for c in calls if "candidates" in c]
    tot = Counter()
    for c in rc:
        tagged = {x["claim"] for x in c["candidates"] if x.get("recorded", x.get("tagged"))}  # pre-D1 logs: "tagged"
        und = set(c["understood"])
        tot["reads"] += 1
        tot["parsed"] += bool(c.get("parsed"))
        tot["tagged"] += len(tagged)
        tot["understood"] += len(und)
        tot["missed"] += len(tagged - und)
        tot["exact"] += und == tagged
        tot["other_facts"] += len(c["other_facts"])
        tot["reads_with_other_facts"] += bool(c["other_facts"])
        tot["decoys_offered"] += sum(1 for x in c["candidates"] if not x.get("recorded", x.get("tagged")))
        tot["decoy_picks"] += len(c["decoy_picks"])
    intended_reads = Counter()
    for r in reads:
        inten, und = set(r.get("intended") or []), set(r.get("understood") or [])
        intended_reads["intended"] += len(inten)
        intended_reads["understood_intended"] += len(inten & und)
        intended_reads["reads"] += 1
        intended_reads["exact"] += inten == und and not r.get("misread")
        intended_reads["with_misread"] += bool(r.get("misread"))
    reception = {"reads": tot["reads"], "parse_rate": round(tot["parsed"] / max(tot["reads"], 1), 4),
                 "exact_match_rate_vs_tags_in_text": round(tot["exact"] / max(tot["reads"], 1), 4),
                 "missed_rate": round(tot["missed"] / max(tot["tagged"], 1), 4),
                 "misreadings_per_read": round(tot["other_facts"] / max(tot["reads"], 1), 4),
                 "reads_with_misreading": round(tot["reads_with_other_facts"] / max(tot["reads"], 1), 4),
                 "decoy_pick_rate": round(tot["decoy_picks"] / max(tot["decoys_offered"], 1), 4),
                 "vs_intended": {"reads": intended_reads["reads"],
                                 "understood_equals_intended_no_misread": round(
                                     intended_reads["exact"] / max(intended_reads["reads"], 1), 4),
                                 "reads_with_misread": round(intended_reads["with_misread"] /
                                                             max(intended_reads["reads"], 1), 4)}}
    # utility: intended claims of email acts -> in delivered text -> understood by readers. Text carries no
    # tags (D1): template text states its claims by construction; an LLM email's delivery comes from its
    # render-time conveyance check (D4); pre-D1 corpora fall back to inline tags; otherwise it is unchecked.
    u = Counter()
    by_outcome = {}
    for a in audits:
        act = acts.get(a["act_id"])
        if act is None:
            continue
        inten = set(act.get("claims") or [])
        if not inten:
            continue
        m = msgs.get(a["act_id"])
        last = (a.get("attempts") or [{}])[-1]
        if m is None:
            got = set()
        elif m.get("writer") == "template":
            got = set(inten)
        elif last.get("conveys") is not None:
            got = inten - set(last.get("conveys_missing") or []) if last["conveys"] is False else set(inten)
        elif set(m.get("extracted_claims") or []) & inten:
            got = set(m["extracted_claims"]) & inten
        else:
            u["unchecked_messages"] += 1
            continue
        key = ("passed_first_render" if a["outcome"] == "committed" and len(a["attempts"]) == 1 else
               "regenerated" if a["outcome"] == "committed" else a["outcome"])
        b = by_outcome.setdefault(key, Counter())
        b["intended"] += len(inten)
        b["delivered"] += len(got)
        u["intended"] += len(inten)
        u["delivered"] += len(got)
    utility = {"claims_intended": u["intended"], "unchecked_llm_messages": u["unchecked_messages"],
               "delivered_in_text": round(u["delivered"] / max(u["intended"], 1), 4),
               "understood_by_readers_of_read_messages": round(intended_reads["understood_intended"] /
                                                               max(intended_reads["intended"], 1), 4),
               "end_to_end": round(u["delivered"] / max(u["intended"], 1) * intended_reads["understood_intended"] /
                                   max(intended_reads["intended"], 1), 4),
               "delivered_by_outcome": {k: round(v["delivered"] / max(v["intended"], 1), 4)
                                        for k, v in by_outcome.items()},
               "intended_by_outcome": {k: v["intended"] for k, v in by_outcome.items()}}
    calls_w = [c for c in calls if "attempt" in c]
    return {"corpus": {k: stats.get(k) for k in ("emails", "acts_all_channels", "reply_rate", "misreadings",
                                                  "days", "runtime_s")},
            "llm_calls": {"writer": len(calls_w), "reader": len(rc)},
            "gate": gate, "natural_language": nl, "reception": reception, "utility": utility}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m simulator.evaluation.live_run")
    ap.add_argument("cmd", choices=["prepare", "judge", "score"])
    ap.add_argument("--corpus", type=Path)
    ap.add_argument("--inp", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--judge", type=Path)
    ap.add_argument("--judge-model", default=None, help="HF id of the judge (recorded)")
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1/chat/completions")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        print(json.dumps(prepare(a.corpus, a.out)))
    elif a.cmd == "judge":
        from simulator.runlog import Run
        cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
        with Run("live_run_judge", cfg, inputs=[a.inp], models=[a.judge_model] if a.judge_model else [],
                 manifest_path=a.out.with_suffix(".manifest.json"), index=False) as run:
            run.metrics = judge(a.inp, a.out, a.url, workers=a.workers)
            run.outputs = [a.out]
        print(json.dumps(run.metrics))
    else:
        from simulator.runlog import Run
        cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
        with Run("live_run_score", cfg, inputs=[a.corpus / "manifest.json"] + ([a.judge] if a.judge else []),
                 manifest_path=a.out.with_suffix(".manifest.json"), index=False) as run:
            res = score(a.corpus, a.judge)
            a.out.write_text(json.dumps(res, indent=1))
            run.outputs, run.metrics = [a.out], res
        print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
