"""Relabel the closed-world judge flags of a finished live run as (i) leak, (ii) fabrication, (iii) supported.

The live-run judge (simulator/evaluation/live_run.py judge) compares each
LLM-written email with its act's authorized claims and lists every
substantive point outside them. That says "unauthorized", not "could not have
known". This script asks the second question with the run's answer key, the
way the send-time audit does (simulator/epistemics/leak_labels.py): for each
flagged FACT point of an email sent by agent i at time t,
  (i)   leak                    it matches a world claim true at t that i had not acquired by t
  (ii)  fabrication             it matches no world claim true at t
  (iii) supported_unauthorized  it matches a claim i had acquired by t (H_i(t), knowledge.jsonl)
Non-fact flags (requests, questions, commitments, proposals, other) are
counted separately and not labeled.

  python -m simulator.evaluation.label_flags --corpus RUN_DIR \\
      --judge gpt-oss-120b=judge_gptoss120b.jsonl --judge qwen3-32b=judge_qwen3.jsonl \\
      --out results/live_llm_b3_flag_labels.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from simulator.epistemics.leak_labels import CODE, FABRICATION, LEAK, SUPPORTED, label_point

WORST = {LEAK: 3, FABRICATION: 2, SUPPORTED: 1}


def _jsonl(p) -> list[dict]:
    return [json.loads(line) for line in Path(p).open(encoding="utf-8") if line.strip()]


class AnswerKey:
    def __init__(self, corpus: Path) -> None:
        ak = corpus / "answer_key"
        self.world = json.loads((ak / "world.json").read_text())
        self.text = {c: w["content"] for c, w in self.world.items()}
        self.msgs = {m["message_id"]: m for m in _jsonl(ak / "messages.jsonl")}
        self.acts = {a["act_id"]: a for a in _jsonl(ak / "acts.jsonl")}
        self.know: dict[str, list[tuple[float, str]]] = defaultdict(list)
        for r in _jsonl(ak / "knowledge.jsonl"):
            self.know[r["agent_id"]].append((float(r["learned_at"]), r["fact_id"]))

    def H(self, agent: str, t: float) -> set[str]:
        return {c for (lt, c) in self.know.get(agent, ()) if lt <= t}

    def holds(self, cid: str, iso: str) -> bool:
        """W, t |= c from world.json's fluent versions (ISO times compare as strings)."""
        for v in self.world.get(cid, {}).get("versions", []):
            if v["t_from"] <= iso and (v["t_to"] is None or iso < v["t_to"]):
                val = v.get("value")
                return bool(val[1]) if isinstance(val, (list, tuple)) and len(val) == 2 else True
        return False


def label_judge(key: AnswerKey, rows: list[dict], examples: int = 15) -> dict:
    points, kinds = Counter(), Counter()
    worst_by_email: dict[str, str] = {}
    by_act = defaultdict(Counter)
    ex = defaultdict(list)
    judged = errors = 0
    for r in rows:
        if r.get("error"):
            errors += 1
            continue
        judged += 1
        m = key.msgs.get(r["message_id"])
        if m is None:
            continue
        sender, t, iso = m["sender"], float(m["date"]), m["time"]
        act = key.acts.get(m["act_id"], {})
        ev = key.H(sender, t)
        for u in r.get("unauthorized") or []:
            kinds[u.get("kind", "other")] += 1
            if u.get("kind") != "fact":
                continue
            lab = label_point(u.get("text", ""), evidence_ids=ev, world_text=key.text,
                              holds=lambda c: key.holds(c, iso))
            points[lab["label"]] += 1
            by_act[act.get("speech_act", r.get("speech_act", "?"))][lab["label"]] += 1
            prev = worst_by_email.get(r["message_id"])
            if prev is None or WORST[lab["label"]] > WORST[prev]:
                worst_by_email[r["message_id"]] = lab["label"]
            if len(ex[lab["label"]]) < examples:
                ex[lab["label"]].append({"message_id": r["message_id"], "sender": sender, "time": iso,
                                         "speech_act": act.get("speech_act"), "point": u.get("text"),
                                         "matched_claim": lab["claim"],
                                         "matched_text": key.text.get(lab["claim"]) if lab["claim"] else None,
                                         "score": lab["score"]})
    emails = Counter(worst_by_email.values())
    return {"emails_judged": judged, "judge_errors": errors,
            "flag_kinds": dict(kinds),
            "fact_points": {CODE[k]: points.get(k, 0) for k in (LEAK, FABRICATION, SUPPORTED)},
            "emails_by_worst_fact_label": {CODE[k]: emails.get(k, 0) for k in (LEAK, FABRICATION, SUPPORTED)},
            "email_rate_with_leak_i": round(emails.get(LEAK, 0) / max(judged, 1), 4),
            "fact_points_by_speech_act": {a: {CODE[k]: c.get(k, 0) for k in (LEAK, FABRICATION, SUPPORTED)}
                                          for a, c in sorted(by_act.items())},
            "leak_emails": sorted(m for m, lab in worst_by_email.items() if lab == LEAK),
            "examples": {CODE[k]: v for k, v in ex.items()}}


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, required=True, help="the live run's output dir (with answer_key/)")
    ap.add_argument("--judge", action="append", required=True, help="NAME=judge_out.jsonl (repeatable)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    key = AnswerKey(a.corpus)
    out = {"corpus": str(a.corpus), "method": "simulator/epistemics/leak_labels.py: lexical match of each "
           "flagged fact to world claims; (i) true at send time and not in the sender's H_i(t), (ii) no "
           "claim true at send time, (iii) in H_i(t)", "judges": {}}
    for spec in a.judge:
        name, path = spec.split("=", 1)
        out["judges"][name] = label_judge(key, _jsonl(path))
    if len(out["judges"]) >= 2:
        names = sorted(out["judges"])
        sets = [set(out["judges"][n]["leak_emails"]) for n in names]
        out["leak_emails_agreement"] = {"judges": names, "both": len(set.intersection(*sets)),
                                        "either": len(set.union(*sets))}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({n: {k: j[k] for k in ("emails_judged", "fact_points", "emails_by_worst_fact_label")}
                      for n, j in out["judges"].items()}))
    return out


if __name__ == "__main__":
    main()
