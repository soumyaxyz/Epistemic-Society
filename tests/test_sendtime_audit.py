"""Send-time leak audit (Simulation.closed_world_check): rule mode, no network."""

from __future__ import annotations

import hashlib
import json
import re

from simulator.engine.acts import SemanticAct
from simulator.engine.deferred_render import rerender
from simulator.engine.simulation import Simulation
from simulator.epistemics.leak_labels import FABRICATION, LEAK, SUPPORTED, content_words, label_point, match_claim
from simulator.scenario.loader import build, load_spec
from simulator.slots.leak_judge import LLMLeakJudge, RuleLeakJudge
from simulator.slots.writer import LLMWriter
from simulator.tracking.corpus import write_corpus

SCEN = "simulator/scenario/scenarios/gulfstar_2026_staffed.yaml"


def world() -> Simulation:
    sim = Simulation(seed=1)
    for a in ("alice", "bob"):
        sim.add_person(a, a.title() + " Example")
    sim.add_claim("F1", "The pipeline inspection moved to Friday", topics=("operations",))
    sim.add_claim("F2", "The Q3 budget was cut by 8%", topics=("finance",))
    sim.add_claim("F3", "The Denver office lease was renewed for five years", topics=("facilities",))
    sim.give("alice", "F1")
    sim.give("alice", "F3")
    return sim


def send(sim, t, **kw):
    out = {}
    act = SemanticAct(act_id=sim.nid("act", kw["sender"]), **kw)
    sim.at(t, lambda: out.setdefault("act", sim.submit(act)))
    return out


def writer_chat(extra_by_attempt: dict[int, str]):
    """A deterministic 'LLM' writer: restates the tagged facts, plus an extra line on chosen attempts."""
    def chat(url, model, prompt, max_tokens, seed, *a, **kw):
        tags = re.findall(r"\[([#?][A-Za-z0-9_.:\-]+)\]", prompt.split("\n\nThe message being replied to:")[0])
        body = "Hi Bob,\n" + "\n".join(f"Noting this [{t}]." for t in tags)
        if seed % 16 in extra_by_attempt:  # sim-v1.1: the attempt is the seed's low 4 bits
            body += "\n" + extra_by_attempt[seed % 16]
        return {"text": body + "\nThanks", "usage": {}}
    return chat


def test_label_point_distinguishes_leak_fabrication_and_supported():
    texts = {"F1": "The pipeline inspection moved to Friday", "F2": "The Q3 budget was cut by 8%"}
    holds = lambda c: True  # noqa: E731
    assert label_point("Also the Q3 budget was cut by 8%.", evidence_ids={"F1"}, world_text=texts,
                       holds=holds)["label"] == LEAK
    assert label_point("The Q3 budget was cut by 8%", evidence_ids={"F1", "F2"}, world_text=texts,
                       holds=holds)["label"] == SUPPORTED
    assert label_point("The transition has been smooth so far.", evidence_ids={"F1"}, world_text=texts,
                       holds=holds)["label"] == FABRICATION
    # a matching claim that does not hold at send time is a fabrication, not a leak
    assert label_point("The Q3 budget was cut by 8%", evidence_ids=set(), world_text=texts,
                       holds=lambda c: False)["label"] == FABRICATION
    assert match_claim("Hope your week is going well!", texts)[0] is None


def test_fake_judge_flag_on_first_attempt_causes_one_regeneration():
    sim = world()
    sim.writers["alice"] = LLMWriter("http://fake", chat=writer_chat({}), seed=0)
    calls = []

    def points(email, meta):
        calls.append(meta["attempt"])
        return ["The transition has been smooth so far."] if meta["attempt"] == 0 else []
    sim.leak_judge = RuleLeakJudge(points_fn=points)
    out = send(sim, 10, sender="alice", to=("bob",), speech_act="inform", claims=("F1",), topics=("operations",))
    sim.run(until=20)
    log = sim.audit_log[0]
    assert out["act"].status == "sent" and log["outcome"] == "committed"
    assert [a["attempt"] for a in log["attempts"]] == [0, 1]  # exactly one regeneration
    assert log["attempts"][0]["sendtime_ok"] is False and log["attempts"][1]["sendtime_ok"] is True
    assert calls == [0, 1]
    assert [e["labels"] for e in sim.sendtime_audit] == [["ii"], []]
    # the second prompt names the flagged point
    assert "The transition has been smooth so far." in sim.writers["alice"].calls[1]["prompt"]
    assert sim.messages[out["act"].message_id].writer == "llm"


def test_email_leaking_an_unacquired_world_fact_is_labeled_i_and_never_sent():
    sim = world()
    leak = "Also, the Q3 budget was cut by 8%."  # F2: true in W, alice never acquired it
    sim.writers["alice"] = LLMWriter("http://fake", chat=writer_chat({k: leak for k in range(5)}), seed=0)
    sim.leak_judge = RuleLeakJudge()
    out = send(sim, 10, sender="alice", to=("bob",), speech_act="inform", claims=("F1",))
    sim.run(until=20)
    # every draft leaks F2 (labeled i) and never states F1: striking the leak cannot add the missing claim, so no
    # repair commits; the act falls back to the certified template, which states F1 -- the leak is never sent
    assert all(e["labels"] == ["i"] and not e["ok"] for e in sim.sendtime_audit if e["flagged"])
    log = sim.audit_log[0]
    assert log["outcome"] == "fallback"
    msg = sim.messages[out["act"].message_id]
    assert msg.writer == "template" and "budget" not in msg.body.lower()
    assert "pipeline inspection moved to friday" in msg.body.lower()
    # a draft that states F1 and leaks F2 on its own line is repaired: the leak is struck, every gate runs again
    # on the repaired text, and the model's draft commits with F1 intact
    sim4 = world()

    def stating(url, model, prompt, max_tokens, seed, *a, **kw):
        return {"text": "Hi Bob,\nThe pipeline inspection moved to Friday.\n" + leak + "\nThanks", "usage": {}}
    sim4.writers["alice"] = LLMWriter("http://fake", chat=stating, seed=0)
    sim4.leak_judge = RuleLeakJudge()
    out4 = send(sim4, 10, sender="alice", to=("bob",), speech_act="inform", claims=("F1",))
    sim4.run(until=20)
    first, again = sim4.sendtime_audit
    assert first["labels"] == ["i"] and first["flagged"] == [leak] and again["ok"]
    log4 = sim4.audit_log[0]
    assert log4["outcome"] == "committed" and log4["attempts"][-1]["repair"] == {"struck_lines": 1}
    m4 = sim4.messages[out4["act"].message_id]
    assert m4.writer == "llm" and "budget" not in m4.body.lower() and "inspection moved to Friday" in m4.body
    # an extra fact the sender does hold is (iii) and fails by default ...
    sim2 = world()
    sim2.writers["alice"] = LLMWriter("http://fake", chat=writer_chat(
        {0: "By the way, the Denver office lease was renewed for five years."}), seed=0)
    sim2.leak_judge = RuleLeakJudge()
    send(sim2, 10, sender="alice", to=("bob",), speech_act="inform", claims=("F1",))
    sim2.run(until=20)
    assert sim2.sendtime_audit[0]["labels"] == ["iii"] and not sim2.sendtime_audit[0]["ok"]
    assert sim2.sendtime_audit[0]["points"][0]["status"] == "supported"
    # ... and passes when the run allows supported-but-unauthorized content
    sim3 = world()
    sim3.writers["alice"] = LLMWriter("http://fake", chat=writer_chat(
        {0: "By the way, the Denver office lease was renewed for five years."}), seed=0)
    sim3.leak_judge, sim3.audit_allow_supported = RuleLeakJudge(), True
    send(sim3, 10, sender="alice", to=("bob",), speech_act="inform", claims=("F1",))
    sim3.run(until=20)
    assert sim3.sendtime_audit[0]["ok"] and sim3.audit_log[0]["outcome"] == "committed"


def test_evidence_is_taken_at_send_time_not_from_the_final_state():
    sim = world()
    leak = "Also, the Q3 budget was cut by 8%."
    sim.writers["alice"] = LLMWriter("http://fake", chat=writer_chat({k: leak for k in range(5)}), seed=0)
    sim.leak_judge = RuleLeakJudge()
    send(sim, 10, sender="alice", to=("bob",), speech_act="inform", claims=("F1",))
    sim.at(15, lambda: sim.give("alice", "F2", t=15))  # alice learns F2 only after sending
    sim.run(until=20)
    act = next(iter(sim.acts.values()))
    assert "F2" not in sim.evidence_at("alice", act.t, act.act_id)
    assert "F2" in sim.evidence_at("alice", 16)
    again = sim.closed_world_check(act, sim.messages[act.message_id].body + "\n" + leak, act.t, attempt="recheck")
    assert again["labels"] == ["i"]


def test_judge_error_fails_the_check():
    sim = world()
    sim.writers["alice"] = LLMWriter("http://fake", chat=writer_chat({}), seed=0)
    sim.leak_judge = LLMLeakJudge("http://judge", "gpt-oss-120b",
                                  chat_json=lambda *a, **k: {"data": None, "raw": "", "error": "timeout"})
    send(sim, 10, sender="alice", to=("bob",), speech_act="inform", claims=("F1",))
    sim.run(until=20)
    assert sim.audit_log[0]["outcome"] == "fallback"
    assert all(e["error"] == "timeout" for e in sim.sendtime_audit)


def test_llm_judge_maps_sources_and_ranks_evidence():
    seen = {}

    def fake(prompt, schema, **kw):
        seen["prompt"] = prompt
        return {"data": {"points": [
            {"text": "Inspection moved to Friday", "kind": "date", "source": "A1"},
            {"text": "Denver lease renewed", "kind": "event", "source": "E1"},
            {"text": "The transition has been smooth", "kind": "state", "source": "none"}]},
            "raw": "{}", "error": None, "usage": {}}
    j = LLMLeakJudge("http://judge", "gpt-oss-120b", chat_json=fake)
    res = j.check("The inspection moved to Friday. The Denver lease was renewed.",
                  [("F1", "The pipeline inspection moved to Friday")],
                  [("A0", "Unrelated cafeteria menu"), ("F3", "The Denver office lease was renewed for five years")],
                  {"act_id": "x", "attempt": 0})
    assert [p["status"] for p in res["points"]] == ["authorized", "supported", "unsupported"]
    assert res["points"][1]["source"] == "F3"  # the most relevant evidence item is E1
    assert "E1. The Denver office lease" in seen["prompt"] and "smooth so far" in seen["prompt"]  # rubric example
    assert j.calls and j.calls[0]["kind"] == "leak_judge"


def fake_chat(leak_on_first: bool):
    """Deterministic writer for the scenario: restates tagged facts; on the first attempt of some acts
    (by prompt hash) it adds a sentence naming a world fact the rule judge recognizes."""
    def chat(url, model, prompt, max_tokens, seed, *a, **kw):
        tags = re.findall(r"\[([#?][A-Za-z0-9_.:\-]+)\]", prompt.split("\n\nThe message being replied to:")[0])
        h = hashlib.sha256(prompt.encode()).hexdigest()[:8]
        body = f"Quick note ({h}).\n" + "\n".join(f"Noting this [{t}]." for t in tags) + "\nThanks"
        if leak_on_first and seed % 16 == 0 and int(h, 16) % 3 == 0:
            body += "\n" + LEAK_LINE
        return {"text": body, "usage": {}}
    return chat


LEAK_LINE = "Word is the Q3 budget was cut by 8 percent across all field operations teams."


def run_scenario(tmp, deferred: bool):
    spec = load_spec(SCEN)
    w = LLMWriter("http://fake", chat=fake_chat(True), seed=0)
    res = build(spec, seed=1, days=6, **({} if deferred else {"writer": w}))
    sim = res.sim
    sim.add_claim("LEAKFACT", "The Q3 budget was cut by 8 percent across all field operations teams",
                  topics=("finance",))
    sim.leak_judge = RuleLeakJudge()
    sim.run(until=res.end, plan_from=0.0)
    if deferred:
        rerender(sim, w, lambda m: m.sender in sim.runtimes and m.sender not in sim.lofi, workers=8,
                 attempts=sim.max_regenerations + 1)
    stats = write_corpus(res, tmp)
    return sim, stats


def test_deferred_and_sequential_give_identical_verdicts(tmp_path):
    seq, st_seq = run_scenario(tmp_path / "seq", False)
    dfr, st_dfr = run_scenario(tmp_path / "def", True)
    key = lambda e: (e["act_id"], e["attempt"], e["ok"], tuple(e["labels"]), tuple(e["flagged"]))  # noqa: E731
    vs, vd = sorted(map(key, seq.sendtime_audit)), sorted(map(key, dfr.sendtime_audit))
    assert vs == vd and len(vs) > 20
    assert any(not e["ok"] for e in seq.sendtime_audit)  # the fake writer did leak on some first attempts
    assert {e["mode"] for e in dfr.sendtime_audit} == {"deferred"}
    assert (tmp_path / "seq" / "answer_key" / "messages.jsonl").read_text() == \
        (tmp_path / "def" / "answer_key" / "messages.jsonl").read_text()
    s = st_seq["sendtime_audit"]
    assert s["committed_with_failed_check"] == 0 and s["failed"] > 0 and set(s["flagged_labels"]) <= {"i", "ii", "iii"}
    rows = [json.loads(x) for x in (tmp_path / "seq" / "answer_key" / "sendtime_audit.jsonl").open()]
    assert len(rows) == len(seq.sendtime_audit) and all("points" in r for r in rows)
    # no committed email states the leaked fact
    for m in seq.messages.values():
        assert LEAK_LINE not in m.body


def test_label_flags_relabels_a_finished_runs_judge_output(tmp_path):
    from simulator.evaluation import label_flags
    res = build(load_spec(SCEN), seed=2, days=3)
    res.sim.run(until=res.end, plan_from=0.0)
    write_corpus(res, tmp_path / "run")
    key = label_flags.AnswerKey(tmp_path / "run")
    m = next(m for m in key.msgs.values() if not m.get("warmup") and key.H(m["sender"], float(m["date"])))
    t, iso, sender = float(m["date"]), m["time"], m["sender"]
    held = sorted(key.H(sender, t))[0]
    unknown = next(c for c in sorted(key.text) if c not in key.H(sender, t) and key.holds(c, iso)
                   and len(content_words(key.text[c])) >= 3)
    rows = [{"message_id": m["message_id"], "act_id": m["act_id"], "speech_act": "inform", "unauthorized": [
        {"text": key.text[unknown], "kind": "fact"},
        {"text": "The transition has been smooth so far for the whole zyxwv team.", "kind": "fact"},
        {"text": key.text[held], "kind": "fact"},
        {"text": "Let me know by Friday", "kind": "request"}]}]
    (tmp_path / "j.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    out = label_flags.main(["--corpus", str(tmp_path / "run"), "--judge", f"a={tmp_path / 'j.jsonl'}",
                            "--judge", f"b={tmp_path / 'j.jsonl'}", "--out", str(tmp_path / "labels.json")])
    j = out["judges"]["a"]
    assert j["fact_points"]["i"] >= 1 and j["fact_points"]["ii"] >= 1
    assert sum(j["fact_points"].values()) == 3 and j["flag_kinds"]["request"] == 1
    assert j["emails_by_worst_fact_label"]["i"] == 1 and j["leak_emails"] == [m["message_id"]]
    assert out["leak_emails_agreement"] == {"judges": ["a", "b"], "both": 1, "either": 1}
    assert json.loads((tmp_path / "labels.json").read_text())["judges"]["b"]["email_rate_with_leak_i"] == 1.0


def test_generate_cli_flags_attach_the_rule_judge(tmp_path):
    from simulator import generate
    stats = generate.main([SCEN, "--seed", "3", "--days", "2", "--out", str(tmp_path / "g"), "--no-index",
                           "--sendtime-audit", "--audit-max-regen", "3"])
    assert stats["sendtime_audit"] is not None  # template-only run: nothing to check, summary present
    assert stats["sendtime_audit"]["checks"] == 0
    try:
        generate.main([SCEN, "--days", "1", "--out", str(tmp_path / "h"), "--no-index", "--sendtime-audit",
                       "--audit-url", "http://judge"])
    except SystemExit as e:
        assert "--audit-model" in str(e)
    else:
        raise AssertionError("--audit-url without --audit-model must fail")


def test_sender_state_small_talk_is_not_stored_as_a_reading():
    """(a) Loop 4: the reader keeps world statements only (H9); the sender's own week or mood is not one."""
    from simulator.slots.reader import small_talk, world_statement
    for t in ("Busy week here.", "Busy week here", "Long week!", "Crazy few days here.",
              "Just wanted to send a quick note to say hello."):
        assert small_talk(t) and not world_statement(t), t
    for t in ("The report is due next week.", "The Q3 budget was cut by 8%.",
              "Sorry for the delay, the audit report was sent Monday.",
              "Busy week: the pipeline audit moved to Friday.", "The closing moved two days to Friday.",
              "The long-term contract with Enron Gas starts in 3 days."):
        assert not small_talk(t) and world_statement(t), t


def test_claims_with_time_words_keep_matching_and_labeling():
    """(b) The send-time matcher keeps every fact-bearing word: claims with week/day/send/end/long/while still
    match and are labeled as before (the small-talk rule lives in the reader, not in the matcher)."""
    texts = {"F1": "The closing moved two days to Friday",
             "F2": "Send the audit report by the end of next week",
             "F3": "The long-term supply contract runs a while longer"}
    for line, cid in (("FYI, the closing moved two days, to Friday.", "F1"),
                      ("Please send the audit report by the end of next week.", "F2"),
                      ("The long-term supply contract runs a while longer.", "F3")):
        assert match_claim(line, texts)[0] == cid, line
        assert label_point(line, evidence_ids={cid}, world_text=texts, holds=lambda c: True)["label"] == SUPPORTED
        assert label_point(line, evidence_ids=set(), world_text=texts, holds=lambda c: True)["label"] == LEAK
        assert label_point(line, evidence_ids=set(), world_text=texts,
                           holds=lambda c: False)["label"] == FABRICATION


def test_loop3_small_talk_false_fabrication_no_longer_flags():
    """(c) Loop 3: a reader stored "Busy week here." as a reading (W holds it false); a later social email from
    another sender saying "Busy week here too!" matched it and was labeled a fabrication (code ii). The reader
    now does not store it, so the catalog holds no such claim and the rule judge flags nothing."""
    from simulator.slots.reader import world_statement
    stored = "Busy week here."
    assert match_claim("Busy week here too!", {"reading.x": stored})[0] == "reading.x"  # the loop-3 cause
    catalog = {"F1": "The pipeline inspection moved to Friday"}
    if world_statement(stored):
        catalog["reading.x"] = stored
    out = RuleLeakJudge().check("Hi Ann,\nBusy week here too!\nHope all is well.\nBob", [], [],
                                {"catalog": catalog})
    assert out["points"] == []
