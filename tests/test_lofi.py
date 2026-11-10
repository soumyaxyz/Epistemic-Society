"""Low-fidelity (reactive) agents: defined in full, woken by mail, same gate and answer key."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from simulator.engine.acts import SemanticAct
from simulator.engine.lofi import LofiDecision, LofiParams
from simulator.scenario.loader import build
from simulator.scenario.validator import validate
from simulator.tracking.corpus import write_corpus

FLAT_1H = [1.0] * 41  # read delay exactly one hour

BASE = {
    "scenario": {"id": "lofi_test"},
    "setting": {"timezone": "America/Chicago", "start": "2001-08-06", "days": 5, "warmup_days": 0,
                "domain": "firm.example", "chat": False,
                "auto_relationships": {"same_org": False, "same_department": False, "reciprocal": False}},
    "taxonomy": {"topics": {"deals": {}, "personal": {}}},
    "organizations": [{"id": "firm", "domain": "firm.example"}, {"id": "cp", "domain": "cp.example"}],
    "agents": [{"id": "alice", "tracked": True, "org": "firm", "concerns": {"deals": 0.9},
                "relationships": [{"to": "bob", "type": "client", "weight": 0.8}],
                "traits": {"initiation_rate": 0.0}, "knowledge": ["F-DEAL"]}],
    "groups": [{"id": "M1", "kind": "institution_staff", "org": "cp", "fidelity": "low",
                "members": [{"id": "bob", "concerns": {"deals": 0.8},
                             "relationships": [{"to": "alice", "type": "vendor", "weight": 0.8}],
                             "reactive": {"latency_h_quantiles": FLAT_1H, "initiation_per_month": 0.0}}]}],
    "claims": [{"id": "F-DEAL", "content": "The Ridge deal closes Friday", "topics": ["deals"], "category": "market"},
               {"id": "F-SECRET", "content": "The board will replace the CFO", "topics": ["deals"],
                "category": "market"}],
    "scripted": [{"at": "2001-08-06T10:00", "from": "alice", "to": ["bob"], "speech_act": "inform",
                  "claims": ["F-DEAL"], "topics": ["deals"], "category": "market"}],
}


def _spec(**reactive):
    s = copy.deepcopy(BASE)
    s["groups"][0]["members"][0]["reactive"].update(reactive)
    return s


def _run(spec, until_days=2):
    res = build(spec)
    res.sim.run(until=res.start + until_days * 1440, plan_from=0.0)
    return res


def test_lofi_agent_is_defined_but_not_instantiated():
    spec = _spec()
    assert validate(spec) == []
    res = build(spec)
    sim = res.sim
    assert res.fidelity == {"alice": "high", "bob": "low"}
    assert "bob" in sim.lofi and "bob" not in sim.runtimes and "bob" not in sim.agents
    p = sim.profiles["bob"]  # a complete profile all the same
    assert p.org == "cp" and p.relationships["alice"].type == "vendor" and p.concerns == {"deals": 0.8}
    assert sim.fidelity("bob") == "low" and sim.fidelity("alice") == "high"


def test_reactive_wakeup_reads_at_delivery_plus_latency():
    res = _run(_spec(reply={"intercept": -30}))
    sim = res.sim
    msg = next(m for m in sim.messages.values() if m.sender == "alice")
    e = sim.mailboxes["bob"].entry(msg.message_id, "inbox")
    assert e.read_at is not None
    assert e.read_at == pytest.approx(e.delivered_at + 60.0, abs=1e-6)
    rec = sim.ledger.provenance("bob", "F-DEAL")  # acquisition only by reading: testimony from alice via email
    assert rec.mode == "testimony" and rec.channel == "email" and rec.source_agent == "alice"
    assert rec.learned_at == pytest.approx(e.read_at)
    assert sim.lofi["bob"].counters["wakeups"] == 1


def test_never_reply_and_never_read():
    res = _run(_spec(reply={"intercept": -30}))
    assert not [m for m in res.sim.messages.values() if m.sender == "bob"]
    res = _run(_spec(p_read=0.0))
    sim = res.sim
    assert not sim.ledger.knows("bob", "F-DEAL", sim.env.now)  # delivered but never read: nothing acquired
    assert sim.lofi["bob"].counters["never_read"] == 1


def test_unanswered_question_is_resolved_unanswered():
    spec = _spec(reply={"intercept": -30})
    spec["scripted"] = [{"at": "2001-08-06T10:00", "from": "alice", "to": ["bob"], "speech_act": "question",
                         "refs": ["F-DEAL"], "topics": ["deals"]}]
    sim = _run(spec).sim
    cs = [c for c in sim.commitments.all() if c.agent_id == "bob" and c.kind == "question"]
    assert cs and all(c.outcome == "unanswered" for c in cs)


def test_answers_go_through_the_gate():
    spec = _spec(reply={"intercept": 30})
    spec["groups"][0]["members"][0]["knowledge"] = ["F-DEAL"]  # bob's own evidence (an answer excludes the asker's)
    spec["scripted"] = [{"at": "2001-08-06T11:00", "from": "alice", "to": ["bob"], "speech_act": "question",
                         "refs": ["F-DEAL"], "topics": ["deals"]}]
    sim = _run(spec).sim
    answers = [sim.acts[m.act_id] for m in sim.messages.values() if m.sender == "bob"
               and sim.acts[m.act_id].speech_act == "answer"]
    assert answers and "F-DEAL" in answers[0].claims  # it may assert what it read
    assert answers[0].evidence["F-DEAL"]
    assert sim.uar_report()["unsupported"] == 0
    # what it never read, it cannot assert: the same Auth_Lambda rejects the act
    out = sim.lofi["bob"].send(["alice"], "inform", claims=("F-SECRET",), topics=("deals",))
    assert out is None and sim.rejected[-1]["sender"] == "bob" and "F-SECRET" in sim.rejected[-1]["invalid"]


def test_answer_key_covers_low_fidelity_agents(tmp_path):
    res = _run(_spec(reply={"intercept": 30}))
    write_corpus(res, tmp_path)
    agents = {a["id"]: a for a in json.loads((tmp_path / "answer_key/agents.json").read_text())}
    assert agents["bob"]["fidelity"] == "low" and agents["bob"]["lofi_counters"]["reads"] >= 1
    know = [json.loads(x) for x in (tmp_path / "answer_key/knowledge.jsonl").read_text().splitlines()]
    assert any(k["agent_id"] == "bob" and k["fact_id"] == "F-DEAL" and k["mode"] == "testimony" for k in know)
    snaps = [json.loads(x) for x in (tmp_path / "answer_key/snapshots.jsonl").read_text().splitlines()]
    assert any(s["agent"] == "bob" and "F-DEAL" in s["K_star"] for s in snaps)
    stats = json.loads((tmp_path / "stats.json").read_text())
    assert stats["fidelity"]["low"] == 1 and stats["lofi"]["replies"] >= 1


def test_sparse_initiation_and_schedule_rules():
    spec = _spec(initiation_per_month=60.0, reply={"intercept": -30},
                 schedule=[{"every": "weekly", "weekdays": ["Tue"], "hour": 9, "to": ["alice"],
                            "content": "Invoice no. {n} ({date})", "topics": ["deals"]}])
    res = _run(spec, until_days=5)
    sim = res.sim
    sent = [sim.acts[m.act_id] for m in sim.messages.values() if m.sender == "bob"]
    assert len([a for a in sent if a.intent == "scheduled"]) == 1  # one Tuesday in the horizon
    assert len([a for a in sent if a.intent.startswith("lofi_")]) >= 3
    for a in sent:  # working hours only under the default shape
        local = sim.calendar.local(a.t, "America/Chicago")
        assert local.weekday() < 5 and 8 <= local.hour < 18 or a.intent == "scheduled"
    assert sim.uar_report()["unsupported"] == 0


def test_mailing_list_expands_to_subscribers_without_obligations():
    spec = _spec(reply={"intercept": 30})
    spec["groups"].append({"id": "L", "kind": "list", "org": "firm",
                           "members": [{"id": "deals_list", "subscribers": ["alice", "bob"]}]})
    spec["scripted"] = [{"at": "2001-08-06T10:00", "from": "alice", "to": ["deals_list"], "speech_act": "question",
                         "topics": ["deals"]}]
    assert validate(spec) == []
    sim = _run(spec).sim
    msg = next(m for m in sim.messages.values() if m.sender == "alice")
    assert msg.to == ("deals_list",)
    act = sim.acts[msg.act_id]
    assert act.receptions["bob"].role == "list" and sim.mailboxes["bob"].entry(msg.message_id, "inbox")
    assert sim.mailboxes["alice"].entry(msg.message_id, "inbox") is None  # the sender gets no copy
    assert not [c for c in sim.commitments.all() if c.agent_id == "bob" and c.kind == "question"]
    assert not [m for m in sim.messages.values() if m.sender == "bob"]  # list mail is never answered by a lofi agent


def test_promotion_instantiates_a_full_agent():
    spec = _spec(reply={"intercept": -30})
    spec["timeline"] = [{"id": "ev-central", "at": "2001-08-06T09:00", "category": "market", "severity": 0.2,
                         "channel": "direct", "visibility": [], "promote": ["bob"], "claims": []}]
    assert validate(spec) == []
    sim = _run(spec).sim
    assert "bob" in sim.runtimes and sim.lofi["bob"].promoted_at is not None
    assert sim.fidelity("bob") == "high" and sim.promotions[0]["reason"] == "ev-central"
    assert sim.runtimes["bob"].checkins  # it now lives on its own timeline
    msg = next(m for m in sim.messages.values() if m.sender == "alice")
    assert sim.lofi["bob"].counters["wakeups"] == 0  # the life loop, not a reactive wake-up, read it
    bad = copy.deepcopy(spec)
    bad["timeline"][0]["promote"] = ["alice"]
    assert any("promote needs a low-fidelity agent" in e for e in validate(bad))
    del msg


def test_tracking_does_not_change_low_fidelity_behavior():
    a = _run(_spec(reply={"intercept": 0.0}, initiation_per_month=30.0), until_days=4).sim
    spec = _spec(reply={"intercept": 0.0}, initiation_per_month=30.0)
    spec["groups"][0]["members"][0]["tracked"] = True
    b = _run(spec, until_days=4).sim
    sig = lambda s: [(x.sender, x.to, x.speech_act, x.claims, round(x.t, 6)) for x in s.acts.values()]  # noqa: E731
    assert sig(a) == sig(b)


def test_params_layering_and_decision():
    p = LofiParams.from_layers({"p_read": 0.5}, {"p_read": 0.25, "unknown_key": 1})
    assert p.p_read == 0.25 and p.reply["intercept"] == -1.2
    d = LofiDecision({"intercept": -3.9, "weights": {"is_to": 0.78, "q": 0.59}})
    assert d.p_reply({"is_to": 1.0, "q": 1.0}) > d.p_reply({"is_to": 0.0, "q": 0.0})


def test_calibration_overlay_sets_low_fidelity_parameters():
    from simulator.scenario.calibration import apply_calibration
    root = Path(__file__).resolve().parents[1]
    if not (root / "calibration/profiles/enron_v1_lofi.json").exists():
        pytest.skip("lofi profile not built")
    spec = _spec()
    spec["calibration"] = {"profile": "enron_v1"}
    out = apply_calibration(spec)
    lo = out["calibration"]["lofi"]
    assert lo["reply"]["intercept"] < -2 and len(lo["latency_h_quantiles"]) == 41
    bob = out["groups"][0]["members"][0]
    assert bob["reactive"]["initiation_per_month"] > 0
    assert "bob" not in out["calibration"]["applied"]  # the high-fidelity overlay stays on high-fidelity agents
    assert "alice" in out["calibration"]["applied"]


def _rates(params, n=4000):
    import random
    import statistics
    from simulator.engine.lofi import _logit, responsiveness_offset
    d = LofiDecision(params.reply)
    rates = [responsiveness_offset(params, d, random.Random(f"t:{i}"))[1] for i in range(n)]
    return rates, statistics.median(rates), statistics.pstdev([_logit(r) for r in rates])


def test_reply_rate_is_a_bell_curve_over_agents_centered_on_the_parameter():
    fitted = {"intercept": -3.94, "weights": {"is_to": 0.78}, "rate": 0.06}
    rates, med, sd = _rates(LofiParams.from_layers({"reply": fitted}))
    assert abs(med - 0.06) < 0.004 and abs(sd - 0.5) < 0.03  # default: the fitted rate, logit sd 0.5
    assert len({round(r, 6) for r in rates}) > 1000  # every agent has its own rate
    _, med, sd = _rates(LofiParams.from_layers({"reply": fitted, "reply_rate": 0.15, "reply_rate_spread": 1.0}))
    assert abs(med - 0.15) < 0.01 and abs(sd - 1.0) < 0.05
    rates, _, _ = _rates(LofiParams.from_layers({"reply": fitted, "reply_rate_spread": 0}), n=10)
    assert all(abs(r - 0.06) < 1e-9 for r in rates)  # spread 0: one shared rate


def test_reply_rate_parameter_reaches_agents_and_shifts_replies():
    spec = _spec(reply={"intercept": -3.94, "weights": {}, "rate": 0.06}, reply_rate=0.06)
    assert validate(spec) == []
    bob = build(spec, seed=3).sim.lofi["bob"]
    over = build(spec, seed=3, lofi_params={"reply_rate": 0.5, "reply_rate_spread": 0.0}).sim.lofi["bob"]
    assert abs(over.reply_rate - 0.5) < 1e-9 and over.reply_rate > bob.reply_rate
    f = {"is_to": 1.0}
    assert over.decision.p_reply(f, over.reply_offset) > bob.decision.p_reply(f, bob.reply_offset)
