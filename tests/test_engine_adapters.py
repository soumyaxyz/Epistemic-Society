"""M6: LLM writer/reader/extractor and decision-model adapters, with stubbed backends (no live calls)."""

from __future__ import annotations

import json

import pytest

from simulator.engine.acts import SemanticAct
from simulator.engine.simulation import Simulation
from simulator.slots.decision import (
    DecisionState, LayaDecision, LLMInCharacterDecision, StatisticalDecision, fit_weights, make_decision_model,
)
from simulator.slots.extractor import LLMExtractor
from simulator.slots.reader import LLMReader
from simulator.slots.writer import LLMWriter


def world():
    sim = Simulation(seed=1)
    for a in ("alice", "bob"):
        sim.add_person(a, a.title() + " Example")
    sim.add_claim("F1", "The pipeline inspection moved to Friday", topics=("operations",))
    sim.add_claim("F2", "The Q3 budget was cut by 8%", topics=("finance",))
    sim.give("alice", "F1")
    return sim


def send(sim, t=10, **kw):
    out = {}
    act = SemanticAct(act_id=sim.nid("act", "alice"), sender="alice", to=("bob",), **kw)
    sim.at(t, lambda: out.setdefault("act", sim.submit(act)))
    return out


def fake_chat(texts):
    calls = []

    def chat(url, model, prompt, max_tokens, seed, *a, **k):
        calls.append(prompt)
        return {"text": texts[min(len(calls) - 1, len(texts) - 1)], "usage": {"prompt_tokens": 10}}
    chat.calls = calls
    return chat


def test_llm_writer_prompt_carries_only_authorized_claims_and_output_is_audited():
    sim = world()
    chat = fake_chat(["Hey Bob, heads up: the inspection is now Friday [#F1]. Talk soon, Alice"])
    sim.writers["alice"] = LLMWriter("http://stub", chat=chat)
    out = send(sim, speech_act="inform", claims=("F1",))
    sim.run(until=20)
    msg = sim.messages[out["act"].message_id]
    assert msg.writer == "llm" and "inspection is now Friday" in msg.body
    assert "F1" in chat.calls[0] and "F2" not in chat.calls[0] and "Q3 budget" not in chat.calls[0]
    assert sim.writers["alice"].calls  # LLM I/O log for replay


def test_llm_writer_that_leaks_is_regenerated_then_replaced_by_the_template():
    sim = world()
    chat = fake_chat(["Friday inspection [#F1], and the budget was cut [#F2]."])
    sim.writers["alice"] = LLMWriter("http://stub", chat=chat)
    out = send(sim, speech_act="inform", claims=("F1",))
    sim.run(until=20)
    assert len(chat.calls) == sim.max_regenerations + 1
    log = sim.audit_log[0]
    assert log["outcome"] == "fallback" and sim.messages[out["act"].message_id].writer == "template"
    assert sim.uar_report()["unsupported"] == 0


def test_llm_writer_output_with_reasoning_trace_is_cleaned():
    from simulator.evaluation.writer_grid import normalize_output
    text, rc = normalize_output("<think>plan the email</think>Hi Bob [#F1]")
    assert text == "Hi Bob [#F1]" and rc > 0


def test_llm_reader_maps_tags_and_registers_misreadings():
    sim = world()
    out = send(sim, speech_act="inform", claims=("F1",))
    sim.run(until=20)
    reply = json.dumps({"speech_act": "inform", "tagged": ["F1"], "new_statements": ["the inspection is cancelled"],
                        "implies": []})
    reader = LLMReader("http://stub", chat=fake_chat([reply]))
    sim.readers["bob"] = reader
    sim.at(30, lambda: sim.read_message("bob", out["act"].message_id))
    sim.run(until=40)
    rec = out["act"].receptions["bob"]
    assert rec.understood == ("F1",) and len(rec.misread) == 1
    assert sim.world.claims[rec.misread[0]].content == "the inspection is cancelled"
    assert "Q3 budget" not in reader.calls[0]["prompt"]  # the reader sees only its own knowledge


def test_llm_reader_cannot_acquire_tags_absent_from_the_text():
    sim = world()
    out = send(sim, speech_act="inform", claims=("F1",))
    sim.run(until=20)
    sim.readers["bob"] = LLMReader("http://stub", chat=fake_chat([json.dumps({"tagged": ["F1", "F2"]})]))
    sim.at(30, lambda: sim.read_message("bob", out["act"].message_id))
    sim.run(until=40)
    assert not sim.ledger.knows("bob", "F2", 40)


def test_llm_extractor_flags_unmatched_statements():
    ext = LLMExtractor("http://stub", "m", catalog=lambda: {"F1": "inspection moved"},
                       chat=fake_chat([json.dumps({"asserted": ["F1"], "other": ["budget cut"]})]))
    e = ext.extract("Inspection moved. Budget cut.")
    assert e.asserted == {"F1"} and e.unmatched == ["budget cut"]


def _state(**kw):
    base = dict(agent_id="a", role="trader", archetype="neutral", item_kind="mail", speech_act="social",
                sender="b", sender_role="analyst", n_recipients=1, is_to=True, status="new", hour=10, weekday=1,
                mode="working", priority=0.5, importance=0.4, relevance=0.6, urgency=0.0, tie=0.7, prior_a_to_b=3,
                prior_b_to_a=2, traits={"responsiveness": 1.0})
    base.update(kw)
    return DecisionState(**base)


class FakeLaya:
    def __init__(self):
        self.seen = []

    def predict(self, state, questions):
        self.seen.append((state, questions))
        if "who" in questions:
            return {"answers": {"who": {"choice": questions["who"]["options"][-1]}}}
        return {"answers": {"reply": {"noul": 0.83}, "urgency": {"score": 0.4}}}


def test_laya_adapter_uses_typed_questions_on_local_state_only():
    laya = FakeLaya()
    d = LayaDecision(agent=laya)
    dec = d.respond(_state())
    assert dec.action == "reply" and dec.p == pytest.approx(0.83) and dec.urgency == pytest.approx(0.4)
    state, q = laya.seen[0]
    assert q["reply"]["type"] == "noul" and q["urgency"]["type"] == "score"
    assert "world" not in json.dumps(state)
    ranked = d.recipients(_state(), [("x", 0.9), ("y", 0.5), ("z", 0.2)], 2)
    assert ranked[0][0] == "z"  # Laya's choice over the shortlist comes first


class StubPerson:
    def __init__(self, action):
        self.action, self.thoughts = action, []

    def think(self, text):
        self.thoughts.append(text)

    def act(self, return_actions=False):
        return [{"action": {"type": self.action, "target": "b"}}]


def test_llm_in_character_adapter_reads_tinyperson_actions():
    d = LLMInCharacterDecision({"a": StubPerson("TALK")})
    assert d.respond(_state()).action == "reply"
    d = LLMInCharacterDecision({"a": StubPerson("DONE")})
    assert d.respond(_state()).action == "ignore"


def test_statistical_weights_fit_from_decision_rows_and_load():
    import random
    rng = random.Random(0)
    rows = []
    for i in range(300):
        replied = rng.random() < 0.5
        rows.append({"n_recipients": 1 if replied else rng.choice([3, 8]), "hour": rng.choice([9, 14, 20]),
                     "weekday": rng.randrange(7), "status": "new", "act": "question" if replied else "inform",
                     "urgency": "high", "prior_a_to_b": 2, "prior_b_to_a": 1 if replied else 0, "n_words": 50,
                     "body": "ok?" if replied else "fyi", "sender_archetype": "x", "recipient_archetype": "y",
                     "replied": int(replied)})
    w = fit_weights(rows)
    assert w["weights"] and "intercept" in w
    model = StatisticalDecision(w)
    assert model.p_reply(_state(speech_act="question", n_recipients=1)) > \
        model.p_reply(_state(speech_act="inform", n_recipients=8))
    assert make_decision_model({"type": "statistical", "weights": w}).name == "statistical"


def test_cli_llm_slots_require_an_endpoint(tmp_path):
    from pathlib import Path

    from simulator.generate import main
    scen = Path(__file__).resolve().parents[1] / "simulator/scenario/scenarios/dmv.yaml"
    with pytest.raises(SystemExit):
        main([str(scen), "--out", str(tmp_path / "x"), "--writer", "llm", "--no-index"])


def test_llm_cache_replays_identically_without_the_endpoint(tmp_path):
    from simulator.slots.llm_cache import CacheMiss, CachedChat
    live = fake_chat(["Hi Bob, inspection is Friday [#F1]."])
    path = tmp_path / "cache.jsonl"

    def run(chat):
        sim = world()
        sim.writers["alice"] = LLMWriter("http://stub", chat=chat)
        out = send(sim, speech_act="inform", claims=("F1",))
        sim.run(until=20)
        return sim.messages[out["act"].message_id].body

    first = run(CachedChat(path, live))
    replay = CachedChat(path, replay_only=True)
    assert run(replay) == first and replay.hits == 1 and len(live.calls) == 1
    with pytest.raises(CacheMiss):
        CachedChat(tmp_path / "empty.jsonl", replay_only=True)("u", "m", "p", 1, 0)
