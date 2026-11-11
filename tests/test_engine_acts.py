"""M1: semantic acts, email written and read (rule mode)."""

from __future__ import annotations

from simulator.engine.acts import SemanticAct
from simulator.engine.simulation import Simulation
from simulator.slots.reader import NoisyReader
from simulator.slots.writer import Rendered, TemplateWriter


def world(**kw) -> Simulation:
    sim = Simulation(seed=1, **kw)
    for a in ("alice", "bob", "carol"):
        sim.add_person(a, a.title() + " Example")
    sim.add_claim("F1", "The pipeline inspection moved to Friday", topics=("operations",))
    sim.add_claim("F2", "The Q3 budget was cut by 8%", topics=("finance",))
    sim.give("alice", "F1")
    return sim


def send(sim, t, **kw):
    out = {}
    act = SemanticAct(act_id=sim.nid("act", kw["sender"]), **kw)
    sim.at(t, lambda: out.setdefault("act", sim.submit(act)))
    return out


def test_email_content_is_acquired_on_read_not_on_delivery():
    sim = world()
    out = send(sim, 10, sender="alice", to=("bob",), speech_act="inform", claims=("F1",), topics=("operations",))
    sim.run(until=50)
    act = out["act"]
    assert act.status == "sent" and act.message_id in sim.messages
    assert sim.mailboxes["bob"].unread()  # delivered
    assert not sim.ledger.knows("bob", "F1", 50)  # but not read
    sim.at(60, lambda: sim.read_message("bob", act.message_id))
    sim.run(until=70)
    rec = sim.ledger.provenance("bob", "F1")
    assert rec.learned_at == 60 and rec.mode == "testimony" and rec.channel == "email"
    assert rec.source_artifact == act.message_id and rec.parents == (act.act_id,)
    assert act.receptions["bob"].understood == ("F1",)
    assert "F1" in sim.beliefs.B("bob", 70)
    # D1: the text is real (no tags) and states the claim; the harness keeps the record
    msg = sim.messages[act.message_id]
    assert "[#" not in msg.body and "pipeline inspection moved to Friday" in msg.body
    assert msg.meta["claims"] == ["F1"] and msg.thread_id == msg.message_id


def test_unauthorized_act_is_rejected_logged_and_never_delivered():
    sim = world()
    out = send(sim, 10, sender="bob", to=("carol",), speech_act="inform", claims=("F1",))
    sim.run(until=50)
    assert out["act"] is None
    assert sim.rejected and sim.rejected[0]["invalid"] == ["F1"]
    assert not sim.messages and not sim.mailboxes["carol"].entries
    assert any(e.event_type == "ACT_REJECTED" for e in sim.world.event_log)


def test_question_refs_need_acquaintance_and_do_not_transfer_as_testimony():
    sim = world()
    ok = send(sim, 5, sender="alice", to=("bob",), speech_act="question", refs=("F1",), topics=("operations",))
    bad = send(sim, 6, sender="bob", to=("alice",), speech_act="question", refs=("F2",))
    sim.run(until=20)
    assert ok["act"] is not None and bad["act"] is None
    sim.at(30, lambda: sim.read_message("bob", ok["act"].message_id))
    sim.run(until=40)
    assert not sim.ledger.knows("bob", "F1", 40)
    assert ok["act"].receptions["bob"].mentioned == ("F1",)


def test_request_creates_commitment_for_to_only_and_answer_closes_both_sides():
    sim = world()
    req = send(sim, 5, sender="alice", to=("bob",), cc=("carol",), speech_act="request",
               task={"noun": "the inspection checklist", "due": 500, "effort": 1}, topics=("operations",))
    sim.run(until=20)
    mid = req["act"].message_id
    sim.at(30, lambda: (sim.read_message("bob", mid), sim.read_message("carol", mid)))
    sim.run(until=40)
    bob_c = [c for c in sim.commitments.C("bob", 40) if c.kind == "request"]
    assert len(bob_c) == 1 and bob_c[0].deadline == 500 and bob_c[0].counterpart == "alice"
    assert not [c for c in sim.commitments.C("carol", 40) if c.kind == "request"]
    assert [c for c in sim.commitments.C("alice", 40) if c.kind == "awaiting_reply"]

    def deliver():
        cid = sim.originate("bob", "Inspection checklist v2 is ready", kind="deliverable", topics=("operations",))
        sim.submit(SemanticAct(act_id=sim.nid("act", "bob"), sender="bob", to=("alice",), speech_act="answer",
                               claims=(cid,), in_reply_to=req["act"].act_id, topics=("operations",)))
    sim.at(50, deliver)
    sim.run(until=60)
    assert not [c for c in sim.commitments.C("bob", 60) if c.kind == "request"]
    reply = [m for m in sim.messages.values() if m.sender == "bob"][0]
    assert reply.in_reply_to == mid and reply.thread_id == mid and reply.subject.startswith("Re: ")
    sim.at(70, lambda: sim.read_message("alice", reply.message_id))
    sim.run(until=80)
    assert not [c for c in sim.commitments.C("alice", 80) if c.kind == "awaiting_reply"]


class LeakyWriter(TemplateWriter):
    name = "leaky"

    def render(self, ctx):
        r = super().render(ctx)
        return Rendered(r.subject, r.body + "Also, the Q3 budget was cut [#F2]\n", self.name)


def test_surface_audit_falls_back_to_certified_template_and_logs_attempts():
    sim = world()
    sim.writers["alice"] = LeakyWriter()
    out = send(sim, 10, sender="alice", to=("bob",), speech_act="inform", claims=("F1",))
    sim.run(until=20)
    assert out["act"].status == "sent"
    msg = sim.messages[out["act"].message_id]
    assert "F2" not in msg.body and msg.writer == "template"
    log = sim.audit_log[0]
    assert log["outcome"] == "fallback" and len(log["attempts"]) == sim.max_regenerations + 2
    assert all(a["extra_asserted"] == ["F2"] for a in log["attempts"][:-1])
    assert sim.uar_report()["unsupported"] == 0


def test_distorted_reading_is_an_ordinary_proposition_that_propagates_traceably():
    sim = world()
    sim.readers["bob"] = NoisyReader(p_misread=1.0, seed=3)
    out = send(sim, 10, sender="alice", to=("bob",), speech_act="inform", claims=("F1",))
    sim.run(until=20)
    sim.at(30, lambda: sim.read_message("bob", out["act"].message_id))
    sim.run(until=40)
    rec = out["act"].receptions["bob"]
    # D3: Bob holds what he took away; no misreading label, no understood-vs-intended record
    assert len(rec.understood) == 1 and rec.understood[0] != "F1"
    bad = rec.understood[0]
    assert sim.world.claims[bad].kind != "misreading" and not sim.world.holds(bad, 40)
    assert bad in sim.ledger.H("bob", 40) and bad not in sim.ledger.K_star("bob", 40, sim.world)
    assert "misread" not in sim.read_log[-1] and "intended" not in sim.read_log[-1]
    # Bob can repeat what he understood: the gate authorizes it against his own H.
    fwd = send(sim, 50, sender="bob", to=("carol",), speech_act="inform", claims=(bad,))
    sim.run(until=60)
    assert fwd["act"] is not None
    # and the provenance DAG traces it back to Alice's assertion
    bob_rec = sim.ledger.provenance("bob", bad)
    assert [e.source_id for e in sim.provenance.parents(bob_rec.record_id)] == [out["act"].act_id]
    assert sim.uar_report()["unsupported"] == 0


def test_implicature_is_acquired_in_derivation_mode():
    sim = world()
    sim.add_claim("F3", "The Friday site visit is off", topics=("operations",))
    sim.implicatures["F1"] = ["F3"]
    out = send(sim, 10, sender="alice", to=("bob",), speech_act="inform", claims=("F1",))
    sim.run(until=20)
    sim.at(30, lambda: sim.read_message("bob", out["act"].message_id))
    sim.run(until=40)
    rec = sim.ledger.provenance("bob", "F3")
    assert rec.mode == "derivation" and rec.parents == (sim.ledger.provenance("bob", "F1").record_id,)
    assert not sim.ledger.knows("alice", "F3", 40)  # the writer never asserted it


def test_independent_sources_survive_invalidation_of_one():
    sim = world()
    sim.give("carol", "F1")
    a = send(sim, 10, sender="alice", to=("bob",), speech_act="inform", claims=("F1",))
    c = send(sim, 11, sender="carol", to=("bob",), speech_act="inform", claims=("F1",))
    sim.run(until=20)
    sim.at(30, lambda: (sim.read_message("bob", a["act"].message_id), sim.read_message("bob", c["act"].message_id)))
    sim.run(until=40)
    recs = sim.ledger.history("bob", "F1")
    assert len(recs) == 2
    sim.provenance.invalidate(a["act"].act_id)
    assert not sim.provenance.has_live_support(recs[0].record_id)
    assert sim.provenance.has_live_support(recs[1].record_id)


def test_automated_actor_uses_evidence_only_policy_with_real_speech_act():
    from simulator.epistemics.belief import Belief
    from simulator.epistemics.validator import evidence_only_policy
    sim = world()
    sim.validator.register_policy("automated", "assertion", evidence_only_policy)
    sim.add_person("notifier", "Notifier", actor_type="automated")
    sim.beliefs.form(Belief("bx", "notifier", "F2", 0.99, (), 0.0))
    out = send(sim, 5, sender="notifier", to=("bob",), speech_act="inform", claims=("F2",))
    sim.run(until=10)
    assert out["act"] is None  # a confident belief is not a processed record
