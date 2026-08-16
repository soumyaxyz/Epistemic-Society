"""Tests for the H_i(t)/K_i*(t) split (PLAN.md Phase 4.2, docs/architecture.md
Part 1 "Acquisition evidence: H_i(t), and the derived factive K_i*(t)").

The whole point of this split: raw acquisition (H) is permanent and doesn't
care whether a claim is true; the derived factive label (K_star) does, and
can shrink later (retraction) without H shrinking. Also proves
EpistemicValidator keeps gating on H, not K_star -- a truth filter on the
live gate would be a stealth authorization change, not this split's job.
"""

from __future__ import annotations

from tinytroupe.agent import TinyPerson

from simulator.agents.sim_person import SimPerson
from simulator.engine.game_master import GameMaster
from simulator.engine.scheduler import DiscreteEventScheduler
from simulator.engine.world import WorldState
from simulator.epistemics.knowledge import KnowledgeLedger
from simulator.epistemics.provenance import KnowledgeRecord
from simulator.epistemics.validator import EpistemicValidator
from simulator.scenarios.smoke_test import build_scenario


def test_H_includes_a_claim_that_was_never_true():
    """If Alice falsely tells Bob p, Bob acquires evidence of the assertion
    -- H_bob(t) must contain it -- but K_star must not, since W,t never
    agrees. docs/architecture.md's core "propagates assertions and evidence,
    not truth automatically" claim, made checkable."""
    world = WorldState()
    ledger = KnowledgeLedger()
    world.add_claim("F1", "a competitor undercut our bid", polarity=False)
    ledger.observe(
        KnowledgeRecord(agent_id="bob", fact_id="F1", learned_at=0.0, source_event="e1", mode="testimony")
    )
    assert ledger.knows("bob", "F1", 10.0)
    assert ledger.H("bob", 10.0) == {"F1"}
    assert ledger.K_star("bob", 10.0, world) == set()


def test_K_star_matches_H_while_the_claim_stays_true():
    world = WorldState()
    ledger = KnowledgeLedger()
    world.add_claim("F1", "the audit is rescheduled")
    ledger.observe(KnowledgeRecord(agent_id="alice", fact_id="F1", learned_at=0.0, source_event="e1"))
    assert ledger.H("alice", 10.0) == ledger.K_star("alice", 10.0, world) == {"F1"}


def test_K_star_drops_a_retracted_claim_while_H_keeps_it():
    world = WorldState()
    ledger = KnowledgeLedger()
    world.add_claim("F1", "the audit found an issue", t_from=0.0, e_origin="report")
    ledger.observe(KnowledgeRecord(agent_id="alice", fact_id="F1", learned_at=5.0, source_event="e1"))

    assert ledger.K_star("alice", 10.0, world) == {"F1"}  # true and acquired

    world.supersede("F1", "the finding was retracted", polarity=False, t_from=20.0, e_origin="retraction")

    # Acquisition is permanent: alice still has evidence she was told this.
    assert ledger.H("alice", 30.0) == {"F1"}
    # But it's no longer factive knowledge once the world disagrees.
    assert ledger.K_star("alice", 30.0, world) == set()
    # And K_star at the earlier time is unaffected by the later retraction.
    assert ledger.K_star("alice", 10.0, world) == {"F1"}


def test_validator_gates_on_H_not_K_star():
    """A claim alice acquired but that's since been retracted is still
    'in H' -- EpistemicValidator must still authorize referencing it (the
    manuscript's Auth_Lambda justification clause checks H_i(t) union
    B_i(t), never a truth filter). Whether that's a *good* thing to assert
    is a belief/authorization-policy question for later phases, not
    something this validator decides."""
    world = WorldState()
    ledger = KnowledgeLedger()
    validator = EpistemicValidator(ledger)
    world.add_claim("F1", "the audit found an issue", t_from=0.0, e_origin="report")
    ledger.observe(KnowledgeRecord(agent_id="alice", fact_id="F1", learned_at=5.0, source_event="e1"))
    world.supersede("F1", "retracted", polarity=False, t_from=20.0, e_origin="retraction")

    ok, invalid = validator.check("alice", {"F1"}, 30.0)
    assert ok
    assert invalid == set()
    assert ledger.K_star("alice", 30.0, world) == set()  # confirms it really is retracted


def test_scheduler_marks_direct_discovery_as_perception_and_relay_as_testimony():
    world, ledger, scheduler = build_scenario()
    scheduler.run(until=300)

    # alice discovered F1 directly (FACT_DISCOVERED, alice in event.actors).
    alice_f1 = ledger.history("alice", "F1")
    assert alice_f1[0].mode == "perception"

    # bob learned F1 from alice's email -- he wasn't the actor on that event.
    bob_f1 = ledger.history("bob", "F1")
    assert bob_f1
    assert bob_f1[0].mode == "testimony"


def test_scheduler_marks_exogenous_acquisition_as_perception():
    world = WorldState()
    ledger = KnowledgeLedger()
    validator = EpistemicValidator(ledger)
    TinyPerson.clear_agents()
    agent = SimPerson("alice", "Alice", shares_with=[])
    world.register_agent("alice")
    scheduler = DiscreteEventScheduler(world, ledger, validator, {"alice": agent})
    gm = GameMaster("global", world, scheduler)
    gm.originate(
        event_id="exo-0", timestamp=0.0, fact_id="F1", content="an outage occurred",
        visibility=("alice",),
    )
    scheduler.run(until=1.0)
    record = ledger.history("alice", "F1")[0]
    assert record.mode == "perception"
    assert record.source_agent is None
