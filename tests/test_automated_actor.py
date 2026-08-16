"""Tests for A_automated (PLAN.md Phase 4.9, docs/architecture.md's actor
taxonomy) as actually realized: no new actor class, just a bare
actor_type="automated" identity (DiscreteEventScheduler.register_automated_actor)
plus a Trigger (simulator/engine/trigger.py) that fires an ordinary
dispatch_action on its behalf -- still gated by Auth_Lambda exactly like any
human's assertion, per validator.py's evidence_only_policy.
"""

from __future__ import annotations

import pytest
from tinytroupe.agent import TinyPerson

from simulator.agents.sim_person import SimPerson
from simulator.engine.game_master import GameMaster
from simulator.engine.scheduler import DiscreteEventScheduler
from simulator.engine.trigger import Trigger
from simulator.engine.world import WorldState
from simulator.epistemics.belief import Belief, BeliefLedger
from simulator.epistemics.knowledge import KnowledgeLedger
from simulator.epistemics.validator import EpistemicLeakage, EpistemicValidator, evidence_only_policy


def _build(agent_ids: list[str], belief_ledger: BeliefLedger | None = None):
    TinyPerson.clear_agents()
    world = WorldState()
    ledger = KnowledgeLedger()
    validator = EpistemicValidator(ledger, belief_ledger)
    agents = {aid: SimPerson(aid, aid.capitalize(), shares_with=[]) for aid in agent_ids}
    for aid in agent_ids:
        world.register_agent(aid)
    scheduler = DiscreteEventScheduler(world, ledger, validator, agents)
    return world, ledger, validator, scheduler


def test_register_automated_actor_has_no_agent_object_and_is_never_activated():
    """Registered in world/actor_types but absent from scheduler.agents --
    the whole point being it's never handed to the per-agent decide() loop."""
    world, ledger, validator, scheduler = _build(["alice"])
    scheduler.register_automated_actor("dmv_auto_notify")

    assert "dmv_auto_notify" in world.agent_ids
    assert scheduler.actor_types["dmv_auto_notify"] == "automated"
    assert "dmv_auto_notify" not in scheduler.agents


def test_automated_identity_can_relay_a_fact_it_has_evidence_for():
    world, ledger, validator, scheduler = _build(["subscriber"])
    scheduler.register_automated_actor("dmv_auto_notify")
    gm = GameMaster("global", world, scheduler)
    gm.originate(
        event_id="exo-0", timestamp=0.0, fact_id="F1", content="renewal is due",
        visibility=("dmv_auto_notify",),  # the automated identity itself observes F1
    )

    def effect(scheduler, at_time):
        scheduler.dispatch_action(
            "dmv_auto_notify",
            {"type": "SEND_MESSAGE", "recipient": "subscriber", "claimed_facts": ["F1"], "delay": 1.0},
            at_time,
            causal_parent="trigger-1",
        )

    scheduler.register_trigger(
        Trigger(
            "trigger-1", owner="dmv",
            condition=lambda world, ledger, at_time: ledger.knows("dmv_auto_notify", "F1", at_time),
            effect=effect,
        )
    )
    scheduler.run(until=10.0)

    sent = [e for e in world.event_log if e.event_type == "EMAIL_SENT"]
    assert sent and sent[0].actors == ("dmv_auto_notify",)
    assert ledger.knows("subscriber", "F1", 10.0)


def test_automated_identity_cannot_relay_a_fact_it_never_observed():
    """Automation buys no exemption from grounding -- dispatch_action still
    rejects a claim the automated identity has no H_i(t) evidence for."""
    world, ledger, validator, scheduler = _build(["subscriber"])
    scheduler.register_automated_actor("dmv_auto_notify")

    with pytest.raises(EpistemicLeakage):
        scheduler.dispatch_action(
            "dmv_auto_notify",
            {"type": "SEND_MESSAGE", "recipient": "subscriber", "claimed_facts": ["F-NEVER-SHOWN"], "delay": 1.0},
            0.0,
            causal_parent="manual-test",
        )


def test_evidence_only_policy_rejects_belief_that_would_pass_for_a_human():
    """The pluggability payoff: the same claim, same confidence, same
    at_time -- authorized for a human under the default policy, rejected for
    an automated identity once evidence_only_policy is registered for it."""
    beliefs = BeliefLedger()
    world, ledger, validator, scheduler = _build(["alice"], belief_ledger=beliefs)
    scheduler.register_automated_actor("dmv_auto_notify")
    validator.register_policy("automated", "assertion", evidence_only_policy)

    beliefs.form(
        Belief(belief_id="b1", agent_id="alice", claim_id="F1", confidence=0.95, justification=(), formed_at=0.0)
    )
    beliefs.form(
        Belief(
            belief_id="b2", agent_id="dmv_auto_notify", claim_id="F1", confidence=0.95,
            justification=(), formed_at=0.0,
        )
    )

    ok_human, _ = validator.check("alice", {"F1"}, 10.0, actor_type="human")
    assert ok_human

    ok_automated, invalid = validator.check("dmv_auto_notify", {"F1"}, 10.0, actor_type="automated")
    assert not ok_automated
    assert invalid == {"F1"}
