"""Tests for the pluggable Auth_Lambda authorization (PLAN.md Phase 4.4,
docs/architecture.md Part 1 "Assertion structure and pluggable
authorization") -- the manuscript's central novelty claim, replacing the
old single hardcoded `claimed_facts subseteq H_i(t)` rule.
"""

from __future__ import annotations

import pytest

from simulator.epistemics.belief import Belief, BeliefLedger
from simulator.epistemics.knowledge import KnowledgeLedger
from simulator.epistemics.provenance import KnowledgeRecord
from simulator.epistemics.validator import EpistemicLeakage, EpistemicValidator


def test_direct_evidence_alone_authorizes():
    ledger = KnowledgeLedger()
    ledger.observe(KnowledgeRecord(agent_id="alice", fact_id="F1", learned_at=0.0, source_event="e1"))
    validator = EpistemicValidator(ledger)
    ok, invalid = validator.check("alice", {"F1"}, 10.0)
    assert ok
    assert invalid == set()


def test_confident_belief_alone_authorizes_without_any_evidence():
    """Benefit 1 of Auth_Lambda over the old flat check: justification can
    be belief, not only raw evidence."""
    ledger = KnowledgeLedger()
    beliefs = BeliefLedger()
    beliefs.form(
        Belief(belief_id="b1", agent_id="alice", claim_id="F1", confidence=0.9, justification=(), formed_at=0.0)
    )
    validator = EpistemicValidator(ledger, beliefs)
    ok, invalid = validator.check("alice", {"F1"}, 10.0)
    assert ok
    assert invalid == set()


def test_low_confidence_belief_alone_does_not_authorize():
    ledger = KnowledgeLedger()
    beliefs = BeliefLedger()
    beliefs.form(
        Belief(belief_id="b1", agent_id="alice", claim_id="F1", confidence=0.2, justification=(), formed_at=0.0)
    )
    validator = EpistemicValidator(ledger, beliefs)
    ok, invalid = validator.check("alice", {"F1"}, 10.0)
    assert not ok
    assert invalid == {"F1"}


def test_neither_evidence_nor_belief_never_authorizes():
    ledger = KnowledgeLedger()
    beliefs = BeliefLedger()
    validator = EpistemicValidator(ledger, beliefs)
    ok, invalid = validator.check("alice", {"F1"}, 10.0)
    assert not ok
    assert invalid == {"F1"}


def test_belief_formed_after_assertion_time_does_not_authorize():
    """Benefit 2: justifying evidence/belief must predate the assertion --
    enforced by construction via BeliefLedger.current_belief's own
    formed_at<=at_time filter, not extra logic in the validator."""
    ledger = KnowledgeLedger()
    beliefs = BeliefLedger()
    beliefs.form(
        Belief(belief_id="b1", agent_id="alice", claim_id="F1", confidence=0.9, justification=(), formed_at=100.0)
    )
    validator = EpistemicValidator(ledger, beliefs)
    ok, invalid = validator.check("alice", {"F1"}, 10.0)  # belief forms at t=100, assertion at t=10
    assert not ok
    assert invalid == {"F1"}


def test_no_belief_ledger_wired_degrades_to_evidence_only():
    """Existing callers construct EpistemicValidator(ledger) with no
    belief_ledger at all (scenarios, grounding_checker) -- belief-based
    justification must not silently activate for them; this is what keeps
    4.4 backward compatible with every pre-existing call site."""
    ledger = KnowledgeLedger()
    validator = EpistemicValidator(ledger)  # no belief_ledger
    ok, invalid = validator.check("alice", {"F1"}, 10.0)
    assert not ok
    assert invalid == {"F1"}


def test_register_policy_is_pluggable_per_actor_type_and_speech_act():
    """Benefit 3: the support relation is pluggable per (actor_type,
    speech_act). Register a strict policy for ("institution", "assertion")
    that ignores belief entirely; the same agent/claim/context is
    authorized under the default human policy but rejected under the
    institution policy."""
    ledger = KnowledgeLedger()
    beliefs = BeliefLedger()
    beliefs.form(
        Belief(belief_id="b1", agent_id="agency", claim_id="F1", confidence=0.99, justification=(), formed_at=0.0)
    )
    validator = EpistemicValidator(ledger, beliefs)

    ok_human, _ = validator.check("agency", {"F1"}, 10.0)  # default policy: belief suffices
    assert ok_human

    validator.register_policy(
        "institution", "assertion", lambda has_evidence, belief: has_evidence
    )
    ok_institution, invalid = validator.check(
        "agency", {"F1"}, 10.0, actor_type="institution", speech_act="assertion"
    )
    assert not ok_institution
    assert invalid == {"F1"}


def test_validate_or_reject_still_raises_epistemic_leakage():
    ledger = KnowledgeLedger()
    validator = EpistemicValidator(ledger)
    with pytest.raises(EpistemicLeakage):
        validator.validate_or_reject("alice", {"F1"}, 10.0)


def test_channel_ok_without_policy_passes_and_with_policy_is_consulted():
    """Without an installed channel policy (the legacy scheduler) ChannelOK
    is the old always-True stub; the engine installs a relationship-based
    policy, and a refusal there rejects the whole act."""
    ledger = KnowledgeLedger()
    validator = EpistemicValidator(ledger)
    assert validator.channel_ok("alice", "email", 10.0) is True
    validator.channel_policy = lambda agent, channel, recipients, t: channel != "call"
    assert validator.channel_ok("alice", "call", 10.0) is False
    ledger.observe(KnowledgeRecord("alice", "F1", 1.0, "e1"))
    verdict = validator.check_act("alice", "inform", ["F1"], 10.0, channel="call")
    assert not verdict.ok and not verdict.channel_ok


def test_check_act_separates_asserted_claims_from_mentioned_refs():
    """Speech-act differentiation: the object of a question is mentioned,
    not asserted. It needs acquaintance (any evidence or belief), not
    support; a ref the agent never encountered is still refused."""
    ledger = KnowledgeLedger()
    beliefs = BeliefLedger()
    validator = EpistemicValidator(ledger, beliefs)
    beliefs.form(Belief("b1", "alice", "F2", 0.2, (), 1.0))  # a weak hunch
    ledger.observe(KnowledgeRecord("alice", "F1", 1.0, "e1", record_id="r1"))
    v = validator.check_act("alice", "question", ["F1"], 10.0, refs=["F2"])
    assert v.ok and v.evidence == {"F1": ["r1"]}
    assert not validator.check_act("alice", "inform", ["F2"], 10.0).ok  # too weak to assert
    v = validator.check_act("alice", "question", [], 10.0, refs=["F3"])
    assert not v.ok and v.unmentionable == {"F3"}
