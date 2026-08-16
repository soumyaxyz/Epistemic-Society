"""Tests for BeliefLedger, B_i(t) (PLAN.md Phase 4.3, docs/architecture.md
Part 1 "Memory and belief"). Standalone, like CommitmentLedger before it --
not yet wired into any policy or the validator (that's Auth_Lambda, 4.4).
"""

from __future__ import annotations

import pytest

from simulator.epistemics.belief import Belief, BeliefLedger


def test_belief_is_active_from_formation_until_revision():
    ledger = BeliefLedger()
    ledger.form(
        Belief(
            belief_id="b1",
            agent_id="alice",
            claim_id="F1",
            confidence=0.8,
            justification=("record-1",),
            formed_at=10.0,
        )
    )
    assert ledger.B("alice", 5.0) == set()
    assert ledger.B("alice", 10.0) == {"F1"}

    ledger.revise("alice", "b1", "contradicted", at_time=20.0, source_event="e-correction")
    assert ledger.B("alice", 19.0) == {"F1"}
    assert ledger.B("alice", 20.0) == set()


def test_revising_a_belief_records_its_provenance():
    ledger = BeliefLedger()
    belief = Belief(
        belief_id="b1", agent_id="bob", claim_id="F1", confidence=0.5,
        justification=("record-1",), formed_at=0.0,
    )
    ledger.form(belief)
    ledger.revise("bob", "b1", "retracted", at_time=15.0, source_event="e-retraction")
    assert belief.status == "retracted"
    assert belief.status_changed_at == 15.0
    assert belief.status_source_event == "e-retraction"


def test_revising_an_unknown_belief_raises():
    ledger = BeliefLedger()
    with pytest.raises(ValueError, match="no belief"):
        ledger.revise("carol", "b-nope", "stale", at_time=1.0, source_event="e1")


def test_revising_an_already_revised_belief_raises():
    ledger = BeliefLedger()
    ledger.form(
        Belief(belief_id="b1", agent_id="dave", claim_id="F1", confidence=1.0, justification=(), formed_at=0.0)
    )
    ledger.revise("dave", "b1", "superseded", at_time=5.0, source_event="e1")
    with pytest.raises(ValueError, match="already"):
        ledger.revise("dave", "b1", "contradicted", at_time=6.0, source_event="e2")


def test_current_belief_returns_the_most_recently_formed_active_one():
    """An agent can hold two belief_ids about the same claim over time --
    e.g. a weak initial belief later reinforced by a second, independently
    justified one. current_belief must return the newer one."""
    ledger = BeliefLedger()
    ledger.form(
        Belief(
            belief_id="b-weak", agent_id="erin", claim_id="F1", confidence=0.3,
            justification=("rumor",), formed_at=0.0,
        )
    )
    ledger.form(
        Belief(
            belief_id="b-strong", agent_id="erin", claim_id="F1", confidence=0.9,
            justification=("rumor", "confirmation"), formed_at=10.0,
        )
    )
    current = ledger.current_belief("erin", "F1", 20.0)
    assert current is not None
    assert current.belief_id == "b-strong"
    # Before the second belief formed, only the weak one is current.
    earlier = ledger.current_belief("erin", "F1", 5.0)
    assert earlier is not None
    assert earlier.belief_id == "b-weak"


def test_current_belief_is_none_once_revised_off_active():
    ledger = BeliefLedger()
    ledger.form(
        Belief(belief_id="b1", agent_id="frank", claim_id="F1", confidence=1.0, justification=(), formed_at=0.0)
    )
    ledger.revise("frank", "b1", "stale", at_time=10.0, source_event="e1")
    assert ledger.current_belief("frank", "F1", 5.0) is not None
    assert ledger.current_belief("frank", "F1", 10.0) is None


def test_current_belief_is_none_for_a_claim_never_believed():
    ledger = BeliefLedger()
    assert ledger.current_belief("grace", "F-NOPE", 100.0) is None


def test_beliefs_are_per_agent_isolated():
    ledger = BeliefLedger()
    ledger.form(
        Belief(belief_id="b1", agent_id="henry", claim_id="F1", confidence=1.0, justification=(), formed_at=0.0)
    )
    assert ledger.B("iris", 100.0) == set()
    assert ledger.current_belief("iris", "F1", 100.0) is None


def test_justification_cites_evidence_or_prior_belief():
    """J is a tuple of ids -- either evidence-record ids or other belief_ids
    (a belief justified by a prior belief, not raw acquisition). This test
    just proves the ledger doesn't care which kind it is; interpreting J's
    contents is Auth_Lambda's job (4.4), not this ledger's."""
    ledger = BeliefLedger()
    ledger.form(
        Belief(
            belief_id="b1", agent_id="jane", claim_id="F1", confidence=0.6,
            justification=("some-evidence-record-id",), formed_at=0.0,
        )
    )
    ledger.form(
        Belief(
            belief_id="b2", agent_id="jane", claim_id="F2", confidence=0.4,
            justification=("b1",), formed_at=5.0,  # justified by a prior belief, not raw evidence
        )
    )
    assert ledger.belief("jane", "b2").justification == ("b1",)
