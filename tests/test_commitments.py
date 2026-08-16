"""Tests for CommitmentLedger, C_i(t) (PLAN.md Phase 4.6, docs/architecture.md
Part 1 "Operational state: C_i(t)"). This ledger conditions behavior; it is
not an authorization gate -- these tests only exercise the ledger's own
time-indexed correctness, not any interaction with EpistemicValidator, since
none exists (deliberately) as of this milestone.
"""

from __future__ import annotations

import pytest

from simulator.epistemics.commitments import Commitment, CommitmentLedger


def test_commitment_is_active_from_establishment_until_resolution():
    ledger = CommitmentLedger()
    ledger.establish(
        Commitment(
            agent_id="alice",
            kind="deadline",
            established_at=10.0,
            source_event="grant-deadline-set",
        )
    )
    assert ledger.C("alice", 5.0) == []
    active_at_10 = ledger.C("alice", 10.0)
    assert len(active_at_10) == 1
    assert active_at_10[0].kind == "deadline"

    ledger.resolve("alice", "deadline", at_time=20.0, source_event="grant-submitted")
    assert len(ledger.C("alice", 19.0)) == 1
    assert ledger.C("alice", 20.0) == []


def test_resolving_a_commitment_records_its_provenance():
    ledger = CommitmentLedger()
    commitment = Commitment(
        agent_id="bob",
        kind="incident",
        established_at=0.0,
        source_event="outage-started",
    )
    ledger.establish(commitment)
    ledger.resolve("bob", "incident", at_time=15.0, source_event="outage-resolved")
    assert commitment.resolved_at == 15.0
    assert commitment.resolved_by_event == "outage-resolved"


def test_resolving_a_never_established_commitment_raises():
    ledger = CommitmentLedger()
    with pytest.raises(ValueError, match="no open"):
        ledger.resolve("carol", "deadline", at_time=1.0, source_event="whatever")


def test_resolving_an_already_resolved_commitment_raises():
    ledger = CommitmentLedger()
    ledger.establish(
        Commitment(agent_id="dave", kind="deadline", established_at=0.0, source_event="e1")
    )
    ledger.resolve("dave", "deadline", at_time=5.0, source_event="e2")
    with pytest.raises(ValueError, match="no open"):
        ledger.resolve("dave", "deadline", at_time=6.0, source_event="e3")


def test_resolve_picks_the_earliest_open_commitment_of_that_kind():
    """Two independent unresolved deadlines for the same agent -- resolving
    one must close the earlier-established one, not an arbitrary one, since
    that's the deadline that was actually outstanding longest."""
    ledger = CommitmentLedger()
    ledger.establish(
        Commitment(agent_id="erin", kind="deadline", established_at=5.0, source_event="e-late")
    )
    ledger.establish(
        Commitment(agent_id="erin", kind="deadline", established_at=1.0, source_event="e-early")
    )
    ledger.resolve("erin", "deadline", at_time=10.0, source_event="e-close")
    still_open = ledger.C("erin", 10.0)
    assert len(still_open) == 1
    assert still_open[0].source_event == "e-late"


def test_load_counts_active_commitments_optionally_by_kind():
    ledger = CommitmentLedger()
    ledger.establish(
        Commitment(agent_id="frank", kind="queue_item", established_at=0.0, source_event="q1")
    )
    ledger.establish(
        Commitment(agent_id="frank", kind="queue_item", established_at=0.0, source_event="q2")
    )
    ledger.establish(
        Commitment(agent_id="frank", kind="deadline", established_at=0.0, source_event="d1")
    )
    assert ledger.load("frank", 1.0) == 3
    assert ledger.load("frank", 1.0, kind="queue_item") == 2
    assert ledger.load("frank", 1.0, kind="deadline") == 1


def test_commitments_are_per_agent_isolated():
    ledger = CommitmentLedger()
    ledger.establish(
        Commitment(agent_id="grace", kind="deadline", established_at=0.0, source_event="e1")
    )
    assert ledger.C("henry", 100.0) == []
    assert ledger.load("henry", 100.0) == 0
